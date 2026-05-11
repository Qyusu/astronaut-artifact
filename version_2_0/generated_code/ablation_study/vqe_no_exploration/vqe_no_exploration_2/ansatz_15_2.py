from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPDPerp_DFO_R2_SAG_IRLRBRJ(BaseVQEAnsatz):
    """TwinPD⊥-DFO-R2-SAG-IRLRBRJ ansatz (spin-adapted, SU(2) invariant).

    Blocks: PD(1) → SAG(local + on-site + R2) → PD(2; scaled by alpha_factor) → LR basis-rotation Jastrow funnels → residual Jastrow.

    Hyperparameters are device- and size-independent with robust defaults. alpha_factor is auto-chosen
    from active-space filling if not provided (data-driven fallback).

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only allowed getters)
        k_pd1 (int): number of PD layers before SAG. Default 1.
        k_pd2 (int): number of PD layers after SAG. Default 1.
        use_sag_local (bool): include per-edge SAG exchanges. Default True.
        use_sag_on_site (bool): include on-site symmetric Z rotations. Default True.
        use_sag_r2 (bool): include shared-parameter R2 ring. Default True.
        n_pivots (int | None): number of LR-Jastrow pivots; default min(3, n_spatial).
        use_residual_jastrow (bool): include residual inter-orbital Jastrow on edges. Default True.
        ring_topology (bool): True for ring, False for chain. Default True.
        alpha_factor (float | None): scaling applied to PD(2) angles (data-driven fallback). If None, auto.
        bridge_scale (float): soft activation scale for R2 bridging (0..1). Default 1.0.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        k_pd1: int = 1,
        k_pd2: int = 1,
        use_sag_local: bool = True,
        use_sag_on_site: bool = True,
        use_sag_r2: bool = True,
        n_pivots: int | None = None,
        use_residual_jastrow: bool = True,
        ring_topology: bool = True,
        alpha_factor: float | None = None,
        bridge_scale: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_spatial = self.n_qubits // 2

        # Hyperparameters
        self.k_pd1 = max(0, int(k_pd1))
        self.k_pd2 = max(0, int(k_pd2))
        self.use_sag_local = bool(use_sag_local)
        self.use_sag_on_site = bool(use_sag_on_site)
        self.use_sag_r2 = bool(use_sag_r2)
        self.use_residual_jastrow = bool(use_residual_jastrow)
        self.ring_topology = bool(ring_topology)
        self.bridge_scale = float(bridge_scale)

        # Auto alpha_factor from active-space filling (data-driven fallback)
        self.alpha_factor = (
            float(alpha_factor)
            if alpha_factor is not None
            else self._auto_alpha_from_filling()
        )

        # Connectivity and pivot selection
        self.edges = self._build_edges(self.n_spatial, ring=self.ring_topology)
        if n_pivots is None:
            self.n_pivots = min(3, max(0, self.n_spatial))
        else:
            self.n_pivots = max(0, min(int(n_pivots), self.n_spatial))
        self.pivots = list(range(self.n_pivots))

        # Parameter count
        n_edges = len(self.edges)
        pd1_params = self.k_pd1
        sag_local_params = n_edges if (self.use_sag_local and self.n_spatial > 1) else 0
        sag_onsite_params = self.n_spatial if self.use_sag_on_site else 0
        sag_r2_params = 1 if (self.use_sag_r2 and self.n_spatial > 1) else 0
        pd2_params = self.k_pd2  # scaled by alpha_factor in-circuit
        lrbrj_params = 2 * len(self.pivots)  # (theta_r, a_r) per pivot
        residual_params = n_edges if (self.use_residual_jastrow and self.n_spatial > 1) else 0

        self.n_params = (
            pd1_params
            + sag_local_params
            + sag_onsite_params
            + sag_r2_params
            + pd2_params
            + lrbrj_params
            + residual_params
        )

    # ------------------------
    # Helpers
    # ------------------------
    @staticmethod
    def _build_edges(n_spatial: int, ring: bool) -> list[tuple[int, int]]:
        if n_spatial <= 1:
            return []
        if ring:
            return [(i, (i + 1) % n_spatial) for i in range(n_spatial)]
        return [(i, i + 1) for i in range(n_spatial - 1)]

    def _a(self, p: int) -> int:
        return 2 * p

    def _b(self, p: int) -> int:
        return 2 * p + 1

    def _auto_alpha_from_filling(self) -> float:
        # Use active space if available, else full space
        try:
            n_act_orb = int(self.hamiltonian.get_active_orbitals())
            n_act_e = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_act_orb = 0
            n_act_e = 0
        if n_act_orb and n_act_e:
            denom = 2 * n_act_orb
            f = n_act_e / max(1, denom)
        else:
            n_elec = int(self.hamiltonian.get_electrons())
            f = n_elec / max(1, self.n_qubits)
        # Piecewise monotone map toward higher alpha near half-filling
        d = abs(f - 0.5)
        if d <= 0.10:
            return 0.80
        if d <= 0.20:
            return 0.60
        return 0.45

    # ------------------------
    # Circuit
    # ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,).
        """
        n_qubits = self.n_qubits
        n_spatial = self.n_spatial
        edges = self.edges

        # 0) HF reference
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_elec = int(self.hamiltonian.get_electrons())
        if n_elec > 0:
            occ = qml.numpy.zeros((n_qubits,), dtype=int)
            occ[: min(n_elec, n_qubits)] = 1
            qml.BasisState(state=occ, wires=range(n_qubits))

        idx = 0

        # 1) PD(1): shared scalar per layer across all spatial-edge pairs (spin-paired DoubleExcitation)
        for _ in range(self.k_pd1):
            eta = params[idx]
            idx += 1
            for (p, q) in edges:
                qml.DoubleExcitation(phi=eta, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

        # 2) SAG local exchanges (α/β duplicated) per edge
        if self.use_sag_local and n_spatial > 1:
            for (p, q) in edges:
                kappa = params[idx]
                idx += 1
                qml.SingleExcitation(phi=kappa, wires=[self._a(p), self._a(q)])
                qml.SingleExcitation(phi=kappa, wires=[self._b(p), self._b(q)])

        #    SAG on-site Z (duplicated on α,β)
        if self.use_sag_on_site and n_spatial > 0:
            for p in range(n_spatial):
                lam = params[idx]
                idx += 1
                qml.RZ(phi=lam, wires=self._a(p))
                qml.RZ(phi=lam, wires=self._b(p))

        #    SAG R2 ring with shared parameter and optional bridge scaling
        if self.use_sag_r2 and n_spatial > 1:
            kappa_r2 = self.bridge_scale * params[idx]
            idx += 1
            for (p, q) in edges:
                qml.SingleExcitation(phi=kappa_r2, wires=[self._a(p), self._a(q)])
                qml.SingleExcitation(phi=kappa_r2, wires=[self._b(p), self._b(q)])

        # 3) PD(2): shared scalar per layer, scaled by alpha_factor
        for _ in range(self.k_pd2):
            eta2 = self.alpha_factor * params[idx]
            idx += 1
            for (p, q) in edges:
                qml.DoubleExcitation(phi=eta2, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

        # 4) LR basis-rotation Jastrow funnels
        def _givens_pair(theta_val: float, p: int, nb: int) -> None:
            qml.SingleExcitation(phi=theta_val, wires=[self._a(p), self._a(nb)])
            qml.SingleExcitation(phi=theta_val, wires=[self._b(p), self._b(nb)])

        for p in self.pivots:
            theta_r = params[idx]
            a_r = params[idx + 1]
            idx += 2

            if n_spatial > 1:
                nb = (p + 1) % n_spatial
                _givens_pair(theta_val=theta_r, p=p, nb=nb)

            # Apply exp(-i a_r (n_{pα}+n_{pβ})^2) up to global phase
            qml.RZ(phi=-2.0 * a_r, wires=self._a(p))
            qml.RZ(phi=-2.0 * a_r, wires=self._b(p))
            qml.IsingZZ(phi=a_r, wires=[self._a(p), self._b(p)])

            if n_spatial > 1:
                qml.adjoint(_givens_pair)(theta_val=theta_r, p=p, nb=nb)

        # 5) Residual Jastrow on edges using spin-summed densities
        if self.use_residual_jastrow and n_spatial > 1:
            for (p, q) in edges:
                delta = params[idx]
                idx += 1
                # Linear Z terms
                qml.RZ(phi=-delta, wires=self._a(p))
                qml.RZ(phi=-delta, wires=self._b(p))
                qml.RZ(phi=-delta, wires=self._a(q))
                qml.RZ(phi=-delta, wires=self._b(q))
                # ZZ couplings for all spin combinations
                half = 0.5 * delta
                qml.IsingZZ(phi=half, wires=[self._a(p), self._a(q)])
                qml.IsingZZ(phi=half, wires=[self._a(p), self._b(q)])
                qml.IsingZZ(phi=half, wires=[self._b(p), self._a(q)])
                qml.IsingZZ(phi=half, wires=[self._b(p), self._b(q)])

        # End of circuit (no measurements).
