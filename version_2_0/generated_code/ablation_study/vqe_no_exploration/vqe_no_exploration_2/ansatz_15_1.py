from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPDPerp_R2_SAG_LRBRJ(BaseVQEAnsatz):
    """TwinPD⊥-R2-SAG-LRBRJ ansatz (spin-adapted, SU(2)-invariant by construction).

    The circuit implements the following ordered blocks on top of the HF reference:
      1) Twin Pair-Double (PD) layer(s) with shared per-layer scalar parameters (spin-paired DoubleExcitation).
      2) Spin-adapted Givens (SAG):
         - local ring SingleExcitations on α and β (independent per edge)
         - on-site symmetric Z rotations per spatial orbital
         - one additional R2 ring with a single shared parameter
      3) Second PD layer(s) (shared per-layer scalars)
      4) LR basis-rotation Jastrow funnels: U_r^\dagger e^{-i a_r (n_{o_r\alpha}+n_{o_r\beta})^2} U_r with U_r spin-duplicated Givens
      5) Residual Jastrow on ring edges using spin-summed densities

    All two-spin operations are applied identically on (α,β) partners to preserve SU(2) symmetry.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only allowed getters)
        k_pd1 (int, optional): number of PD layers before SAG. Defaults to 1.
        k_pd2 (int, optional): number of PD layers after SAG. Defaults to 1.
        use_sag_local (bool, optional): include local ring SAG layer with per-edge angles. Defaults to True.
        use_sag_on_site (bool, optional): include on-site symmetric Z rotations per spatial orbital. Defaults to True.
        use_sag_r2 (bool, optional): include one extra SAG ring with a shared angle (R2). Defaults to True.
        n_pivots (int | None, optional): number of LR-Jastrow pivots. If None, set to min(3, n_spatial). Defaults to None.
        use_residual_jastrow (bool, optional): include residual Jastrow on ring edges. Defaults to True.
        ring_topology (bool, optional): if True use ring edges, else chain edges. Defaults to True.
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
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Spin-orbital model (α,β) pairing per spatial orbital
        self.n_spatial = self.n_qubits // 2

        # Store hyperparameters
        self.k_pd1 = max(0, int(k_pd1))
        self.k_pd2 = max(0, int(k_pd2))
        self.use_sag_local = bool(use_sag_local)
        self.use_sag_on_site = bool(use_sag_on_site)
        self.use_sag_r2 = bool(use_sag_r2)
        self.use_residual_jastrow = bool(use_residual_jastrow)
        self.ring_topology = bool(ring_topology)

        # Default number of pivots chosen for accuracy vs. cost
        if n_pivots is None:
            self.n_pivots = 0 if self.n_spatial == 0 else min(3, self.n_spatial)
        else:
            self.n_pivots = max(0, min(int(n_pivots), self.n_spatial))

        # Build connectivity (order sensitive) once
        self.edges = self._build_edges(self.n_spatial, ring=self.ring_topology)
        self.pivots = list(range(min(self.n_pivots, self.n_spatial)))

        # Compute total number of trainable parameters
        n_edges = len(self.edges)
        pd1_params = self.k_pd1
        sag_local_params = n_edges if (self.use_sag_local and self.n_spatial > 1) else 0
        sag_onsite_params = self.n_spatial if self.use_sag_on_site else 0
        sag_r2_params = 1 if (self.use_sag_r2 and self.n_spatial > 1) else 0
        pd2_params = self.k_pd2
        # Each pivot uses two parameters: theta (basis rotation) and a (density-square strength)
        lrbrj_params = 2 * len(self.pivots)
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
    # Internal helpers
    # ------------------------
    @staticmethod
    def _build_edges(n_spatial: int, ring: bool) -> list[tuple[int, int]]:
        if n_spatial <= 1:
            return []
        if ring:
            return [(i, (i + 1) % n_spatial) for i in range(n_spatial)]
        # chain
        return [(i, i + 1) for i in range(n_spatial - 1)]

    def _a(self, p: int) -> int:
        return 2 * p

    def _b(self, p: int) -> int:
        return 2 * p + 1

    # ------------------------
    # Circuit
    # ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the TwinPD⊥-R2-SAG-LRBRJ circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
        """
        n_qubits = self.n_qubits
        n_spatial = self.n_spatial

        # 0) Prepare HF reference in spin-orbital occupation basis
        n_elec = int(self.hamiltonian.get_electrons())
        if n_elec > 0:
            occ = qml.numpy.zeros((n_qubits,), dtype=int)
            occ[: min(n_elec, n_qubits)] = 1
            qml.BasisState(state=occ, wires=range(n_qubits))

        # Short-circuit if there are fewer than 2 spatial orbitals
        edges = self.edges
        idx = 0

        # 1) PD layer(s): shared scalar per layer, applied on all edges as DoubleExcitation (spin-paired)
        for _ in range(self.k_pd1):
            if idx >= len(params):
                break
            eta = params[idx]
            idx += 1
            for (p, q) in edges:
                qml.DoubleExcitation(phi=eta, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

        # 2) SAG local ring (per-edge SingleExcitation on α and β)
        if self.use_sag_local and n_spatial > 1:
            for (p, q) in edges:
                kappa_pq = params[idx]
                idx += 1
                qml.SingleExcitation(phi=kappa_pq, wires=[self._a(p), self._a(q)])
                qml.SingleExcitation(phi=kappa_pq, wires=[self._b(p), self._b(q)])

        #    SAG on-site Z rotations: e^{-i lambda_p (Z_{pα}+Z_{pβ})/2} -> RZ(lambda_p) on α,β
        if self.use_sag_on_site and n_spatial > 0:
            for p in range(n_spatial):
                lam_p = params[idx]
                idx += 1
                qml.RZ(phi=lam_p, wires=self._a(p))
                qml.RZ(phi=lam_p, wires=self._b(p))

        #    SAG R2 ring: single shared parameter across the ring
        if self.use_sag_r2 and n_spatial > 1:
            kappa_r2 = params[idx]
            idx += 1
            for (p, q) in edges:
                qml.SingleExcitation(phi=kappa_r2, wires=[self._a(p), self._a(q)])
                qml.SingleExcitation(phi=kappa_r2, wires=[self._b(p), self._b(q)])

        # 3) Second PD layer(s)
        for _ in range(self.k_pd2):
            if idx >= len(params):
                break
            eta = params[idx]
            idx += 1
            for (p, q) in edges:
                qml.DoubleExcitation(phi=eta, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

        # 4) LR basis-rotation Jastrow funnels over selected pivots
        #    U_r = spin-duplicated Givens mixing pivot with its right neighbor
        #    e^{-i a_r (n_tot)^2} on the pivot maps to RZ(-2a_r) on α,β and IsingZZ(a_r) between them (global phase ignored)
        def _U_r(theta_val: float, p: int, nb: int) -> None:
            qml.SingleExcitation(phi=theta_val, wires=[self._a(p), self._a(nb)])
            qml.SingleExcitation(phi=theta_val, wires=[self._b(p), self._b(nb)])

        for p in self.pivots:
            if n_spatial == 0:
                break
            nb = (p + 1) % max(1, n_spatial)
            theta_r = params[idx]
            a_r = params[idx + 1]
            idx += 2

            _U_r(theta_val=theta_r, p=p, nb=nb)
            # density-square on pivot
            qml.RZ(phi=-2.0 * a_r, wires=self._a(p))
            qml.RZ(phi=-2.0 * a_r, wires=self._b(p))
            qml.IsingZZ(phi=a_r, wires=[self._a(p), self._b(p)])
            # uncompute
            qml.adjoint(_U_r)(theta_val=theta_r, p=p, nb=nb)

        # 5) Residual Jastrow on ring edges using spin-summed densities
        #    exp[-i δ (n_p^tot n_q^tot)] = global * ∏_s RZ(-δ)_s * ∏_{pair} IsingZZ(δ/2) over αα, αβ, βα, ββ
        if self.use_residual_jastrow and n_spatial > 1:
            for (p, q) in edges:
                delta_pq = params[idx]
                idx += 1
                # linear Z terms
                qml.RZ(phi=-delta_pq, wires=self._a(p))
                qml.RZ(phi=-delta_pq, wires=self._b(p))
                qml.RZ(phi=-delta_pq, wires=self._a(q))
                qml.RZ(phi=-delta_pq, wires=self._b(q))
                # ZZ couplings across the two spatial orbitals
                half = 0.5 * delta_pq
                qml.IsingZZ(phi=half, wires=[self._a(p), self._a(q)])
                qml.IsingZZ(phi=half, wires=[self._a(p), self._b(q)])
                qml.IsingZZ(phi=half, wires=[self._b(p), self._a(q)])
                qml.IsingZZ(phi=half, wires=[self._b(p), self._b(q)])

        # No measurements here; expectation values are defined by the VQE driver outside this ansatz.
