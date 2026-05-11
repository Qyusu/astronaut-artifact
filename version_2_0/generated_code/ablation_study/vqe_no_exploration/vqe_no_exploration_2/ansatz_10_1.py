from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PDCASPBS_SAG_R2_LRJ_Rev2(BaseVQEAnsatz):
    """PD-CAS-PBS-SAG-R2-LRJ (rev2) ansatz.

    Spin-adapted pair-double layers + local CAS + pairing between pairs (PBS) +
    two spin-adapted Gaussian layers (local and range-2) + long-range pair-number
    Jastrow (diagonal proxy) with residual global coupling.

    The circuit adapts automatically to the system size via the molecular Hamiltonian
    and uses interleaved spin ordering by default: (p_alpha=2*p, p_beta=2*p+1).

    Args:
        device: execution device
        hamiltonian: molecular Hamiltonian (use only get_* methods)
        s_max (int, optional): max local support parameter used in edge generation (advisory). Default: 6
        d_loc (int, optional): locality for the first spin-adapted Gaussian layer (pairs with distance <= d_loc). Default: 1
        r2_range (int, optional): range for the second spin-adapted Gaussian layer. Default: 2
        cas_orbitals (Optional[int], optional): number of spatial orbitals in CAS block. If None, use active_orbitals
            from the Hamiltonian if available; otherwise defaults to max(4, ceil(0.15*N)). Default: None
        spin_interleaved (bool, optional): whether to use interleaved spin-orbital ordering. Default: True
        include_pbs (bool, optional): include the PBS layer (pairing between disjoint pair modes). Default: True
        include_residual_jastrow (bool, optional): include residual global pair Jastrow proxy. Default: True
        jastrow_sigma (float, optional): Gaussian width used in LR pair-number Jastrow weights. Default: 1.5
        pbs_pairing (str, optional): pairing pattern for PBS. Options: "alternating". Default: "alternating"

    Example:
        ansatz = PDCASPBS_SAG_R2_LRJ_Rev2(dev, mol_h)
        params = qml.numpy.zeros(ansatz.n_params)
        energy = qml.ExpvalCost(ansatz.circuit, mol_h.get_qubit_operator(), dev)(params)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        s_max: int = 6,
        d_loc: int = 1,
        r2_range: int = 2,
        cas_orbitals: Optional[int] = None,
        spin_interleaved: bool = True,
        include_pbs: bool = True,
        include_residual_jastrow: bool = True,
        jastrow_sigma: float = 1.5,
        pbs_pairing: str = "alternating",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # System sizes via allowed accessors
        spin_orbs = self.hamiltonian.get_spin_orbitals()
        if spin_orbs is None or spin_orbs <= 0:
            spin_orbs = self.n_qubits
        # Ensure consistency with available device wires and Hamiltonian qubits
        try:
            dev_wires_count = len(self.device.wires)
        except Exception:
            try:
                dev_wires_count = int(self.device.num_wires)
            except Exception:
                dev_wires_count = int(self.n_qubits)
        spin_orbs = int(min(spin_orbs, self.n_qubits, dev_wires_count))
        self.Q = int(spin_orbs)
        self.N = self.Q // 2  # spatial orbitals

        # Hyperparameters
        self.s_max = int(max(2, s_max))
        self.d_loc = int(max(0, d_loc))
        self.r2_range = int(max(1, r2_range))
        self.spin_interleaved = bool(spin_interleaved)
        self.include_pbs = bool(include_pbs)
        self.include_residual_jastrow = bool(include_residual_jastrow)
        self.jastrow_sigma = float(max(1e-3, jastrow_sigma))
        self.pbs_pairing = pbs_pairing

        # Active/CAS size
        cas_default = max(4, int((self.N + 6 - 1) * 0.15))  # ~ceil(0.15N), min 4
        try:
            active_orbs = self.hamiltonian.get_active_orbitals()
        except Exception:
            active_orbs = 0
        if active_orbs is None or active_orbs <= 0:
            active_orbs = cas_default
        if cas_orbitals is not None and cas_orbitals > 0:
            active_orbs = int(cas_orbitals)
        self.n_cas = min(self.N, max(2, active_orbs))

        # Indices helpers
        def a_idx(p: int) -> int:
            return 2 * p if self.spin_interleaved else p

        def b_idx(p: int) -> int:
            return 2 * p + 1 if self.spin_interleaved else (p + self.N)

        self._a_idx = a_idx
        self._b_idx = b_idx

        # Edge generators
        def pairs_within_range(max_dist: int) -> List[Tuple[int, int]]:
            edges: List[Tuple[int, int]] = []
            for d in range(1, max_dist + 1):
                for p in range(self.N - d):
                    edges.append((p, p + d))
            return edges

        # Layers connectivity
        self.loc_pairs: List[Tuple[int, int]] = pairs_within_range(max(1, self.d_loc)) if self.N > 1 else []
        self.r2_pairs: List[Tuple[int, int]] = pairs_within_range(max(1, self.r2_range)) if self.N > 1 else []
        # PD edges (two layers) use range-2 connectivity by default
        self.pd_edges1: List[Tuple[int, int]] = list(self.r2_pairs)
        self.pd_edges2: List[Tuple[int, int]] = list(reversed(self.pd_edges1))

        # CAS edges on first n_cas orbitals (nearest-neighbor within CAS window)
        self.cas_orb_indices = list(range(self.n_cas))
        self.cas_edges: List[Tuple[int, int]] = []
        for p in range(self.n_cas - 1):
            self.cas_edges.append((self.cas_orb_indices[p], self.cas_orb_indices[p + 1]))

        # PBS edges: disjoint alternating pairs across all spatial orbitals (mode-compressed proxy)
        self.pbs_edges: List[Tuple[int, int]] = []
        if self.include_pbs and self.N > 1:
            if self.pbs_pairing == "alternating":
                for k in range(0, self.N - 1, 2):
                    self.pbs_edges.append((k, k + 1))

        # Residual Jastrow pairs (we use nearest-neighbour proxy across spatial orbitals)
        self.nn_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.N - 1)] if self.N > 1 else []

        # Parameter bookkeeping: set contiguous slices per block
        self._idx = {}
        n = 0

        def take(cnt: int, name: str) -> Tuple[int, int]:
            nonlocal n
            s, e = n, n + cnt
            self._idx[name] = (s, e)
            n = e
            return s, e

        # PD(1): one angle per PD edge
        take(len(self.pd_edges1), "pd1")
        # CAS: per CAS edge -> (theta, phi, zeta)
        take(3 * len(self.cas_edges), "cas")
        # Gaussian local: per local pair kappa + per orbital lambda
        take(len(self.loc_pairs), "gauss_loc_kappa")
        take(self.N, "gauss_loc_lambda")
        # PBS: one angle per PBS edge
        take(len(self.pbs_edges), "pbs")
        # Gaussian range-2: one per pair
        take(len(self.r2_pairs), "gauss_r2")
        # PD(2)
        take(len(self.pd_edges2), "pd2")
        # Jastrow LR (R' = 1): single scalar a0
        take(1, "jastrow_lr_a0")
        # Residual Jastrow: single global delta scaling (proxy)
        take(1 if self.include_residual_jastrow else 0, "jastrow_res_delta")

        self.n_params = n

    def _prepare_hf(self) -> None:
        # Closed-shell HF configuration by default
        electrons = int(self.hamiltonian.get_electrons())
        n_alpha = electrons // 2 + (electrons % 2)
        n_beta = electrons // 2
        occ = [0] * self.Q
        if self.spin_interleaved:
            # alpha at even, beta at odd indices
            for p in range(min(self.N, n_alpha)):
                occ[self._a_idx(p)] = 1
            for p in range(min(self.N, n_beta)):
                occ[self._b_idx(p)] = 1
        else:
            # alpha block then beta block
            for p in range(min(self.N, n_alpha)):
                occ[self._a_idx(p)] = 1
            for p in range(min(self.N, n_beta)):
                occ[self._b_idx(p)] = 1
        qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=range(self.Q))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PDCASPBS-SAG-R2-LRJ (rev2) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # Reference state
        self._prepare_hf()

        # Helpers
        def a(p: int) -> int:
            return self._a_idx(p)

        def b(p: int) -> int:
            return self._b_idx(p)

        # Parameter slices
        s_pd1, e_pd1 = self._idx.get("pd1", (0, 0))
        s_cas, e_cas = self._idx.get("cas", (0, 0))
        s_gk, e_gk = self._idx.get("gauss_loc_kappa", (0, 0))
        s_gl, e_gl = self._idx.get("gauss_loc_lambda", (0, 0))
        s_pbs, e_pbs = self._idx.get("pbs", (0, 0))
        s_r2, e_r2 = self._idx.get("gauss_r2", (0, 0))
        s_pd2, e_pd2 = self._idx.get("pd2", (0, 0))
        s_jlr, e_jlr = self._idx.get("jastrow_lr_a0", (0, 0))
        s_jres, e_jres = self._idx.get("jastrow_res_delta", (0, 0))

        idx = s_pd1
        # U_PD^(1): pair-double (spin-adapted) via DoubleExcitation on [p_a, p_b, q_a, q_b]
        for (p, q) in self.pd_edges1:
            phi = params[idx]
            idx += 1
            qml.DoubleExcitation(phi=phi, wires=[a(p), b(p), a(q), b(q)])

        # U_CAS: on CAS window edges, apply spin-adapted single excitations + diagonal phases
        idx = s_cas
        for (p, q) in self.cas_edges:
            theta = params[idx]
            phi = params[idx + 1]
            zeta = params[idx + 2]
            idx += 3
            # Spin-adapted Givens on (p,q)
            qml.SingleExcitation(phi=theta, wires=[a(p), a(q)])
            qml.SingleExcitation(phi=theta, wires=[b(p), b(q)])
            # Relative number phase e^{-i phi (n_p - n_q)} up to a global phase -> RZ on p (+phi) and q (-phi)
            qml.RZ(phi=phi, wires=a(p))
            qml.RZ(phi=phi, wires=b(p))
            qml.RZ(phi=-phi, wires=a(q))
            qml.RZ(phi=-phi, wires=b(q))
            # Local pair interaction e^{-i zeta n_{pα} n_{pβ}} (implemented exactly up to global phase)
            # = RZ(-zeta/2) on a(p), b(p) and PauliRot(ZZ) with theta=zeta/2 on (a(p), b(p))
            qml.RZ(phi=-zeta / 2.0, wires=a(p))
            qml.RZ(phi=-zeta / 2.0, wires=b(p))
            qml.PauliRot(theta=zeta / 2.0, pauli_word="ZZ", wires=[a(p), b(p)])

        # U_G^{SA,loc}: local spin-adapted Gaussian layer (kappa on pairs) + per-orbital phase lambdas
        idx = s_gk
        for (p, q) in self.loc_pairs:
            kap = params[idx]
            idx += 1
            qml.SingleExcitation(phi=kap, wires=[a(p), a(q)])
            qml.SingleExcitation(phi=kap, wires=[b(p), b(q)])
        # per-orbital Z phases
        idx = s_gl
        for p in range(self.N):
            lam = params[idx]
            idx += 1
            qml.RZ(phi=lam, wires=a(p))
            qml.RZ(phi=lam, wires=b(p))

        # U_PBS: mode-compressed proxy by DoubleExcitation between disjoint spatial pairs
        idx = s_pbs
        for (m, n) in self.pbs_edges:
            th = params[idx]
            idx += 1
            qml.DoubleExcitation(phi=th, wires=[a(m), b(m), a(n), b(n)])

        # U_G^{SA,R2}: range-2 spin-adapted Gaussian
        idx = s_r2
        for (p, q) in self.r2_pairs:
            kap = params[idx]
            idx += 1
            qml.SingleExcitation(phi=kap, wires=[a(p), a(q)])
            qml.SingleExcitation(phi=kap, wires=[b(p), b(q)])

        # U_PD^(2)
        idx = s_pd2
        for (p, q) in self.pd_edges2:
            phi = params[idx]
            idx += 1
            qml.DoubleExcitation(phi=phi, wires=[a(p), b(p), a(q), b(q)])

        # U_J^{LR,pair}: LR pair-number Jastrow (R'=1) using Gaussian weights v_p
        # Implemented as exact on-site pair terms: e^{-i a0 * v_p^2 n_{pα} n_{pβ}}
        if e_jlr - s_jlr == 1:
            a0 = params[s_jlr]
            # center and weights
            mu = (self.N - 1) * 0.5
            two_sigma2 = 2.0 * (self.jastrow_sigma ** 2)
            for p in range(self.N):
                vp = qml.numpy.exp(-((p - mu) ** 2) / two_sigma2)
                zeta_eff = a0 * (vp ** 2)
                qml.RZ(phi=-zeta_eff / 2.0, wires=a(p))
                qml.RZ(phi=-zeta_eff / 2.0, wires=b(p))
                qml.PauliRot(theta=zeta_eff / 2.0, pauli_word="ZZ", wires=[a(p), b(p)])

        # U_J^{res,pair}: residual global coupling proxy (nearest-neighbour same-spin ZZ with global delta)
        if e_jres - s_jres == 1 and len(self.nn_pairs) > 0:
            delta = params[s_jres]
            mu = (self.N - 1) * 0.5
            two_sigma2 = 2.0 * (self.jastrow_sigma ** 2)
            for (p, q) in self.nn_pairs:
                w = qml.numpy.exp(-(((p - mu) ** 2) + ((q - mu) ** 2)) / two_sigma2)
                th = 0.5 * delta * w  # small proxy angle
                qml.PauliRot(theta=th, pauli_word="ZZ", wires=[a(p), a(q)])
                qml.PauliRot(theta=th, pauli_word="ZZ", wires=[b(p), b(q)])
        return
