from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPD_LF_CAS_PBS_SAG_IRLRJ_v3(BaseVQEAnsatz):
    """TwinPD-LF-CAS-PBS-SAG-IRLRJ-v3 ansatz (hardware- and measurement-aware proxy).

    Structure:
        |Psi> = U_PD(1) U_CAS U_G^SA,loc U_PBS U_PD(2) U_G^SA,R2 U_J^LR,irrep U_J^res |HF>

    Spin ordering is interleaved by default: a(p)=2p, b(p)=2p+1.

    Args:
        device: execution device
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        d_loc (int, optional): locality for first SA-Gaussian layer (distance <= d_loc). Default: 2
        r2_range (int, optional): range for second SA-Gaussian layer. Default: 2
        cas_orbitals (Optional[int], optional): CAS window size in spatial orbitals. If None, use
            Hamiltonian active orbitals if available, else ceil(0.2*N) with min 4. Default: None
        include_pbs (bool, optional): include PBS layer (pair-mode coupling). Default: True
        spin_interleaved (bool, optional): use interleaved spin wires. Default: True
        spin_mode (str, optional): 'tie' (alpha/beta parameters tied) or 'free' (independent).
            Affects SingleExcitation layers (CAS and SAG). Default: 'tie'
        pbs_pairing (str, optional): PBS pairing pattern; 'alternating' uses (0,1),(2,3),.... Default: 'alternating'
        R_prime (int, optional): number of long-range Jastrow irrep modes. Default: 1
        j_lr_max_dist (int, optional): max spatial distance used for off-site LR Jastrow ZZ couplings. Default: 2
        jastrow_sigma (float, optional): width for Gaussian IRREP weight. Default: 1.5
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        d_loc: int = 2,
        r2_range: int = 2,
        cas_orbitals: Optional[int] = None,
        include_pbs: bool = True,
        spin_interleaved: bool = True,
        spin_mode: str = "tie",
        pbs_pairing: str = "alternating",
        R_prime: int = 1,
        j_lr_max_dist: int = 2,
        jastrow_sigma: float = 1.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Sizes via allowed accessors
        spin_orbs = self.hamiltonian.get_spin_orbitals()
        if spin_orbs is None or spin_orbs <= 0:
            spin_orbs = self.n_qubits
        # Ensure we do not request more wires than available on the device/hamiltonian
        self.Q = int(min(spin_orbs, self.n_qubits))
        self.N = self.Q // 2  # spatial orbitals

        # Hyperparameters
        self.d_loc = int(max(0, d_loc))
        self.r2_range = int(max(1, r2_range))
        self.include_pbs = bool(include_pbs)
        self.spin_interleaved = bool(spin_interleaved)
        self.spin_mode = spin_mode if spin_mode in ("tie", "free") else "tie"
        self.pbs_pairing = pbs_pairing
        self.R_prime = int(max(1, R_prime))
        self.j_lr_max_dist = int(max(0, j_lr_max_dist))
        self.jastrow_sigma = float(max(1e-3, jastrow_sigma))

        # CAS size
        cas_default = max(4, (self.N + 4) // 5)  # ~ceil(0.2N)
        try:
            active_orbs = self.hamiltonian.get_active_orbitals()
        except Exception:
            active_orbs = 0
        if active_orbs is None or active_orbs <= 0:
            active_orbs = cas_default
        if cas_orbitals is not None and cas_orbitals > 0:
            active_orbs = int(cas_orbitals)
        self.n_cas = min(self.N, max(2, active_orbs))

        # Wire index helpers
        def a_idx(p: int) -> int:
            return 2 * p if self.spin_interleaved else p

        def b_idx(p: int) -> int:
            return 2 * p + 1 if self.spin_interleaved else (p + self.N)

        self._a_idx = a_idx
        self._b_idx = b_idx

        # Connectivity builders
        def nn_tiled(offset: int) -> List[Tuple[int, int]]:
            return [(p, p + 1) for p in range(offset, self.N - 1, 2)] if self.N > 1 else []

        def pairs_within_range(max_dist: int) -> List[Tuple[int, int]]:
            edges: List[Tuple[int, int]] = []
            for d in range(1, max_dist + 1):
                for p in range(self.N - d):
                    edges.append((p, p + d))
            return edges

        # Twin PD layers: tiled nearest-neighbour edges with offsets 0 and 1
        self.pd_edges1: List[Tuple[int, int]] = nn_tiled(0)
        self.pd_edges2: List[Tuple[int, int]] = nn_tiled(1)

        # CAS edges: nearest-neighbour inside CAS window
        self.cas_edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.n_cas - 1)]

        # SAG local and range-2 pairs
        self.loc_pairs: List[Tuple[int, int]] = pairs_within_range(max(1, self.d_loc)) if self.N > 1 else []
        self.r2_pairs: List[Tuple[int, int]] = pairs_within_range(max(1, self.r2_range)) if self.N > 1 else []

        # PBS edges (isometry-compressed proxy): disjoint alternating pairs
        self.pbs_edges: List[Tuple[int, int]] = []
        if self.include_pbs and self.N > 1:
            if self.pbs_pairing == "alternating":
                for k in range(0, self.N - 1, 2):
                    self.pbs_edges.append((k, k + 1))

        # Residual Jastrow sparse graph: degree up to 2 (nearest and next-nearest)
        self.res_pairs: List[Tuple[int, int]] = []
        for d in (1, 2):
            for p in range(self.N - d):
                self.res_pairs.append((p, p + d))

        # Parameter indexing
        self._idx = {}
        n_total = 0

        def take(count: int, key: str) -> None:
            nonlocal n_total
            self._idx[key] = (n_total, n_total + count)
            n_total += count

        # PD(1): one angle per edge
        take(len(self.pd_edges1), "pd1")
        # CAS: per edge -> theta (1 or 2 if free), phi, zeta
        cas_theta_cnt = len(self.cas_edges) * (2 if self.spin_mode == "free" else 1)
        take(cas_theta_cnt, "cas_theta")
        take(len(self.cas_edges), "cas_phi")
        take(len(self.cas_edges), "cas_zeta")
        # SAG local: kappa per pair (1 or 2 if free) + lambda per orbital
        sag_loc_kappa_cnt = len(self.loc_pairs) * (2 if self.spin_mode == "free" else 1)
        take(sag_loc_kappa_cnt, "sag_loc_kappa")
        take(self.N, "sag_loc_lambda")
        # PBS: one angle per edge
        take(len(self.pbs_edges), "pbs")
        # PD(2):
        take(len(self.pd_edges2), "pd2")
        # SAG R2:
        sag_r2_kappa_cnt = len(self.r2_pairs) * (2 if self.spin_mode == "free" else 1)
        take(sag_r2_kappa_cnt, "sag_r2_kappa")
        # Jastrow LR IRREP: a_r for r in 1..R'
        take(self.R_prime, "jlr_a")
        # Residual Jastrow: single global delta
        take(1, "jres_delta")

        self.n_params = n_total

    def _prepare_hf(self) -> None:
        # Closed/open-shell HF config based on electrons
        electrons = int(self.hamiltonian.get_electrons())
        n_alpha = electrons // 2 + (electrons % 2)
        n_beta = electrons // 2
        occ = [0] * self.Q
        for p in range(min(self.N, n_alpha)):
            occ[self._a_idx(p)] = 1
        for p in range(min(self.N, n_beta)):
            occ[self._b_idx(p)] = 1
        qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=range(self.Q))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the TwinPD-LF-CAS-PBS-SAG-IRLRJ-v3 circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters (n_params,)
        """
        self._prepare_hf()

        # Wire helpers
        def a(p: int) -> int:
            return self._a_idx(p)

        def b(p: int) -> int:
            return self._b_idx(p)

        # Slice helpers
        s_pd1, e_pd1 = self._idx["pd1"]
        s_cas_t, e_cas_t = self._idx["cas_theta"]
        s_cas_p, e_cas_p = self._idx["cas_phi"]
        s_cas_z, e_cas_z = self._idx["cas_zeta"]
        s_slk, e_slk = self._idx["sag_loc_kappa"]
        s_sll, e_sll = self._idx["sag_loc_lambda"]
        s_pbs, e_pbs = self._idx["pbs"]
        s_pd2, e_pd2 = self._idx["pd2"]
        s_sr2, e_sr2 = self._idx["sag_r2_kappa"]
        s_jlr, e_jlr = self._idx["jlr_a"]
        s_jres, e_jres = self._idx["jres_delta"]

        # U_PD^(1): spin-adapted pair doubles on tiled NN edges
        k = s_pd1
        for (p, q) in self.pd_edges1:
            qml.DoubleExcitation(phi=params[k], wires=[a(p), b(p), a(q), b(q)])
            k += 1

        # U_CAS: per CAS edge
        # cas_theta may be tied or free per spin
        kt = s_cas_t
        kp = s_cas_p
        kz = s_cas_z
        for (p, q) in self.cas_edges:
            if self.spin_mode == "free":
                th_a = params[kt]
                th_b = params[kt + 1]
                kt += 2
            else:
                th_a = th_b = params[kt]
                kt += 1
            qml.SingleExcitation(phi=th_a, wires=[a(p), a(q)])
            qml.SingleExcitation(phi=th_b, wires=[b(p), b(q)])
            # Relative number phase e^{-i phi (n_p - n_q)} (up to global phase)
            phi_rel = params[kp]
            kp += 1
            qml.RZ(phi=phi_rel, wires=a(p))
            qml.RZ(phi=phi_rel, wires=b(p))
            qml.RZ(phi=-phi_rel, wires=a(q))
            qml.RZ(phi=-phi_rel, wires=b(q))
            # On-site pair interaction on orbital p: e^{-i zeta n_{pα} n_{pβ}}
            zeta_p = params[kz]
            kz += 1
            qml.RZ(phi=-zeta_p / 2.0, wires=a(p))
            qml.RZ(phi=-zeta_p / 2.0, wires=b(p))
            qml.PauliRot(theta=zeta_p / 2.0, pauli_word="ZZ", wires=[a(p), b(p)])

        # U_G^{SA,loc}: local spin-adapted matchgates + per-orbital phases
        k = s_slk
        for (p, q) in self.loc_pairs:
            if self.spin_mode == "free":
                kap_a = params[k]
                kap_b = params[k + 1]
                k += 2
            else:
                kap_a = kap_b = params[k]
                k += 1
            qml.SingleExcitation(phi=kap_a, wires=[a(p), a(q)])
            qml.SingleExcitation(phi=kap_b, wires=[b(p), b(q)])
        k = s_sll
        for p in range(self.N):
            lam = params[k]
            k += 1
            qml.RZ(phi=lam, wires=a(p))
            qml.RZ(phi=lam, wires=b(p))

        # U_PBS: compressed pairing between disjoint spatial pairs
        k = s_pbs
        for (m, n) in self.pbs_edges:
            qml.DoubleExcitation(phi=params[k], wires=[a(m), b(m), a(n), b(n)])
            k += 1

        # U_PD^(2)
        k = s_pd2
        for (p, q) in self.pd_edges2:
            qml.DoubleExcitation(phi=params[k], wires=[a(p), b(p), a(q), b(q)])
            k += 1

        # U_G^{SA,R2}
        k = s_sr2
        for (p, q) in self.r2_pairs:
            if self.spin_mode == "free":
                kap_a = params[k]
                kap_b = params[k + 1]
                k += 2
            else:
                kap_a = kap_b = params[k]
                k += 1
            qml.SingleExcitation(phi=kap_a, wires=[a(p), a(q)])
            qml.SingleExcitation(phi=kap_b, wires=[b(p), b(q)])

        # U_J^{LR,irrep}: R' modes with IRREP weights (r=0 Gaussian; r>=1 cosine modes)
        if e_jlr > s_jlr:
            mu = 0.5 * (self.N - 1)
            two_sigma2 = 2.0 * (self.jastrow_sigma ** 2)
            # Precompute weights v_{r,p}
            v_modes: List[List[float]] = []
            for r in range(self.R_prime):
                if r == 0:
                    v = [qml.numpy.exp(-((p - mu) ** 2) / two_sigma2) for p in range(self.N)]
                else:
                    # cosine irrep-like mode
                    v = [qml.numpy.cos((r * qml.numpy.pi * (p + 0.5)) / max(1, self.N)) for p in range(self.N)]
                # normalize to max 1 for stability
                vmax = float(qml.numpy.maximum(1e-12, qml.numpy.max(qml.numpy.abs(qml.numpy.array(v)))))
                v = [vp / vmax for vp in v]
                v_modes.append(v)
            # Apply per-mode a_r
            for r in range(self.R_prime):
                a_r = params[s_jlr + r]
                v = v_modes[r]
                # On-site pair terms: e^{-i a_r v_p^2 n_{pα} n_{pβ}}
                for p in range(self.N):
                    zeta_eff = a_r * (v[p] ** 2)
                    qml.RZ(phi=-zeta_eff / 2.0, wires=a(p))
                    qml.RZ(phi=-zeta_eff / 2.0, wires=b(p))
                    qml.PauliRot(theta=zeta_eff / 2.0, pauli_word="ZZ", wires=[a(p), b(p)])
                # Sparse off-site same-spin couplings up to j_lr_max_dist
                for d in range(1, max(0, self.j_lr_max_dist) + 1):
                    for p in range(self.N - d):
                        q = p + d
                        gamma = a_r * v[p] * v[q]
                        # Map e^{-i gamma n_i n_j}: add RZ(-gamma/2) on each + ZZ(theta=gamma/2)
                        qml.RZ(phi=-gamma / 2.0, wires=a(p))
                        qml.RZ(phi=-gamma / 2.0, wires=a(q))
                        qml.PauliRot(theta=gamma / 2.0, pauli_word="ZZ", wires=[a(p), a(q)])
                        qml.RZ(phi=-gamma / 2.0, wires=b(p))
                        qml.RZ(phi=-gamma / 2.0, wires=b(q))
                        qml.PauliRot(theta=gamma / 2.0, pauli_word="ZZ", wires=[b(p), b(q)])

        # U_J^{res}: residual sparse global coupling with single delta parameter
        if e_jres > s_jres:
            delta = params[s_jres]
            # Locality-biased weights for residual graph
            mu = 0.5 * (self.N - 1)
            two_sigma2 = 2.0 * (self.jastrow_sigma ** 2)
            for (p, q) in self.res_pairs:
                w = qml.numpy.exp(-(((p - mu) ** 2) + ((q - mu) ** 2)) / two_sigma2)
                th = 0.5 * delta * w
                qml.PauliRot(theta=th, pauli_word="ZZ", wires=[a(p), a(q)])
                qml.PauliRot(theta=th, pauli_word="ZZ", wires=[b(p), b(q)])
        return
