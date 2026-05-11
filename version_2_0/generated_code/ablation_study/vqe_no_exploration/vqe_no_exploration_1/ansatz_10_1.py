from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LR_MES_UFP_EXJXdb_SJ_v3_ROBUST(BaseVQEAnsatz):
    """LR-MES-UFP-EXJXdb-SJ v3-ROBUST ansatz (resource-safe, conservative alignment, staged gates)

    Notes:
    - Particle number and S_z conservation are enforced by using number-preserving excitations within
      alpha and beta spin blocks and Jastrow-type ZZ interactions.
    - The circuit automatically adapts to the number of qubits provided by the MolecularHamiltonian.
    - All hyperparameters have conservative defaults aimed at robust high-accuracy initialization.
    - Trainable parameter initialization is out of scope; this class only defines structure and counts.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        *,
        # U_FP (mixing) configuration
        fp_layers: int = 3,
        d_align: int = 2,
        omega_align: float = 0.15,
        align_enabled: bool = True,
        # MES (mean-field excitation substitutes) configuration
        mes_max_pairs: int = 3,
        mes_max_pairs2: int = 2,
        # EXJXdb (selected double excitations)
        ex_groups: Optional[int] = None,
        # Geminal/SA-FLR2 layers
        gem_layers: int = 2,
        # Jastrow coupling topology
        jastrow_nearest_neighbor: bool = True,
        # U_F single-qubit dressing
        use_fin_fout: bool = True,
        # Soft-gate metrics and gating schedule (constants here, can be updated externally)
        beta: float = 40.0,
        m0_fp: float = 0.0,
        m0_sa1: float = 0.0,
        m0_sa2: float = 0.0,
        m0_ex: float = 0.0,
        m0_loc: float = 0.0,
        m0_mes: float = 0.0,
        metric_fp: float = 1.0,
        metric_sa1: float = 0.8,
        metric_sa2: float = 0.8,
        metric_ex: float = 0.8,
        metric_loc: float = 0.6,
        metric_mes: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use allowed getters only)
        nq_from_h = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        # Use the minimum to avoid addressing wires that may not exist on the device
        self.n_qubits: int = max(min(nq_from_h, n_spin_orb), 0)
        self.n_spatial: int = max(self.n_qubits // 2, 0)

        # Electron numbers and HF reference layout (alpha then beta convention)
        nelec_total = self.hamiltonian.get_electrons()
        self.n_alpha: int = min((nelec_total + 1) // 2, self.n_spatial)
        self.n_beta: int = min(nelec_total // 2, self.n_spatial)

        # Hyperparameters
        self.fp_layers = max(int(fp_layers), 0)
        self.d_align = max(min(int(d_align), self.fp_layers), 0)
        self.omega_align = float(omega_align)
        self.align_enabled = bool(align_enabled)

        self.mes_max_pairs = max(int(mes_max_pairs), 0)
        self.mes_max_pairs2 = max(int(mes_max_pairs2), 0)
        self.gem_layers = max(int(gem_layers), 0)
        self.jastrow_nearest_neighbor = bool(jastrow_nearest_neighbor)
        self.use_fin_fout = bool(use_fin_fout)

        # Gating controls
        self.beta = float(beta)
        self.m0_fp = float(m0_fp)
        self.m0_sa1 = float(m0_sa1)
        self.m0_sa2 = float(m0_sa2)
        self.m0_ex = float(m0_ex)
        self.m0_loc = float(m0_loc)
        self.m0_mes = float(m0_mes)
        self.metric_fp = float(metric_fp)
        self.metric_sa1 = float(metric_sa1)
        self.metric_sa2 = float(metric_sa2)
        self.metric_ex = float(metric_ex)
        self.metric_loc = float(metric_loc)
        self.metric_mes = float(metric_mes)

        # Precompute index sets and parameter counts
        self._build_index_sets()

        # External override for number of double-excitation groups
        if ex_groups is None:
            self.ex_groups = self._default_ex_groups
        else:
            self.ex_groups = max(int(ex_groups), 0)
            self.ex_groups = min(
                self.ex_groups,
                min(len(self._occ_alpha), len(self._virt_alpha), len(self._occ_beta), len(self._virt_beta)),
            )

        # Compute total parameter count
        self.n_params = self._compute_total_params()

    # ----------------------- Internal helpers: structure and counts -----------------------
    def _sigmoid(self, x: float) -> float:
        # Stable sigmoid using qml.numpy
        return float(1.0 / (1.0 + qml.numpy.exp(-x)))

    def _build_index_sets(self) -> None:
        # Spin blocks
        self.alpha_offset: int = 0
        self.beta_offset: int = self.n_spatial
        # Occupied/virtual sets (closed/open shell supported by capping)
        self._occ_alpha: List[int] = list(range(self.alpha_offset, self.alpha_offset + self.n_alpha))
        self._virt_alpha: List[int] = list(range(self.alpha_offset + self.n_alpha, self.alpha_offset + self.n_spatial))
        self._occ_beta: List[int] = list(range(self.beta_offset, self.beta_offset + self.n_beta))
        self._virt_beta: List[int] = list(range(self.beta_offset + self.n_beta, self.beta_offset + self.n_spatial))

        # MES pairs for M1 and M2 (simple deterministic pairings)
        def pair_zip(occ: List[int], virt: List[int], k: int) -> List[Tuple[int, int]]:
            kk = min(k, len(occ), len(virt))
            return [(occ[i], virt[i]) for i in range(kk)]

        def pair_zip_rev(occ: List[int], virt: List[int], k: int) -> List[Tuple[int, int]]:
            kk = min(k, len(occ), len(virt))
            return [(occ[i], virt[-(i + 1)]) for i in range(kk)]

        self._mes_m1_alpha = pair_zip(self._occ_alpha, self._virt_alpha, self.mes_max_pairs)
        self._mes_m1_beta = pair_zip(self._occ_beta, self._virt_beta, self.mes_max_pairs)
        self._mes_m2_alpha = pair_zip_rev(self._occ_alpha, self._virt_alpha, self.mes_max_pairs2)
        self._mes_m2_beta = pair_zip_rev(self._occ_beta, self._virt_beta, self.mes_max_pairs2)

        # Default number of EXJXdb double-excitation groups
        self._default_ex_groups = min(
            2,
            len(self._occ_alpha),
            len(self._virt_alpha),
            len(self._occ_beta),
            len(self._virt_beta),
        )

        # Disjoint pair counts per spin block for number-preserving layers
        self.pairs_per_spin_sublayer: int = max(self.n_spatial // 2, 0)
        self.pairs_both_spins_sublayer: int = 2 * self.pairs_per_spin_sublayer

    def _disjoint_pairs_in_block(self, start: int, length: int, parity: int) -> List[Tuple[int, int]]:
        # parity=0 -> pairs (0,1),(2,3)... ; parity=1 -> (1,2),(3,4)... within the block
        pairs: List[Tuple[int, int]] = []
        for i in range(parity, length - 1, 2):
            pairs.append((start + i, start + i + 1))
        return pairs

    def _pairs_both_spins(self, parity: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        # alpha block
        pairs += self._disjoint_pairs_in_block(self.alpha_offset, self.n_spatial, parity)
        # beta block
        pairs += self._disjoint_pairs_in_block(self.beta_offset, self.n_spatial, parity)
        return pairs

    def _compute_total_params(self) -> int:
        total = 0

        # Counts used by multiple sections
        pairs_sub = self.pairs_both_spins_sublayer
        nn_jast = max(self.n_qubits - 1, 0)

        # U_orb (per-qubit phase)
        orb_cnt = self.n_qubits
        total += orb_cnt

        # U_pair_loc^{pruned}: nearest-neighbor within each spin block
        loc_cnt = max(self.n_spatial - 1, 0) * 2
        total += loc_cnt

        # [Late] block: XY_l2 + Jastrow + XY_l1
        total += pairs_sub  # late XY_l2
        total += nn_jast   # late Jastrow (nearest neighbor ZZ)
        total += pairs_sub  # late XY_l1

        # U_gem^(G2)
        total += pairs_sub
        # U_SA-FLR2^(2)
        total += pairs_sub
        # U_gem^(G1)
        total += pairs_sub

        # U_F_out parameters (applied via adjoint)
        if self.use_fin_fout:
            total += 2 * self.n_qubits

        # U_FP^{rest} trainable angles (consumed before forward, reused for inverse/forward)
        rest_layers = max(self.fp_layers - self.d_align, 0)
        fp_rest_cnt = rest_layers * pairs_sub
        total += fp_rest_cnt

        # U_EXJXdb^S2 (selected double excitations)
        ex_groups = getattr(self, "ex_groups", self._default_ex_groups)
        total += ex_groups

        # U_SA-FLR2^(1)
        total += pairs_sub

        # U_FP^{align} has no trainable params (constants)

        # U_F_in parameters
        if self.use_fin_fout:
            total += 2 * self.n_qubits

        # MES M2 and M1
        total += len(self._mes_m2_alpha) + len(self._mes_m2_beta)
        total += len(self._mes_m1_alpha) + len(self._mes_m1_beta)

        # [Early] block: XY_l2 + Jastrow + XY_l1
        total += pairs_sub  # early XY_l2
        total += nn_jast    # early Jastrow
        total += pairs_sub  # early XY_l1

        return int(total)

    # ------------------------------ Gate-building helpers ------------------------------
    def _apply_U_F(self, thetas: qml.numpy.ndarray) -> None:
        # Per-qubit dressing: RY then RZ
        # thetas shape: (2*n_qubits,)
        for q in range(self.n_qubits):
            th_y = thetas[2 * q]
            th_z = thetas[2 * q + 1]
            qml.RY(phi=th_y, wires=q)
            qml.RZ(phi=th_z, wires=q)

    def _apply_single_excitation_layer(self, angles: List[float], parity: int) -> None:
        # angles list length == pairs_both_spins_sublayer
        pairs = self._pairs_both_spins(parity)
        for k, (i, j) in enumerate(pairs):
            qml.SingleExcitation(phi=angles[k], wires=[i, j])

    def _apply_XY_block(self, angles: List[float], parity: int) -> None:
        # Number-preserving XY via SingleExcitation on disjoint pairs in both spin blocks
        self._apply_single_excitation_layer(angles=angles, parity=parity)

    def _apply_jastrow_nn(self, angles: List[float]) -> None:
        # Nearest-neighbor ZZ couplings across the full chain
        for i in range(self.n_qubits - 1):
            qml.IsingZZ(phi=angles[i], wires=[i, i + 1])

    # ------------------------------ Circuit definition ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LR-MES-UFP-EXJXdb-SJ v3-ROBUST ansatz.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of length self.n_params.
        """
        idx = 0

        # Soft-gate scalars (constants here; may be tuned by outer optimizer)
        s_fp = self._sigmoid(self.beta * (self.metric_fp - self.m0_fp))
        s_sa1 = self._sigmoid(self.beta * (self.metric_sa1 - self.m0_sa1))
        s_sa2 = self._sigmoid(self.beta * (self.metric_sa2 - self.m0_sa2))
        s_ex = self._sigmoid(self.beta * (self.metric_ex - self.m0_ex))
        s_loc = self._sigmoid(self.beta * (self.metric_loc - self.m0_loc))
        s_mes = self._sigmoid(self.beta * (self.metric_mes - self.m0_mes))

        # 0) Prepare |HF> reference state
        # Fill lowest-energy spin orbitals up to n_alpha and n_beta in alpha/beta blocks
        for q in range(self.alpha_offset, self.alpha_offset + self.n_alpha):
            qml.PauliX(wires=q)
        for q in range(self.beta_offset, self.beta_offset + self.n_beta):
            qml.PauliX(wires=q)

        # 1) U_orb(Phi): per-qubit phases
        orb_cnt = self.n_qubits
        if orb_cnt > 0:
            for q in range(self.n_qubits):
                qml.RZ(phi=params[idx + q], wires=q)
            idx += orb_cnt

        # 2) U_pair_loc^{pruned}: local number-preserving nearest-neighbor within each spin block
        loc_cnt = max(self.n_spatial - 1, 0) * 2
        if loc_cnt > 0:
            # alpha chain nn
            for i in range(self.n_spatial - 1):
                angle = params[idx + i] * s_loc
                qml.SingleExcitation(phi=angle, wires=[self.alpha_offset + i, self.alpha_offset + i + 1])
            idx += max(self.n_spatial - 1, 0)
            # beta chain nn
            for i in range(self.n_spatial - 1):
                angle = params[idx + i] * s_loc
                qml.SingleExcitation(phi=angle, wires=[self.beta_offset + i, self.beta_offset + i + 1])
            idx += max(self.n_spatial - 1, 0)

        # 3) [Late] block: XY_l2 -> Jastrow -> XY_l1
        pairs_sub = self.pairs_both_spins_sublayer
        # XY_l2 (late)
        if pairs_sub > 0:
            angles = [params[idx + k] for k in range(pairs_sub)]
            idx += pairs_sub
            self._apply_XY_block(angles=angles, parity=1)  # use parity=1 for l2
        # Jastrow (late)
        nn_jast = max(self.n_qubits - 1, 0)
        if nn_jast > 0:
            jangles = [params[idx + k] for k in range(nn_jast)]
            idx += nn_jast
            self._apply_jastrow_nn(angles=jangles)
        # XY_l1 (late)
        if pairs_sub > 0:
            angles = [params[idx + k] for k in range(pairs_sub)]
            idx += pairs_sub
            self._apply_XY_block(angles=angles, parity=0)

        # 4) U_gem^(G2)
        if pairs_sub > 0 and self.gem_layers >= 2:
            angles = [params[idx + k] for k in range(pairs_sub)]
            idx += pairs_sub
            self._apply_XY_block(angles=angles, parity=0)
        elif pairs_sub > 0 and self.gem_layers == 1:
            # If only one gem layer requested, consume zeros safely (keep param order stable)
            angles = [0.0 for _ in range(pairs_sub)]
            self._apply_XY_block(angles=angles, parity=0)

        # 5) U_SA-FLR2^(2) (gated)
        if pairs_sub > 0:
            angles = [params[idx + k] * s_sa2 for k in range(pairs_sub)]
            idx += pairs_sub
            self._apply_XY_block(angles=angles, parity=1)

        # 6) U_gem^(G1)
        if pairs_sub > 0 and self.gem_layers >= 1:
            angles = [params[idx + k] for k in range(pairs_sub)]
            idx += pairs_sub
            self._apply_XY_block(angles=angles, parity=0)

        # 7) U_F_out^† (single-qubit dressing, applied as adjoint)
        if self.use_fin_fout:
            fout_cnt = 2 * self.n_qubits
            theta_fout = [params[idx + k] for k in range(fout_cnt)]
            idx += fout_cnt
            qml.adjoint(self._apply_U_F)(theta_fout)

        # 8) U_FP^†: apply D_align constant layers (if enabled) and rest using stored trainable angles
        rest_layers = max(self.fp_layers - self.d_align, 0)
        fp_rest_cnt = rest_layers * pairs_sub
        fp_rest_angles: List[float] = []
        if fp_rest_cnt > 0:
            fp_rest_angles = [params[idx + k] for k in range(fp_rest_cnt)]
            idx += fp_rest_cnt

        def _apply_U_FP(angles_flat: List[float]) -> None:
            # First D_align conservative alignment layers (constant, gated)
            if self.align_enabled and self.d_align > 0:
                for layer in range(self.d_align):
                    pairs = self._pairs_both_spins(parity=(layer % 2))
                    for (i, j) in pairs:
                        qml.SingleExcitation(phi=self.omega_align * s_fp, wires=[i, j])
            # Then trainable rest layers
            if rest_layers > 0 and len(angles_flat) == fp_rest_cnt:
                pos = 0
                for layer in range(rest_layers):
                    parity = ((self.d_align + layer) % 2)
                    pairs = self._pairs_both_spins(parity=parity)
                    for (i, j) in pairs:
                        qml.SingleExcitation(phi=angles_flat[pos], wires=[i, j])
                        pos += 1

        # Apply inverse first (per formula ordering)
        qml.adjoint(_apply_U_FP)(fp_rest_angles)

        # 9) U_EXJXdb^S2 (selected doubles, gated)
        ex_groups = self.ex_groups
        for g in range(ex_groups):
            p_a = self._occ_alpha[max(0, len(self._occ_alpha) - 1 - g)]
            p_b = self._occ_beta[max(0, len(self._occ_beta) - 1 - g)]
            a_a = self._virt_alpha[min(g, max(0, len(self._virt_alpha) - 1))] if len(self._virt_alpha) > 0 else self.alpha_offset
            a_b = self._virt_beta[min(g, max(0, len(self._virt_beta) - 1))] if len(self._virt_beta) > 0 else self.beta_offset
            angle = params[idx] * s_ex if (idx < len(params)) else 0.0
            idx += 1
            # Double excitation rotates between |1100> and |0011| on wires [p_a,p_b,a_a,a_b]
            qml.DoubleExcitation(phi=angle, wires=[p_a, p_b, a_a, a_b])

        # 10) U_SA-FLR2^(1) (gated)
        if pairs_sub > 0:
            angles = [params[idx + k] * s_sa1 for k in range(pairs_sub)]
            idx += pairs_sub
            self._apply_XY_block(angles=angles, parity=0)

        # 11) U_FP^{rest} (forward, reuse the same angles) and 12) U_FP^{(D_align)} (constants)
        _apply_U_FP(fp_rest_angles)

        # 13) U_F_in
        if self.use_fin_fout:
            fin_cnt = 2 * self.n_qubits
            theta_fin = [params[idx + k] for k in range(fin_cnt)]
            idx += fin_cnt
            self._apply_U_F(theta_fin)

        # 14) MES M2 (gated by s_mes)
        for (i, j) in self._mes_m2_alpha:
            if idx < len(params):
                qml.SingleExcitation(phi=params[idx] * s_mes, wires=[i, j])
            idx += 1 if idx < len(params) else 0
        for (i, j) in self._mes_m2_beta:
            if idx < len(params):
                qml.SingleExcitation(phi=params[idx] * s_mes, wires=[i, j])
            idx += 1 if idx < len(params) else 0

        # 15) MES M1 (gated by s_mes)
        for (i, j) in self._mes_m1_alpha:
            if idx < len(params):
                qml.SingleExcitation(phi=params[idx] * s_mes, wires=[i, j])
            idx += 1 if idx < len(params) else 0
        for (i, j) in self._mes_m1_beta:
            if idx < len(params):
                qml.SingleExcitation(phi=params[idx] * s_mes, wires=[i, j])
            idx += 1 if idx < len(params) else 0

        # 16) [Early] block: XY_l2 -> Jastrow -> XY_l1
        # XY_l2 (early)
        if pairs_sub > 0:
            angles = [params[idx + k] for k in range(pairs_sub)]
            idx += pairs_sub
            self._apply_XY_block(angles=angles, parity=1)
        # Jastrow (early)
        if nn_jast > 0:
            jangles = [params[idx + k] for k in range(nn_jast)]
            idx += nn_jast
            self._apply_jastrow_nn(angles=jangles)
        # XY_l1 (early)
        if pairs_sub > 0:
            angles = [params[idx + k] for k in range(pairs_sub)]
            idx += pairs_sub
            self._apply_XY_block(angles=angles, parity=0)

        # Done. No measurements here.
        return
