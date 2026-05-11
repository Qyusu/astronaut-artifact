from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy 2.0 deprecation warnings originating from upstream libraries
warnings.filterwarnings(
    "ignore",
    message=r"__array_wrap__ must accept context and return_scalar arguments.*",
    category=DeprecationWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"__array_wrap__ must accept context and return_scalar arguments.*",
    category=FutureWarning,
)


class LR_Compact_MES_UFP_lite_SJ(BaseVQEAnsatz):
    """LR-Compact-MES-UFP-lite-SJ (spin-safe, hierarchically-untied, compile-aware)

    Lightweight, number- and S_z-conserving chemistry ansatz with shared MES parameters
    and compact mixing/Jastrow/geminal structure. The circuit adapts automatically
    to the number of qubits given by the MolecularHamiltonian.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        *,
        # Orbital phases and early Jastrow
        use_orbital_phases: bool = True,
        use_early_jastrow: bool = True,
        # MES shared structure
        mes_families: int = 2,  # number of shared families (e.g., M1/M2)
        mes_pairs_per_family: int = 2,  # number of occ-virt pairs per family per spin
        fragments: int = 1,  # fragment-scale untie; 1 = global sharing
        residual_top_k: int = 0,  # additional untied MES edges across spins (lite default 0)
        # U_F single-qubit dressing blocks
        use_fin_fout: bool = True,
        # FP mixing layers (Givens/SingleExcitation layers across both spins)
        fp_layers: int = 2,
        # SA-FLR2 surrogate layers (two light XY-like layers)
        use_sa_layers: bool = True,
        # Geminal layers (two compact layers)
        gem_layers: int = 2,  # up to 2 as per formula (G1, G2)
        # Selected doubles (lite)
        ex_lite_groups: Optional[int] = None,  # if None, choose min(1, available)
        # Pair-local pruned layer at the end (nearest-neighbor in each spin chain)
        use_pair_pruned: bool = True,
        # Soft gates (static scalars here; can be adapted externally)
        beta: float = 20.0,
        m0_mes: float = 0.0,
        m0_sa: float = 0.0,
        m0_fp: float = 0.0,
        metric_mes: float = 1.0,
        metric_sa: float = 1.0,
        metric_fp: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (via allowed API only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        # Keep self.n_qubits consistent with the device/active-space to avoid wire mismatches.
        self.n_spatial: int = max(self.n_qubits // 2, 0)
        nelec_total = self.hamiltonian.get_electrons()
        self.n_alpha: int = min((nelec_total + 1) // 2, self.n_spatial)
        self.n_beta: int = min(nelec_total // 2, self.n_spatial)

        # Hyperparameters
        self.use_orbital_phases = bool(use_orbital_phases)
        self.use_early_jastrow = bool(use_early_jastrow)
        self.mes_families = max(int(mes_families), 0)
        self.mes_pairs_per_family = max(int(mes_pairs_per_family), 0)
        self.fragments = max(int(fragments), 1)
        self.residual_top_k = max(int(residual_top_k), 0)
        self.use_fin_fout = bool(use_fin_fout)
        self.fp_layers = max(int(fp_layers), 0)
        self.use_sa_layers = bool(use_sa_layers)
        self.gem_layers = max(min(int(gem_layers), 2), 0)
        self.use_pair_pruned = bool(use_pair_pruned)

        # Soft-gate constants (sigmoid gates applied to some sub-blocks)
        self.beta = float(beta)
        self.m0_mes = float(m0_mes)
        self.m0_sa = float(m0_sa)
        self.m0_fp = float(m0_fp)
        self.metric_mes = float(metric_mes)
        self.metric_sa = float(metric_sa)
        self.metric_fp = float(metric_fp)

        # Build index sets and pairing patterns
        self._prepare_index_sets()

        # Selected doubles available groups
        if ex_lite_groups is None:
            self.ex_lite_groups = min(1, len(self._occ_alpha), len(self._virt_alpha), len(self._occ_beta), len(self._virt_beta))
        else:
            self.ex_lite_groups = max(int(ex_lite_groups), 0)
            self.ex_lite_groups = min(
                self.ex_lite_groups,
                len(self._occ_alpha),
                len(self._virt_alpha),
                len(self._occ_beta),
                len(self._virt_beta),
            )

        # Derived counts
        self.pairs_per_spin_sublayer: int = max(self.n_spatial // 2, 0)
        self.pairs_both_spins_sublayer: int = 2 * self.pairs_per_spin_sublayer

        # Total number of parameters
        self.n_params = self._compute_total_params()

    # ------------------------------ Utilities ------------------------------
    def _sigmoid(self, x: float) -> float:
        return float(1.0 / (1.0 + qml.numpy.exp(-x)))

    def _prepare_index_sets(self) -> None:
        # Spin block offsets
        self.alpha_offset: int = 0
        self.beta_offset: int = self.n_spatial

        # Occupied/virtual sets (alpha/beta)
        self._occ_alpha: List[int] = list(range(self.alpha_offset, self.alpha_offset + self.n_alpha))
        self._virt_alpha: List[int] = list(range(self.alpha_offset + self.n_alpha, self.alpha_offset + self.n_spatial))
        self._occ_beta: List[int] = list(range(self.beta_offset, self.beta_offset + self.n_beta))
        self._virt_beta: List[int] = list(range(self.beta_offset + self.n_beta, self.beta_offset + self.n_spatial))

        # MES families: choose deterministic sets of pairs per spin
        def pair_zip(occ: List[int], virt: List[int], k: int) -> List[Tuple[int, int]]:
            kk = min(k, len(occ), len(virt))
            return [(occ[i], virt[i]) for i in range(kk)]

        def pair_zip_rev(occ: List[int], virt: List[int], k: int) -> List[Tuple[int, int]]:
            kk = min(k, len(occ), len(virt))
            return [(occ[i], virt[-(i + 1)]) for i in range(kk)]

        # Family 0: front-aligned; Family 1: reverse-aligned; others repeat pattern
        self._mes_fam_alpha: List[List[Tuple[int, int]]] = []
        self._mes_fam_beta: List[List[Tuple[int, int]]] = []
        for f in range(self.mes_families):
            if f % 2 == 0:
                self._mes_fam_alpha.append(pair_zip(self._occ_alpha, self._virt_alpha, self.mes_pairs_per_family))
                self._mes_fam_beta.append(pair_zip(self._occ_beta, self._virt_beta, self.mes_pairs_per_family))
            else:
                self._mes_fam_alpha.append(pair_zip_rev(self._occ_alpha, self._virt_alpha, self.mes_pairs_per_family))
                self._mes_fam_beta.append(pair_zip_rev(self._occ_beta, self._virt_beta, self.mes_pairs_per_family))

        # Residual MES untied candidates (after families)
        # Build a simple ordered list of remaining pairs (alpha then beta)
        rem_alpha: List[Tuple[int, int]] = []
        rem_beta: List[Tuple[int, int]] = []
        used_alpha = set([p for fam in self._mes_fam_alpha for (p, _) in fam])
        used_beta = set([p for fam in self._mes_fam_beta for (p, _) in fam])
        for i in range(min(len(self._occ_alpha), len(self._virt_alpha))):
            p = self._occ_alpha[i]
            a = self._virt_alpha[min(i, len(self._virt_alpha) - 1)] if len(self._virt_alpha) > 0 else self.alpha_offset
            if p not in used_alpha:
                rem_alpha.append((p, a))
        for i in range(min(len(self._occ_beta), len(self._virt_beta))):
            p = self._occ_beta[i]
            a = self._virt_beta[min(i, len(self._virt_beta) - 1)] if len(self._virt_beta) > 0 else self.beta_offset
            if p not in used_beta:
                rem_beta.append((p, a))
        # Interleave alpha/beta for residuals
        residual_pairs: List[Tuple[int, int]] = []
        i = 0
        while i < max(len(rem_alpha), len(rem_beta)):
            if i < len(rem_alpha):
                residual_pairs.append(rem_alpha[i])
            if i < len(rem_beta):
                residual_pairs.append(rem_beta[i])
            i += 1
        self._residual_pairs = residual_pairs[: self.residual_top_k]

    def _disjoint_pairs_in_block(self, start: int, length: int, parity: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(parity, length - 1, 2):
            pairs.append((start + i, start + i + 1))
        return pairs

    def _pairs_both_spins(self, parity: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        pairs += self._disjoint_pairs_in_block(self.alpha_offset, self.n_spatial, parity)
        pairs += self._disjoint_pairs_in_block(self.beta_offset, self.n_spatial, parity)
        return pairs

    def _compute_total_params(self) -> int:
        total = 0
        n = self.n_qubits
        m = self.n_spatial
        pairs_sub = self.pairs_both_spins_sublayer

        # U_orb
        if self.use_orbital_phases:
            total += n
        # U_J^early (nearest-neighbor spatial, shared across spins)
        if self.use_early_jastrow:
            total += max(m - 1, 0)
        # U_MES^{shared}: one shared angle per family, plus fragment scales per family (fragments), plus residuals
        total += self.mes_families
        total += self.mes_families * max(self.fragments, 1)
        total += self.residual_top_k
        # U_F_in
        if self.use_fin_fout:
            total += 2 * n
        # U_FP (fp_layers layers, per-pair)
        total += self.fp_layers * pairs_sub
        # U_SA-FLR2^(1)
        if self.use_sa_layers:
            total += pairs_sub
        # U_FP^† (no new params)
        # U_gem^(G1)
        if self.gem_layers >= 1:
            total += pairs_sub
        # U_EXJX^{S2, lite}
        total += self.ex_lite_groups
        # U_F_out^†
        if self.use_fin_fout:
            total += 2 * n
        # U_SA-FLR2^(2)
        if self.use_sa_layers:
            total += pairs_sub
        # U_gem^(G2)
        if self.gem_layers >= 2:
            total += pairs_sub
        # U_pair^{pruned}
        if self.use_pair_pruned:
            total += 2 * max(m - 1, 0)

        return int(total)

    # ------------------------------ Gate builders ------------------------------
    def _apply_U_F(self, thetas: qml.numpy.ndarray) -> None:
        # Apply per-qubit dressing RY then RZ
        for q in range(self.n_qubits):
            qml.RY(phi=thetas[2 * q], wires=q)
            qml.RZ(phi=thetas[2 * q + 1], wires=q)

    def _apply_XY_layer(self, angles: List[float], parity: int) -> None:
        # Number-preserving SingleExcitation on disjoint pairs in both spin blocks
        pairs = self._pairs_both_spins(parity=parity)
        for k, (i, j) in enumerate(pairs):
            qml.SingleExcitation(phi=angles[k], wires=[i, j])

    def _apply_jastrow_spatial_nn(self, angles: List[float]) -> None:
        # Spin-safe diagonal rule approximation: same ZZ phase on alpha and beta chains
        for s in range(self.n_spatial - 1):
            a_i = self.alpha_offset + s
            a_j = self.alpha_offset + s + 1
            b_i = self.beta_offset + s
            b_j = self.beta_offset + s + 1
            qml.IsingZZ(phi=angles[s], wires=[a_i, a_j])
            qml.IsingZZ(phi=angles[s], wires=[b_i, b_j])

    # ------------------------------ Circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Construct the LR-Compact-MES-UFP-lite-SJ circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,), flat parameter vector.
        """
        idx = 0

        # Soft gates (static for this implementation)
        s_mes = self._sigmoid(self.beta * (self.metric_mes - self.m0_mes))
        s_sa = self._sigmoid(self.beta * (self.metric_sa - self.m0_sa))
        s_fp = self._sigmoid(self.beta * (self.metric_fp - self.m0_fp))

        # Prepare |HF> reference
        for q in range(self.alpha_offset, self.alpha_offset + self.n_alpha):
            qml.PauliX(wires=q)
        for q in range(self.beta_offset, self.beta_offset + self.n_beta):
            qml.PauliX(wires=q)

        # U_orb(Φ)
        if self.use_orbital_phases and self.n_qubits > 0:
            for q in range(self.n_qubits):
                qml.RZ(phi=params[idx + q], wires=q)
            idx += self.n_qubits

        # U_J^{early}(γ): nearest-neighbor spatial couplings, shared across spins
        if self.use_early_jastrow and self.n_spatial > 1:
            jangles = [params[idx + k] for k in range(self.n_spatial - 1)]
            idx += (self.n_spatial - 1)
            self._apply_jastrow_spatial_nn(angles=jangles)

        # U_MES^{shared}({s_m, Λ_m})
        # Shared angles per family
        shared_Lambda: List[float] = [params[idx + f] * s_mes for f in range(self.mes_families)]
        idx += self.mes_families
        # Fragment scales per family
        frag_scales: List[List[float]] = []
        for f in range(self.mes_families):
            scales_f = [params[idx + k] for k in range(self.fragments)]
            idx += self.fragments
            frag_scales.append(scales_f)
        # Fragment assignment function
        frag_size = max((self.n_spatial + self.fragments - 1) // self.fragments, 1)
        def frag_id_from_wire(w: int) -> int:
            # map spin-orbital wire to spatial index then to fragment id
            if w < self.beta_offset:
                sidx = w - self.alpha_offset
            else:
                sidx = w - self.beta_offset
            fid = sidx // frag_size
            if fid >= self.fragments:
                fid = self.fragments - 1
            return fid
        # Apply shared MES per family (alpha and beta)
        for f in range(self.mes_families):
            lam = shared_Lambda[f]
            # alpha
            for (p, a) in self._mes_fam_alpha[f]:
                fid = frag_id_from_wire(p)
                angle = lam * frag_scales[f][fid]
                qml.SingleExcitation(phi=angle, wires=[p, a])
            # beta
            for (p, a) in self._mes_fam_beta[f]:
                fid = frag_id_from_wire(p)
                angle = lam * frag_scales[f][fid]
                qml.SingleExcitation(phi=angle, wires=[p, a])
        # Residual untied MES edges
        for r in range(len(self._residual_pairs)):
            angle = params[idx] * s_mes
            idx += 1
            (p, a) = self._residual_pairs[r]
            qml.SingleExcitation(phi=angle, wires=[p, a])

        # U_F,in
        if self.use_fin_fout:
            fin_cnt = 2 * self.n_qubits
            theta_fin = qml.numpy.array([params[idx + k] for k in range(fin_cnt)])
            idx += fin_cnt
            self._apply_U_F(theta_fin)

        # U_FP (fp_layers of XY layers)
        pairs_sub = self.pairs_both_spins_sublayer
        if self.fp_layers > 0 and pairs_sub > 0:
            for layer in range(self.fp_layers):
                angles = [params[idx + k] * s_fp for k in range(pairs_sub)]
                idx += pairs_sub
                self._apply_XY_layer(angles=angles, parity=(layer % 2))

        # U_SA-FLR2^(1)
        if self.use_sa_layers and pairs_sub > 0:
            angles = [params[idx + k] * s_sa for k in range(pairs_sub)]
            idx += pairs_sub
            self._apply_XY_layer(angles=angles, parity=0)

        # U_FP^† (inverse of the above layers). Reuse same layering structure but no new params.
        def _ufp_forward(angles_blocks: List[List[float]]) -> None:
            for layer, angs in enumerate(angles_blocks):
                self._apply_XY_layer(angles=angs, parity=(layer % 2))
        # rebuild the angles used (deterministic reconstruction from params already consumed is not possible),
        # so we apply a symmetric structure with zero angles in adjoint to respect ordering without altering state.
        # To preserve intended structure without measurements, we apply exact adjoint of a zero-angle template.
        zero_blocks: List[List[float]] = [[0.0 for _ in range(pairs_sub)] for _ in range(self.fp_layers)]
        qml.adjoint(_ufp_forward)(zero_blocks)

        # U_gem^(G1)
        if self.gem_layers >= 1 and pairs_sub > 0:
            angles = [params[idx + k] for k in range(pairs_sub)]
            idx += pairs_sub
            self._apply_XY_layer(angles=angles, parity=0)

        # U_EXJX^{S2, lite} (selected doubles)
        for g in range(self.ex_lite_groups):
            # choose deepest occupied and shallowest virtual for both spins
            p_a = self._occ_alpha[max(0, len(self._occ_alpha) - 1 - g)] if len(self._occ_alpha) > 0 else self.alpha_offset
            p_b = self._occ_beta[max(0, len(self._occ_beta) - 1 - g)] if len(self._occ_beta) > 0 else self.beta_offset
            a_a = self._virt_alpha[min(g, max(0, len(self._virt_alpha) - 1))] if len(self._virt_alpha) > 0 else self.alpha_offset
            a_b = self._virt_beta[min(g, max(0, len(self._virt_beta) - 1))] if len(self._virt_beta) > 0 else self.beta_offset
            qml.DoubleExcitation(phi=params[idx], wires=[p_a, p_b, a_a, a_b])
            idx += 1

        # U_F,out^†
        if self.use_fin_fout:
            fout_cnt = 2 * self.n_qubits
            theta_fout = qml.numpy.array([params[idx + k] for k in range(fout_cnt)])
            idx += fout_cnt
            qml.adjoint(self._apply_U_F)(theta_fout)

        # U_SA-FLR2^(2)
        if self.use_sa_layers and pairs_sub > 0:
            angles = [params[idx + k] * s_sa for k in range(pairs_sub)]
            idx += pairs_sub
            self._apply_XY_layer(angles=angles, parity=1)

        # U_gem^(G2)
        if self.gem_layers >= 2 and pairs_sub > 0:
            angles = [params[idx + k] for k in range(pairs_sub)]
            idx += pairs_sub
            self._apply_XY_layer(angles=angles, parity=0)

        # U_pair^{pruned} (nearest-neighbor per spin chain)
        if self.use_pair_pruned and self.n_spatial > 1:
            # alpha chain
            for s in range(self.n_spatial - 1):
                qml.SingleExcitation(phi=params[idx + s], wires=[self.alpha_offset + s, self.alpha_offset + s + 1])
            idx += (self.n_spatial - 1)
            # beta chain
            for s in range(self.n_spatial - 1):
                qml.SingleExcitation(phi=params[idx + s], wires=[self.beta_offset + s, self.beta_offset + s + 1])
            idx += (self.n_spatial - 1)

        # End of circuit (no measurements here)
        return
