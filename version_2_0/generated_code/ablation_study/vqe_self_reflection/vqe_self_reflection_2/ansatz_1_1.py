from typing import cast, Optional, Dict, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math
import numpy as np


class SABREX(BaseVQEAnsatz):
    """SABRE-X: Spin-Adapted Backbone with Relaxation and Energy-weighted Mixer.

    A deterministic, single-pass, spin-adapted ansatz with:
      - Per-layer phase shifts on spin orbitals
      - Intra-space (occ/vir) spin-singlet Givens blocks (shared-angle)
      - Backbone occ->vir spin-singlet Givens (per-occ angle)
      - Sparse energy-weighted mixer (shared angle with normalized weights)
      - Optional density-density (Jastrow-like) ZZ mixer (shared angle)

    The ansatz supports arbitrary numbers of qubits (spin orbitals) and prepares
    a closed-shell Hartree-Fock reference by default using interleaved ordering (alpha,beta,...).

    Hyperparameters are set to robust defaults and all selections are constructed in __init__.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (active-space compatible)
        L (int, optional): number of layers. Default 3
        eta_cum (float, optional): cumulative score threshold for mixer sparsity (per-occupied). Default 0.90
        s_cap (int, optional): cap on mixer degree per occupied spatial orbital. Default 3
        alpha_blend (float, optional): blend for hybrid score (only a heuristic fallback here). Default 0.5
        epsilon_cut (float, optional): small cutoff constant to stabilize scores. Default 0.05
        use_unique_backbone (bool, optional): diversify backbone with unique virtual assignment. Default False
        enable_jastrow (Optional[bool], optional): enable ZZ mixer. If None, auto based on score contrast. Default None
        theta_cum (float, optional): cumulative cutoff for selecting ZZ pairs if enabled. Default 0.80
        jastrow_ratio_threshold (float, optional): auto-enable if max/mean score exceeds this. Default 2.0
        L_max (int, optional): upper bound for any automatic layer-growth heuristic (not used here). Default 5
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        eta_cum: float = 0.90,
        s_cap: int = 3,
        alpha_blend: float = 0.5,
        epsilon_cut: float = 0.05,
        use_unique_backbone: bool = False,
        enable_jastrow: Optional[bool] = None,
        theta_cum: float = 0.80,
        jastrow_ratio_threshold: float = 2.0,
        L_max: int = 5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Prefer active spin orbitals if available; fall back as needed
        try:
            n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
        except Exception:
            try:
                n_spin_orb = self.hamiltonian.get_spin_orbitals()
            except Exception:
                n_spin_orb = self.n_qubits
        self.n_spin_orb: int = int(n_spin_orb)
        self.n_spatial: int = self.n_spin_orb // 2

        try:
            nelec = self.hamiltonian.get_active_electrons()
        except Exception:
            nelec = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(nelec)

        # Closed-shell assumption for HF reference in active space
        self.n_alpha: int = self.n_electrons // 2
        self.n_beta: int = self.n_electrons // 2
        self.n_occ_spatial: int = min(self.n_spatial, self.n_alpha)  # occupied spatial orbitals
        self.n_vir_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.eta_cum: float = float(eta_cum)
        self.s_cap: int = max(1, int(s_cap))
        self.alpha_blend: float = float(alpha_blend)
        self.epsilon_cut: float = float(epsilon_cut)
        self.use_unique_backbone: bool = bool(use_unique_backbone)
        self.theta_cum: float = float(theta_cum)
        self.jastrow_ratio_threshold: float = float(jastrow_ratio_threshold)
        self.L_max: int = int(L_max)

        # Derived index sets
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.vir_spatial: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # Heuristic scores s_{pq} for occ->vir pairs (fallback without integrals)
        self._scores: Dict[Tuple[int, int], float] = self._build_pair_scores()

        # Backbone mapping q*(p)
        self.backbone_map: Dict[int, int] = self._build_backbone()

        # Mixer edges E(p) and normalized weights \hat{w}_{pq}
        self.mixer_edges: Dict[int, List[int]]
        self.mixer_weights: Dict[Tuple[int, int], float]
        self.mixer_edges, self.mixer_weights = self._build_mixer()

        # Intra-space matchings for occ and vir blocks (two disjoint matchings each for depth-2 scheduling)
        self.occ_matchings: List[List[Tuple[int, int]]] = self._matchings_intraspace(self.occ_spatial)
        self.vir_matchings: List[List[Tuple[int, int]]] = self._matchings_intraspace(self.vir_spatial)

        # Jastrow selection T and normalized weights \hat{c}_{pq}
        self.jastrow_enabled: bool
        self.jastrow_pairs: List[Tuple[int, int]]
        self.jastrow_weights: Dict[Tuple[int, int], float]
        self.jastrow_enabled, self.jastrow_pairs, self.jastrow_weights = self._build_jastrow(enable_jastrow)

        # Parameter counting per layer
        per_layer = 0
        # Phase shifts on each spin orbital
        per_layer += self.n_spin_orb
        # Shared angles: gamma_occ, gamma_mix, gamma_vir
        per_layer += 3
        # Backbone: one angle per occupied spatial orbital
        per_layer += self.n_occ_spatial
        # Optional Jastrow shared angle zeta
        if self.jastrow_enabled and len(self.jastrow_pairs) > 0:
            per_layer += 1
            self._has_zeta: bool = True
        else:
            self._has_zeta: bool = False

        self.n_params: int = max(1, self.L * per_layer)

        # Recommended initialization bounds (not used to set params directly)
        # Gap-unaware fallback: keep small to control initial energy variance
        self.theta_min: float = 0.005
        self.theta_max: float = min(0.08, 0.12 / math.sqrt(self.L))

    def _alpha_wire(self, s: int) -> int:
        return 2 * s

    def _beta_wire(self, s: int) -> int:
        return 2 * s + 1

    def _interval(self, a: int, b: int) -> List[int]:
        if a <= b:
            return list(range(a, b + 1))
        else:
            return list(range(b, a + 1))

    def _spin_singlet_xy(self, p: int, q: int, angle: float) -> None:
        """Apply a spin-adapted XY/Givens-like entangler using fermionic single excitations
        for both spins with the same angle.
        """
        if p == q:
            return
        # alpha channel
        pa = self._alpha_wire(p)
        qa = self._alpha_wire(q)
        wires_a = self._interval(pa, qa)
        qml.FermionicSingleExcitation(weight=angle, wires=wires_a)
        # beta channel
        pb = self._beta_wire(p)
        qb = self._beta_wire(q)
        wires_b = self._interval(pb, qb)
        qml.FermionicSingleExcitation(weight=angle, wires=wires_b)

    def _build_pair_scores(self) -> Dict[Tuple[int, int], float]:
        scores: Dict[Tuple[int, int], float] = {}
        if self.n_vir_spatial <= 0 or self.n_occ_spatial <= 0:
            return scores
        # Heuristic surrogate for s_{pq} in absence of integrals/energies
        # Favor low virtual index (MP2-like denominator) and modest |q-p| (commutator-like locality)
        for p in self.occ_spatial:
            for q in self.vir_spatial:
                q_rank = q - self.n_occ_spatial + 1  # 1-based within virtuals
                s_mp2 = 1.0 / (abs(q_rank) + self.epsilon_cut)
                s_comm = 1.0 / (1.0 + abs(q - p))
                s_hybrid = self.alpha_blend * s_mp2 + (1.0 - self.alpha_blend) * s_comm
                scores[(p, q)] = float(s_hybrid)
        return scores

    def _build_backbone(self) -> Dict[int, int]:
        backbone: Dict[int, int] = {}
        if self.n_vir_spatial <= 0:
            return backbone
        if not self.use_unique_backbone:
            for p in self.occ_spatial:
                # best q by score
                qs = [q for q in self.vir_spatial]
                if len(qs) == 0:
                    continue
                q_best = max(qs, key=lambda q: self._scores.get((p, q), 0.0))
                backbone[p] = q_best
            return backbone
        # Greedy uniqueness: assign each p to a distinct q maximizing the total score
        available = set(self.vir_spatial)
        # sort occupied by their best achievable score (descending)
        order = sorted(self.occ_spatial, key=lambda p: max([self._scores.get((p, q), 0.0) for q in self.vir_spatial]) if self.vir_spatial else 0.0, reverse=True)
        for p in order:
            best_q = None
            best_s = -1.0
            for q in available:
                s = self._scores.get((p, q), 0.0)
                if s > best_s:
                    best_s = s
                    best_q = q
            if best_q is not None:
                backbone[p] = int(best_q)
                available.discard(best_q)
        # If some p's remain without assignment (more occ than vir), fall back to best q (with reuse)
        for p in self.occ_spatial:
            if p not in backbone and len(self.vir_spatial) > 0:
                q_best = max(self.vir_spatial, key=lambda q: self._scores.get((p, q), 0.0))
                backbone[p] = q_best
        return backbone

    def _build_mixer(self) -> Tuple[Dict[int, List[int]], Dict[Tuple[int, int], float]]:
        edges: Dict[int, List[int]] = {p: [] for p in self.occ_spatial}
        weights: Dict[Tuple[int, int], float] = {}
        if self.n_vir_spatial <= 0:
            return edges, weights
        for p in self.occ_spatial:
            # Sort virtuals by score
            ranked = sorted(self.vir_spatial, key=lambda q: self._scores.get((p, q), 0.0), reverse=True)
            total = 0.0
            chosen: List[int] = []
            for q in ranked:
                if len(chosen) >= self.s_cap:
                    break
                s = max(0.0, self._scores.get((p, q), 0.0))
                if s <= 0.0:
                    continue
                chosen.append(q)
                total += s
                if total >= self.eta_cum:
                    break
            if len(chosen) == 0 and len(ranked) > 0:
                chosen = [ranked[0]]
                total = max(self._scores.get((p, ranked[0]), 1.0), 1.0)
            edges[p] = chosen
            denom = sum(max(0.0, self._scores.get((p, q), 0.0)) for q in chosen)
            denom = denom if denom > 0 else 1.0
            for q in chosen:
                s = max(0.0, self._scores.get((p, q), 0.0))
                weights[(p, q)] = s / denom
        return edges, weights

    def _matchings_intraspace(self, spatial_indices: List[int]) -> List[List[Tuple[int, int]]]:
        pairs_even: List[Tuple[int, int]] = []
        pairs_odd: List[Tuple[int, int]] = []
        if len(spatial_indices) <= 1:
            return [pairs_even, pairs_odd]
        # spatial indices assumed contiguous ranges, but handle generically
        ordered = list(spatial_indices)
        for i in range(0, len(ordered) - 1, 2):
            pairs_even.append((ordered[i], ordered[i + 1]))
        for i in range(1, len(ordered) - 1, 2):
            pairs_odd.append((ordered[i], ordered[i + 1]))
        return [pairs_even, pairs_odd]

    def _build_jastrow(
        self, enable_jastrow: Optional[bool]
    ) -> Tuple[bool, List[Tuple[int, int]], Dict[Tuple[int, int], float]]:
        pairs: List[Tuple[int, int]] = []
        weights: Dict[Tuple[int, int], float] = {}
        if self.n_vir_spatial <= 0 or self.n_occ_spatial <= 0:
            return False, pairs, weights
        # Candidate list with surrogate magnitudes from scores
        all_pairs: List[Tuple[int, int]] = []
        mags: List[float] = []
        for p in self.occ_spatial:
            for q in self.vir_spatial:
                all_pairs.append((p, q))
                mags.append(abs(self._scores.get((p, q), 0.0)))
        if len(all_pairs) == 0:
            return False, pairs, weights
        mags_arr = np.array(mags)
        # Auto rule based on contrast; geometry unavailable -> conservative
        auto_enable = float(mags_arr.max()) / float(mags_arr.mean() + 1e-12) > self.jastrow_ratio_threshold
        if enable_jastrow is None:
            enabled = bool(auto_enable)
        else:
            enabled = bool(enable_jastrow)
        if not enabled:
            return False, pairs, weights
        # Select top pairs until cumulative mass exceeds theta_cum
        idx_sorted = np.argsort(-mags_arr)
        cum = 0.0
        sel_idx: List[int] = []
        total = float(mags_arr.sum())
        total = total if total > 0 else 1.0
        for idx in idx_sorted:
            sel_idx.append(int(idx))
            cum += float(mags_arr[idx])
            if cum / total >= self.theta_cum:
                break
        pairs = [all_pairs[i] for i in sel_idx]
        denom = sum(float(mags_arr[i]) for i in sel_idx)
        denom = denom if denom > 0 else 1.0
        for i in sel_idx:
            weights[all_pairs[i]] = float(mags_arr[i]) / denom
        return True, pairs, weights

    def _prepare_hf(self) -> None:
        """Prepare closed-shell HF reference in interleaved spin ordering."""
        occ = [0] * self.n_qubits
        # Fill first n_occ_spatial spatial orbitals with alpha and beta electrons
        for s in range(self.n_occ_spatial):
            a = self._alpha_wire(s)
            b = self._beta_wire(s)
            if a < self.n_qubits:
                occ[a] = 1
            if b < self.n_qubits:
                occ[b] = 1
        state = qml.numpy.array(occ, dtype=int)
        qml.BasisState(state=state, wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SABRE-X ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of shape (n_params,).
        """
        # 1) Prepare HF reference
        self._prepare_hf()

        # 2) Layered entangling structure
        k = 0
        for _layer in range(self.L):
            # Phase shifts per spin orbital
            for r in range(self.n_spin_orb):
                qml.RZ(phi=params[k + r], wires=r)
            k += self.n_spin_orb

            # Intra-occ block with shared angle
            gamma_occ = params[k]
            k += 1
            for matching in self.occ_matchings:
                for (p, q) in matching:
                    self._spin_singlet_xy(p=p, q=q, angle=gamma_occ)

            # Backbone with per-occupied angles
            for p in self.occ_spatial:
                if p not in self.backbone_map:
                    continue
                q = self.backbone_map[p]
                theta_p = params[k]
                k += 1
                self._spin_singlet_xy(p=p, q=q, angle=theta_p)

            # Sparse mixer with normalized weights and shared angle
            gamma_mix = params[k]
            k += 1
            for p in self.occ_spatial:
                for q in self.mixer_edges.get(p, []):
                    w = self.mixer_weights.get((p, q), 0.0)
                    if w <= 0.0:
                        continue
                    self._spin_singlet_xy(p=p, q=q, angle=gamma_mix * w)

            # Intra-vir block with shared angle
            gamma_vir = params[k]
            k += 1
            for matching in self.vir_matchings:
                for (p, q) in matching:
                    self._spin_singlet_xy(p=p, q=q, angle=gamma_vir)

            # Optional ZZ Jastrow-like mixer with shared angle
            if self._has_zeta and self.jastrow_enabled and len(self.jastrow_pairs) > 0:
                zeta = params[k]
                k += 1
                for (p, q) in self.jastrow_pairs:
                    c_hat = self.jastrow_weights.get((p, q), 0.0)
                    if c_hat <= 0.0:
                        continue
                    # (Z_pa + Z_pb)(Z_qa + Z_qb)/4 = sum_{spin,spin'} ZZ / 4
                    # IsingZZ implements exp(-i theta/2 Z_i Z_j); to realize exp(-i lam Z_i Z_j), use theta=2*lam
                    theta_pair = zeta * c_hat / 2.0  # = 2 * (zeta*c_hat/4)
                    pa, pb = self._alpha_wire(p), self._beta_wire(p)
                    qa, qb = self._alpha_wire(q), self._beta_wire(q)
                    qml.IsingZZ(phi=theta_pair, wires=[pa, qa])
                    qml.IsingZZ(phi=theta_pair, wires=[pa, qb])
                    qml.IsingZZ(phi=theta_pair, wires=[pb, qa])
                    qml.IsingZZ(phi=theta_pair, wires=[pb, qb])

        # Safety: ensure full consumption of params (no measurement ops here)
        # (By design, k == self.n_params)
        return
