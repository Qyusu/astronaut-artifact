from typing import cast, List, Tuple, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGA_PB_2M_Hybrid_Guarded(BaseVQEAnsatz):
    """SAGA-PB-2M-Hybrid-Guarded: Dual-backbone spin-adapted Givens with
    complementarity, conditioning map, and scan-stable selection.

    Design features (qubit-count independent parameterization):
    - Dual backbone: for each occupied spatial orbital p, preselect two virtual partners
      q1*(p) and q2*(p). Odd layers apply q1*, even layers q2*. Optional convex mixture.
    - Intra-space relaxation rings (occ-occ and vir-vir) with shared angles per layer.
    - Sparse occ→vir mixer E with MP2-like heuristic weights and complementarity to backbone.
    - Seniority-zero pair-hopping G (sparse, diagonal pairs by default).
    - Angle-scale conditioning map: theta_scale = theta_max * tanh(alpha_map * w_norm_{pq}).

    Parameters per layer (shared; independent of number of qubits):
        [phi_occ, phi_vir, gamma_occ, gamma_vir, gamma_mix, theta_back, gamma_pair]
    Hence n_params = 7 * L.

    Notes:
    - Interleaved JW ordering is assumed: wires = [0:1α, 1:1β, 2:2α, 3:2β, ...].
    - HF reference (closed shell) prepared from active electrons if available.
    - Complementarity modes: 'exclusion' (default), 'demotion', 'greedy_cover'.
    - Conditioning defaults chosen from the idea: theta_max=0.5, alpha_map=1.8.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        s: int = 3,
        s_pair: int = 2,
        complementarity_mode: str = "exclusion",  # {'exclusion', 'demotion', 'greedy_cover'}
        demotion_factor: float = 0.2,  # δ_demote for 'demotion' mode
        theta_max: float = 0.5,
        alpha_map: float = 1.8,
        use_soft_selection: bool = True,
        temperature_scale: float = 0.05,  # T = temperature_scale * (r_max - r_min)
        hysteresis_delta_scale: float = 0.05,  # Δ_threshold = hysteresis_delta_scale * (r_range)
        use_convex_mixture: bool = False,
        include_backbone: bool = True,
        include_mixer: bool = True,
        include_backbone_rings: bool = True,
        include_pair: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (allowed API only)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_so_active = self.hamiltonian.get_active_spin_orbitals()
        if isinstance(n_so_active, int) and n_so_active > 0:
            self.n_qubits = min(self.n_qubits, n_so_active)
        self.n_spatial = self.n_qubits // 2

        n_e_active = self.hamiltonian.get_active_electrons()
        if not isinstance(n_e_active, int) or n_e_active <= 0:
            n_e_active = self.hamiltonian.get_electrons()
        self.n_electrons = int(n_e_active)

        # Closed-shell HF occupations
        self.n_occ_spatial = max(0, min(self.n_spatial, self.n_electrons // 2))
        self.n_vir_spatial = max(0, self.n_spatial - self.n_occ_spatial)

        # Hyperparameters
        self.L = max(1, int(L))
        self.s = max(0, int(s))
        self.s_pair = max(0, int(s_pair))
        self.complementarity_mode = complementarity_mode if complementarity_mode in {
            "exclusion",
            "demotion",
            "greedy_cover",
        } else "exclusion"
        self.demotion_factor = float(demotion_factor)
        self.theta_max = float(theta_max)
        self.alpha_map = float(alpha_map)
        self.use_soft_selection = bool(use_soft_selection)
        self.temperature_scale = float(temperature_scale)
        self.hysteresis_delta_scale = float(hysteresis_delta_scale)
        self.use_convex_mixture = bool(use_convex_mixture)
        self.include_backbone = bool(include_backbone)
        self.include_mixer = bool(include_mixer)
        self.include_backbone_rings = bool(include_backbone_rings)
        self.include_pair = bool(include_pair)

        # Parameter count (qubit-count independent)
        self.n_params = 7 * self.L

        # Persistent selections for scan-stability (initialized lazily)
        self._prev_backbone_q1: Dict[int, int] = {}
        self._prev_backbone_q2: Dict[int, int] = {}

    # -------------------- wire helpers --------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    # -------------------- physics blocks --------------------
    def _spin_adapted_excitation(self, p: int, q: int, angle: float) -> None:
        """Apply spin-adapted single-excitation exp[-i angle/2 (XX+YY)] on both spins."""
        qml.SingleExcitation(phi=angle, wires=[self._alpha(p), self._alpha(q)])
        qml.SingleExcitation(phi=angle, wires=[self._beta(p), self._beta(q)])

    def _prepare_hf(self) -> None:
        """Prepare closed-shell HF reference state under interleaved JW."""
        bits = [0] * self.n_qubits
        for p in range(self.n_occ_spatial):
            a = self._alpha(p)
            b = self._beta(p)
            if a < self.n_qubits:
                bits[a] = 1
            if b < self.n_qubits:
                bits[b] = 1
        qml.BasisState(state=qml.numpy.array(bits, dtype=int), wires=list(range(self.n_qubits)))

    def _ring_edges(self, start: int, count: int) -> List[Tuple[int, int]]:
        if count <= 1:
            return []
        idxs = list(range(start, start + count))
        return [(idxs[i], idxs[(i + 1) % count]) for i in range(count)]

    # -------------------- weight heuristics & selections --------------------
    def _raw_score(self, p: int, q: int) -> float:
        """Heuristic chemistry-inspired score r_{pq}: closer (by index) and diagonal preference.
        q is absolute spatial index (includes virtual offset)."""
        # Map q to virtual index
        v = q - self.n_occ_spatial
        # distance-based preference; +epsilon to avoid div by zero
        dist = abs(v - p)
        base = 1.0 / (1.0 + dist)
        # diagonal boost for pair-like channels (p ↔ occ+p)
        if self.n_vir_spatial > 0 and v == p:
            base *= 1.5
        return base

    def _norm_weights(self, scores: List[float]) -> List[float]:
        if not scores:
            return []
        m = max(scores)
        if m <= 0.0:
            return [0.0 for _ in scores]
        return [s / m for s in scores]

    def _theta_scale(self, w_norm: float) -> float:
        # Conditioning map: theta_max * tanh(alpha_map * w_norm)
        return self.theta_max * qml.numpy.tanh(self.alpha_map * w_norm)

    def _rank_virtuals_for_p(self, p: int) -> Tuple[List[int], List[float]]:
        """Return ranked virtual spatial indices q for occupied p, with scores and normalized weights."""
        if self.n_vir_spatial <= 0:
            return [], []
        q_candidates = [self.n_occ_spatial + j for j in range(self.n_vir_spatial)]
        scores = [self._raw_score(p, q) for q in q_candidates]
        # sort by score desc, then by smaller distance
        ranked = sorted(
            list(zip(q_candidates, scores)),
            key=lambda t: (-t[1], abs((t[0] - self.n_occ_spatial) - p)),
        )
        qs = [q for (q, _) in ranked]
        ns = self._norm_weights([s for (_, s) in ranked])
        return qs, ns

    def _select_backbone_partners(self) -> Tuple[Dict[int, int], Dict[int, int], float, float]:
        """Compute q1*(p), q2*(p) and return with score range (min,max) to set temperature.
        Applies soft-selection inertia if enabled and previous selections exist."""
        q1_map: Dict[int, int] = {}
        q2_map: Dict[int, int] = {}
        r_min = 1e9
        r_max = -1e9
        for p in range(self.n_occ_spatial):
            qs, ns = self._rank_virtuals_for_p(p)
            if not qs:
                continue
            # raw scores reconstructed from normalized (monotone with ns). Use ns as proxy for r.
            # Determine inertia if enabled
            q1 = qs[0]
            q2 = qs[1] if len(qs) > 1 else qs[0]
            r_list = ns
            r_min = min(r_min, min(r_list) if r_list else r_min)
            r_max = max(r_max, max(r_list) if r_list else r_max)
            if self.use_soft_selection and (p in self._prev_backbone_q1 or p in self._prev_backbone_q2):
                # inertia threshold
                r_range = max(1e-9, r_max - r_min)
                delta = self.hysteresis_delta_scale * r_range
                prev1 = self._prev_backbone_q1.get(p, q1)
                prev2 = self._prev_backbone_q2.get(p, q2)
                # prefer previous if new lead not sufficiently better
                # get indices for prev in current list
                try:
                    i_prev1 = qs.index(prev1)
                except ValueError:
                    i_prev1 = 0
                try:
                    i_prev2 = qs.index(prev2)
                except ValueError:
                    i_prev2 = 1 if len(qs) > 1 else 0
                # compare top candidate vs previous
                if len(ns) > 0 and i_prev1 < len(ns) and ns[0] - ns[i_prev1] <= delta:
                    q1 = prev1
                if len(ns) > 1 and i_prev2 < len(ns) and ns[1] - ns[i_prev2] <= delta:
                    q2 = prev2
            q1_map[p] = q1
            q2_map[p] = q2
        # store for next time
        self._prev_backbone_q1 = q1_map.copy()
        self._prev_backbone_q2 = q2_map.copy()
        if r_min == 1e9:
            r_min = 0.0
        if r_max == -1e9:
            r_max = 1.0
        return q1_map, q2_map, r_min, r_max

    def _mixer_edges_for_layer(self, m: int, q1_map: Dict[int, int], q2_map: Dict[int, int]) -> List[Tuple[int, int, float]]:
        """Return list of (p,q,w_norm) mixer edges for this layer with complementarity policy applied."""
        edges: List[Tuple[int, int, float]] = []
        if self.n_occ_spatial <= 0 or self.n_vir_spatial <= 0 or self.s <= 0 or not self.include_mixer:
            return edges
        used_q_global: set = set()  # for greedy cover
        for p in range(self.n_occ_spatial):
            qs, ns = self._rank_virtuals_for_p(p)
            if not qs:
                continue
            # Apply complementarity against the current layer's backbone partner
            q_back = q1_map.get(p) if m == 1 else q2_map.get(p)
            cand: List[Tuple[int, float]] = list(zip(qs, ns))
            if self.complementarity_mode == "exclusion":
                cand = [(q, w) for (q, w) in cand if q != q_back]
            elif self.complementarity_mode == "demotion":
                cand = [(q, (w * self.demotion_factor) if q == q_back else w) for (q, w) in cand]
            else:  # greedy_cover
                # exclude if already used heavily; prefer unique coverage
                tmp: List[Tuple[int, float]] = []
                for (q, w) in cand:
                    if q == q_back:
                        continue
                    if q not in used_q_global:
                        tmp.append((q, w + 0.05))  # small incentive for uniqueness
                    else:
                        tmp.append((q, w))
                cand = tmp
            # Select up to s entries for p
            cand_sorted = sorted(cand, key=lambda t: -t[1])
            take = min(self.s, len(cand_sorted))
            chosen = cand_sorted[:take]
            for (q, w) in chosen:
                edges.append((p, q, w))
                used_q_global.add(q)
        return edges

    def _pair_edges(self) -> List[Tuple[int, int, float]]:
        """Seniority-zero diagonal pair edges with weights (normalized)."""
        edges: List[Tuple[int, int, float]] = []
        if self.n_occ_spatial <= 0 or self.n_vir_spatial <= 0 or self.s_pair <= 0 or not self.include_pair:
            return edges
        m = min(self.s_pair, self.n_occ_spatial, self.n_vir_spatial)
        for k in range(m):
            p = k
            q = self.n_occ_spatial + k
            w = self._raw_score(p, q)
            edges.append((p, q, 1.0))  # normalize pairs to strongest scale
        return edges

    # -------------------- circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-PB-2M-Hybrid-Guarded ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,).
                Per layer: [phi_occ, phi_vir, gamma_occ, gamma_vir, gamma_mix, theta_back, gamma_pair]
        """
        # 1) Reference state
        self._prepare_hf()

        # 2) Precompute deterministic structures
        occ_ring = self._ring_edges(0, self.n_occ_spatial) if self.include_backbone_rings else []
        vir_ring = (
            self._ring_edges(self.n_occ_spatial, self.n_vir_spatial) if self.include_backbone_rings else []
        )
        q1_map, q2_map, r_min, r_max = self._select_backbone_partners()
        r_range = max(1e-9, r_max - r_min)
        T = self.temperature_scale * r_range

        # 3) Layers
        for ell in range(self.L):
            base = 7 * ell
            phi_occ = params[base + 0]
            phi_vir = params[base + 1]
            gamma_occ = params[base + 2]
            gamma_vir = params[base + 3]
            gamma_mix = params[base + 4]
            theta_back = params[base + 5]
            gamma_pair = params[base + 6]

            # on-site phases (shared per region)
            for p in range(self.n_occ_spatial):
                qml.RZ(phi=phi_occ, wires=self._alpha(p))
                qml.RZ(phi=phi_occ, wires=self._beta(p))
            for p in range(self.n_occ_spatial, self.n_spatial):
                qml.RZ(phi=phi_vir, wires=self._alpha(p))
                qml.RZ(phi=phi_vir, wires=self._beta(p))

            # backbone rings
            for (p, q) in occ_ring:
                self._spin_adapted_excitation(p=p, q=q, angle=gamma_occ)
            for (p, q) in vir_ring:
                self._spin_adapted_excitation(p=p, q=q, angle=gamma_vir)

            # pick backbone selector m
            m_sel = 1 if (ell % 2 == 0) else 2

            # dual-backbone block (with optional convex mixture)
            if self.include_backbone and self.n_vir_spatial > 0:
                for p in range(self.n_occ_spatial):
                    q1 = q1_map.get(p, self.n_occ_spatial + (p % max(1, self.n_vir_spatial)))
                    q2 = q2_map.get(p, q1)
                    if self.use_convex_mixture and self.use_soft_selection and T > 0.0:
                        # soft weights from heuristic scores
                        qs, ns = self._rank_virtuals_for_p(p)
                        # approximate scores for q1,q2
                        def get_norm(q: int) -> float:
                            try:
                                idx = qs.index(q)
                                return ns[idx]
                            except ValueError:
                                return 0.0
                        r1 = get_norm(q1)
                        r2 = get_norm(q2)
                        e1 = qml.numpy.exp(r1 / T) if T > 0.0 else 1.0
                        e2 = qml.numpy.exp(r2 / T) if T > 0.0 else 1.0
                        Z = max(1e-9, e1 + e2)
                        a1 = float(e1 / Z)
                        a2 = float(e2 / Z)
                        if a1 > 0.0:
                            self._spin_adapted_excitation(p=p, q=q1, angle=a1 * theta_back)
                        if a2 > 0.0:
                            self._spin_adapted_excitation(p=p, q=q2, angle=a2 * theta_back)
                    else:
                        q_use = q1 if m_sel == 1 else q2
                        self._spin_adapted_excitation(p=p, q=q_use, angle=theta_back)

            # mixer with conditioning map and complementarity
            mixer_edges = self._mixer_edges_for_layer(m=m_sel, q1_map=q1_map, q2_map=q2_map)
            for (p, q, w_norm) in mixer_edges:
                angle = gamma_mix * self._theta_scale(w_norm)
                if angle != 0.0:
                    self._spin_adapted_excitation(p=p, q=q, angle=angle)

            # pair-hopping (scaled)
            pair_edges = self._pair_edges()
            for (p, q, w_norm) in pair_edges:
                angle = gamma_pair * self._theta_scale(w_norm)
                if angle != 0.0:
                    self._spin_adapted_excitation(p=p, q=q, angle=angle)
