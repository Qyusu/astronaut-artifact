from typing import cast, Optional, Dict, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math
import numpy as np


class SAGE2Mpp(BaseVQEAnsatz):
    """SAGE-2M++: Spin-Adapted Givens with Irrep-Restricted Dual Matchings,
    MP2-Proxy Mixer, and BCH-Calibrated Echoed Micro-Jastrow.

    Deterministic, single-pass, symmetry-aware ansatz with:
      - Spin-tied phase shifts per spatial orbital (plus small parameter-free content phase)
      - Irrep-restricted intra-space relaxations (occ-occ and vir-vir) via dual matchings
      - Dual backbone matchings (alternating per layer) with per-occupied angles
      - Sparse MP2-proxy-weighted occ-vir mixer with normalized edge weights and shared angle
      - Echoed micro-Jastrow ZZ block (before/after mixer) with a shared scalar

    Notes:
      - This implementation remains independent of the number of qubits and relies only on
        MolecularHamiltonian's allowed getters. When detailed orbital data (energies, irreps,
        integrals) are unavailable, robust heuristics are used (index-based surrogates).
      - Parameter vector layout per layer ℓ:
          [ φ_0..φ_{N_sp-1},  γ_occ,  θ_p for p in occ,  γ_mix,  ζ,  γ_vir ]
        Total per layer = N_sp + N_occ_sp + 4.

    Args:
        device: quantum device
        hamiltonian: molecular Hamiltonian
        L (int): number of layers (default 3)
        s_top (int): mixer degree cap per occupied spatial orbital (default 3)
        alpha_proxy (float): MP2-proxy blend coefficient in a_{pq} (default 0.8)
        epsilon_cut (float): small gap cutoff for score denominator (default 0.05)
        w_max (float): clip for mixer edge weights before normalization (default 0.5)
        use_symmetry_irreps (bool): if True, build blocks in two pseudo-irreps (even/odd indices) (default True)
        delta_phase (float): small deterministic content-phase scale added to spin-tied phases (default 0.02)
        t_jastrow (Optional[int]): number of micro-Jastrow pairs; default min(N_sp, 2*N_occ_sp)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        s_top: int = 3,
        alpha_proxy: float = 0.8,
        epsilon_cut: float = 0.05,
        w_max: float = 0.5,
        use_symmetry_irreps: bool = True,
        delta_phase: float = 0.02,
        t_jastrow: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # Interpret qubits as active spin orbitals
        self.n_spin_orb: int = self.n_qubits
        self.n_spatial: int = self.n_spin_orb // 2

        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = nelec
        self.n_alpha: int = self.n_electrons // 2
        self.n_beta: int = self.n_electrons // 2
        self.n_occ_spatial: int = min(self.n_spatial, self.n_alpha)
        self.n_vir_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.s_top: int = max(1, int(s_top))
        self.alpha_proxy: float = float(alpha_proxy)
        self.epsilon_cut: float = float(epsilon_cut)
        self.w_max: float = float(w_max)
        self.use_symmetry_irreps: bool = bool(use_symmetry_irreps)
        self.delta_phase: float = float(delta_phase)

        # Spatial index sets
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.vir_spatial: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # Pseudo orbital energies (heuristic if unavailable): use indices
        # Shift vir block to continue ascending sequence
        self.eps_spatial: List[float] = [float(i) for i in range(self.n_spatial)]

        # Build pseudo-irreps as even/odd spatial index groups if enabled
        if self.use_symmetry_irreps:
            self.irrep_blocks: List[List[int]] = [
                [i for i in range(self.n_spatial) if i % 2 == 0],
                [i for i in range(self.n_spatial) if i % 2 == 1],
            ]
        else:
            self.irrep_blocks = [list(range(self.n_spatial))]

        # Content phases per spatial orbital (parameter-free small offsets)
        self.content_phase: List[float] = self._build_content_phase()

        # MP2-proxy-like scores and weights for mixer
        self.scores: Dict[Tuple[int, int], float] = self._build_mixer_scores()
        self.mixer_edges: Dict[int, List[int]]
        self.mixer_wnorm: Dict[Tuple[int, int], float]
        self.mixer_edges, self.mixer_wnorm = self._select_mixer_edges()

        # Irrep-restricted dual backbones (two disjoint matchings)
        self.backbone_map_1: Dict[int, int]
        self.backbone_map_2: Dict[int, int]
        self.backbone_map_1, self.backbone_map_2 = self._build_dual_backbones()

        # Intra-space relaxations (occ-occ and vir-vir) as two disjoint matchings per space
        self.occ_matchings: List[List[Tuple[int, int]]] = self._matchings_intraspace(spatial_list=self.occ_spatial)
        self.vir_matchings: List[List[Tuple[int, int]]] = self._matchings_intraspace(spatial_list=self.vir_spatial)

        # Echoed micro-Jastrow selection T and normalized couplings c_{pq} (max normalized to 1)
        self.t_jastrow: int = (
            min(self.n_spatial, 2 * self.n_occ_spatial) if t_jastrow is None else max(0, int(t_jastrow))
        )
        self.jastrow_pairs: List[Tuple[int, int]]
        self.jastrow_cnorm: Dict[Tuple[int, int], float]
        self.jastrow_pairs, self.jastrow_cnorm = self._build_micro_jastrow()

        # Parameter counting per layer
        per_layer = 0
        # Spin-tied spatial phases: N_spatial angles; applied to both spins
        per_layer += self.n_spatial
        # Shared scalars: gamma_occ, gamma_mix, zeta, gamma_vir
        per_layer += 4
        # Backbone per-occupied angle
        per_layer += self.n_occ_spatial
        self.n_params: int = max(1, self.L * per_layer)

        # Recommended small-angle initialization ranges (not applied here)
        self.init_ranges = {
            "phi_min": 0.01,
            "phi_max": 0.04,
            "gamma_min": 0.01,
            "gamma_max": 0.04,
            "theta_min": 0.02,
            "theta_max": 0.06,
            "zeta_min": 0.005,
            "zeta_max": 0.03,
        }

    # --- Wire helpers ---
    def _alpha_wire(self, s: int) -> int:
        return 2 * s

    def _beta_wire(self, s: int) -> int:
        return 2 * s + 1

    def _interval(self, a: int, b: int) -> List[int]:
        if a <= b:
            return list(range(a, b + 1))
        return list(range(b, a + 1))

    # --- Gate helpers ---
    def _spin_singlet_xy(self, p: int, q: int, angle: float) -> None:
        if p == q:
            return
        # alpha channel
        pa = self._alpha_wire(p)
        qa = self._alpha_wire(q)
        wires_a = self._interval(a=pa, b=qa)
        qml.FermionicSingleExcitation(weight=angle, wires=wires_a)
        # beta channel
        pb = self._beta_wire(p)
        qb = self._beta_wire(q)
        wires_b = self._interval(a=pb, b=qb)
        qml.FermionicSingleExcitation(weight=angle, wires=wires_b)

    # --- Content-phase (parameter-free) ---
    def _build_content_phase(self) -> List[float]:
        phases = [0.0] * self.n_spatial
        for block in self.irrep_blocks:
            if len(block) == 0:
                continue
            eps = np.array([self.eps_spatial[i] for i in block], dtype=float)
            e_min, e_max = float(eps.min()), float(eps.max())
            e_rng = max(1e-12, e_max - e_min)
            e_mean = float(eps.mean())
            for idx, s in enumerate(block):
                content = (self.eps_spatial[s] - e_mean) / e_rng
                phases[s] = self.delta_phase * float(content)
        return phases

    # --- MP2-proxy mixer scores ---
    def _build_mixer_scores(self) -> Dict[Tuple[int, int], float]:
        scores: Dict[Tuple[int, int], float] = {}
        if self.n_occ_spatial == 0 or self.n_vir_spatial == 0:
            return scores
        for p in self.occ_spatial:
            for q in self.vir_spatial:
                # Heuristic proxies when integrals/energies unavailable
                # a_{pq} ≈ |f_{pq}| + alpha * Gbar_{pq} with both surrogated by 1/(|q-p|+1)
                dist = abs(q - p) + 1.0
                a_pq = 1.0 / dist + self.alpha_proxy * (1.0 / dist)
                # Denominator surrogate |eps_q - eps_p| + epsilon_cut using index-based eps
                denom = abs(self.eps_spatial[q] - self.eps_spatial[p]) + self.epsilon_cut
                s_pq = a_pq / denom
                scores[(p, q)] = float(s_pq)
        return scores

    def _select_mixer_edges(self) -> Tuple[Dict[int, List[int]], Dict[Tuple[int, int], float]]:
        edges: Dict[int, List[int]] = {p: [] for p in self.occ_spatial}
        wnorm: Dict[Tuple[int, int], float] = {}
        if self.n_vir_spatial == 0:
            return edges, wnorm
        for p in self.occ_spatial:
            ranked_q = sorted(self.vir_spatial, key=lambda q: self.scores.get((p, q), 0.0), reverse=True)
            chosen = ranked_q[: self.s_top] if len(ranked_q) > 0 else []
            # Clip and normalize weights per occupied p
            vals = [min(self.w_max, max(0.0, self.scores.get((p, q), 0.0))) for q in chosen]
            denom = float(sum(vals)) if sum(vals) > 0 else 1.0
            for q, v in zip(chosen, vals):
                wnorm[(p, q)] = float(v / denom)
            edges[p] = chosen
        return edges, wnorm

    # --- Dual backbones ---
    def _build_dual_backbones(self) -> Tuple[Dict[int, int], Dict[int, int]]:
        m1: Dict[int, int] = {}
        m2: Dict[int, int] = {}
        if self.n_vir_spatial == 0:
            return m1, m2
        # Process per block (pseudo-irrep) then merge
        for block in self.irrep_blocks:
            O = [p for p in self.occ_spatial if p in block]
            V = [q for q in self.vir_spatial if q in block]
            if len(O) == 0 or len(V) == 0:
                continue
            # Sort by pseudo-energy (index)
            O_sorted = sorted(O, key=lambda x: self.eps_spatial[x])
            V_sorted = sorted(V, key=lambda x: self.eps_spatial[x])
            # Greedy nearest-energy pairing for M1
            used_v = set()
            for p in O_sorted:
                best_q = None
                best_cost = float("inf")
                for q in V_sorted:
                    if q in used_v:
                        continue
                    cost = abs(self.eps_spatial[q] - self.eps_spatial[p])
                    # tie-breaker by larger mixer score
                    cost -= 1e-6 * self.scores.get((p, q), 0.0)
                    if cost < best_cost:
                        best_cost = cost
                        best_q = q
                if best_q is not None:
                    m1[p] = best_q
                    used_v.add(best_q)
            # Greedy second disjoint matching for M2
            used_v2 = set(m1.values())
            for p in O_sorted:
                best_q = None
                best_cost = float("inf")
                for q in V_sorted:
                    if q in used_v2:
                        continue
                    cost = abs(self.eps_spatial[q] - self.eps_spatial[p])
                    cost -= 1e-6 * self.scores.get((p, q), 0.0)
                    if cost < best_cost:
                        best_cost = cost
                        best_q = q
                if best_q is not None:
                    m2[p] = best_q
                    used_v2.add(best_q)
            # If some p lack partners in m2, allow reuse (fallback to best by score)
            for p in O_sorted:
                if p not in m2 and len(V_sorted) > 0:
                    q_best = max(V_sorted, key=lambda q: self.scores.get((p, q), 0.0))
                    m2[p] = q_best
        # For any unassigned p in m1, fallback to best by score
        for p in self.occ_spatial:
            if p not in m1 and self.n_vir_spatial > 0:
                q_best = max(self.vir_spatial, key=lambda q: self.scores.get((p, q), 0.0))
                m1[p] = q_best
        return m1, m2

    # --- Intra-space dual matchings (two disjoint lists of pairs) ---
    def _matchings_intraspace(self, spatial_list: List[int]) -> List[List[Tuple[int, int]]]:
        matchings: List[List[Tuple[int, int]]] = [[], []]
        if len(spatial_list) <= 1:
            return matchings
        # Build per irrep block to avoid crossing blocks
        for block in self.irrep_blocks:
            S = [s for s in spatial_list if s in block]
            if len(S) <= 1:
                continue
            S_sorted = sorted(S, key=lambda x: self.eps_spatial[x])
            # First matching: consecutive pairs starting at 0
            for i in range(0, len(S_sorted) - 1, 2):
                matchings[0].append((S_sorted[i], S_sorted[i + 1]))
            # Second matching: consecutive pairs starting at 1
            for i in range(1, len(S_sorted) - 1, 2):
                matchings[1].append((S_sorted[i], S_sorted[i + 1]))
        return matchings

    # --- Echoed micro-Jastrow selection ---
    def _build_micro_jastrow(self) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], float]]:
        pairs: List[Tuple[int, int]] = []
        cnorm: Dict[Tuple[int, int], float] = {}
        if self.t_jastrow == 0 or self.n_spatial <= 1:
            return pairs, cnorm
        # Rank pairs by surrogate Gbar_{pq} ~ 1/(|q-p|+1); prefer within blocks first
        cand: List[Tuple[int, int, float]] = []
        for block in self.irrep_blocks:
            B = list(block)
            for i in range(len(B)):
                for j in range(i + 1, len(B)):
                    p, q = B[i], B[j]
                    gbar = 1.0 / (abs(q - p) + 1.0)
                    cand.append((p, q, gbar))
        # If not enough, allow cross-block pairs
        if len(cand) < self.t_jastrow:
            for p in range(self.n_spatial):
                for q in range(p + 1, self.n_spatial):
                    gbar = 1.0 / (abs(q - p) + 1.0)
                    cand.append((p, q, gbar))
        # Sort and select top t_jastrow unique pairs
        cand = sorted(cand, key=lambda x: x[2], reverse=True)
        seen = set()
        for (p, q, g) in cand:
            if (p, q) in seen:
                continue
            pairs.append((p, q))
            seen.add((p, q))
            if len(pairs) >= self.t_jastrow:
                break
        if len(pairs) == 0:
            return pairs, cnorm
        gmax = 0.0
        gvals: Dict[Tuple[int, int], float] = {}
        for (p, q) in pairs:
            g = 1.0 / (abs(q - p) + 1.0)
            gvals[(p, q)] = g
            gmax = max(gmax, g)
        gmax = gmax if gmax > 0 else 1.0
        for k, v in gvals.items():
            cnorm[k] = float(v / gmax)
        return pairs, cnorm

    # --- Reference state ---
    def _prepare_hf(self) -> None:
        occ = [0] * self.n_qubits
        for s in range(self.n_occ_spatial):
            a = self._alpha_wire(s)
            b = self._beta_wire(s)
            if a < self.n_qubits:
                occ[a] = 1
            if b < self.n_qubits:
                occ[b] = 1
        qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=list(range(self.n_qubits)))

    # --- Circuit ---
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply SAGE-2M++ ansatz.

        Parameter order per layer:
          [ φ_0..φ_{N_sp-1},  γ_occ,  θ_{p in occ},  γ_mix,  ζ,  γ_vir ]
        """
        self._prepare_hf()

        k = 0
        for layer in range(self.L):
            # Spin-tied phases with small content-phase offsets
            for s in range(self.n_spatial):
                phi = params[k + s] + self.content_phase[s]
                qml.RZ(phi=phi, wires=self._alpha_wire(s))
                qml.RZ(phi=phi, wires=self._beta_wire(s))
            k += self.n_spatial

            # Intra-space occ-occ block (shared angle)
            gamma_occ = params[k]
            k += 1
            for matching in self.occ_matchings:
                for (p, q) in matching:
                    self._spin_singlet_xy(p=p, q=q, angle=gamma_occ)

            # Backbone matching selection (alternate per layer)
            backbone = self.backbone_map_1 if (layer % 2 == 0) else self.backbone_map_2
            # Per-occupied angles applied to matched virtual
            for p in self.occ_spatial:
                if p not in backbone:
                    continue
                theta_p = params[k]
                k += 1
                q = backbone[p]
                self._spin_singlet_xy(p=p, q=q, angle=theta_p)

            # Echoed micro-Jastrow (first half)
            zeta = params[k + 1]  # note: gamma_mix at k, zeta at k+1 (see order below)
            # We'll read but not increment k yet; done after mixer
            for (p, q) in self.jastrow_pairs:
                c_hat = self.jastrow_cnorm.get((p, q), 0.0)
                if c_hat <= 0.0:
                    continue
                # Implement (Z_pa+Z_pb)(Z_qa+Z_qb)/4 up to a constant factor with ZZ terms
                theta_pair = (zeta * c_hat) / 2.0  # matches exp(-i (ζ/2) c ZZ_total/4) via IsingZZ(theta_pair)
                pa, pb = self._alpha_wire(p), self._beta_wire(p)
                qa, qb = self._alpha_wire(q), self._beta_wire(q)
                qml.IsingZZ(phi=theta_pair, wires=[pa, qa])
                qml.IsingZZ(phi=theta_pair, wires=[pa, qb])
                qml.IsingZZ(phi=theta_pair, wires=[pb, qa])
                qml.IsingZZ(phi=theta_pair, wires=[pb, qb])

            # Sparse occ-vir mixer (shared angle with normalized weights)
            gamma_mix = params[k]
            k += 1
            zeta = params[k]
            k += 1
            for p in self.occ_spatial:
                for q in self.mixer_edges.get(p, []):
                    w = self.mixer_wnorm.get((p, q), 0.0)
                    if w <= 0.0:
                        continue
                    self._spin_singlet_xy(p=p, q=q, angle=gamma_mix * w)

            # Echoed micro-Jastrow (second half)
            for (p, q) in self.jastrow_pairs:
                c_hat = self.jastrow_cnorm.get((p, q), 0.0)
                if c_hat <= 0.0:
                    continue
                theta_pair = (zeta * c_hat) / 2.0
                pa, pb = self._alpha_wire(p), self._beta_wire(p)
                qa, qb = self._alpha_wire(q), self._beta_wire(q)
                qml.IsingZZ(phi=theta_pair, wires=[pa, qa])
                qml.IsingZZ(phi=theta_pair, wires=[pa, qb])
                qml.IsingZZ(phi=theta_pair, wires=[pb, qa])
                qml.IsingZZ(phi=theta_pair, wires=[pb, qb])

            # Intra-space vir-vir block (shared angle)
            gamma_vir = params[k]
            k += 1
            for matching in self.vir_matchings:
                for (p, q) in matching:
                    self._spin_singlet_xy(p=p, q=q, angle=gamma_vir)

        return
