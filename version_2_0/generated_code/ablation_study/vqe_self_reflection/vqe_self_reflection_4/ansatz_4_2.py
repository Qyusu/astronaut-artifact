from typing import Dict, List, Tuple, Optional, Set, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class TreeGaussianBackboneAnsatz(BaseVQEAnsatz):
    """Tree‑Gaussian Backbone with Gradient‑Aware Thawed Subset, Alternating‑Stir Diagonals
    and Compact Pair‑Hopping (final refinement).

    Circuit blocks (in order):
        U_ref (compact geminal seeds) → U_G^{tree} (global tree Gaussian)
        → U_L1 (thawed + binned spin-adapted Givens) → U_BW (two-scale brickwork)
        → U_pair (compact pair-hopping) → U_J^{alt-stir} (alternating-stir Jastrow)
        → U_PD^{alt-stir} (alternating-stir pair-density approx)
        → off-echo layers (reuse θ, λ with off-centered scaling) → optional long-range bridges.

    Notes:
    - Particle number and spin are preserved by excitation/OrbitalRotation gates; diagonal layers are Z-type.
    - Stir strengths (epsilon_stir, epsilon_pd_stir) are fixed, small values for robust gradients.
    - Parameter tying: a subset of edges are "thawed" (independent parameters); the rest are grouped into bins
      that share a single parameter each. Binning is based on a simple importance proxy.

    Args:
        device: QXMT device wrapper.
        hamiltonian: MolecularHamiltonian (use only allowed getters).
        d_max (int, optional): Connectivity proxy for building candidate edges; controls the maximum
            spatial distance considered when forming edge pools (>=1). Default: 3.
        k_ref_cap (Optional[int], optional): Cap for compact geminal reference seeds. Default None →
            min(4, ceil(m_spatial/3)).
        k_pair_cap (Optional[int], optional): Cap for compact pair-hopping terms. Default None →
            min(4, ceil(m_spatial/3)).
        gamma_thaw (float, optional): Fraction of candidate edges marked as thawed. Default: 0.30.
        k_thaw_min (int, optional): Minimum number of thawed parameters. Default: 4.
        p_target (int, optional): Target parameters budget used to choose number of bins Q. Default: 40.
        q_max (int, optional): Maximum number of bins for tied parameters. Default: 3.
        epsilon_stir (float, optional): Fixed G-stir angle for Jastrow alt-stir sandwiches. Default: 0.02.
        epsilon_pd_stir (float, optional): Fixed G-stir angle for pair-density alt-stir sandwiches. Default: 0.02.
        echo_layers (int, optional): Number of off-echo layers. Default: 1.
        echo_scale_auto (bool, optional): If True, compute off-echo scale s via size-aware rule. Default: True.
        echo_scale_base (float, optional): Base off-echo scale used when auto=False. Default: 0.8.
        use_bridges (bool, optional): Include a few long-range OrbitalRotation "bridges". Default: True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        d_max: int = 3,
        k_ref_cap: Optional[int] = None,
        k_pair_cap: Optional[int] = None,
        gamma_thaw: float = 0.30,
        k_thaw_min: int = 4,
        p_target: int = 40,
        q_max: int = 3,
        epsilon_stir: float = 0.02,
        epsilon_pd_stir: float = 0.02,
        echo_layers: int = 1,
        echo_scale_auto: bool = True,
        echo_scale_base: float = 0.8,
        use_bridges: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes (only via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        nso_active = self.hamiltonian.get_active_spin_orbitals()
        nso_total = self.hamiltonian.get_spin_orbitals()
        nso = nso_active if nso_active and nso_active > 0 else (nso_total if nso_total and nso_total > 0 else self.n_qubits)
        self.m_spatial: int = max(1, nso // 2)

        ne_active = self.hamiltonian.get_active_electrons()
        ne_total = self.hamiltonian.get_electrons()
        self.n_electrons: int = ne_active if ne_active and ne_active > 0 else (ne_total if ne_total and ne_total > 0 else min(self.n_qubits, 2 * self.m_spatial))

        # Hyperparameters
        self.d_max: int = max(1, int(d_max))
        cap_default = min(4, math.ceil(self.m_spatial / 3))
        self.k_ref_cap: int = int(cap_default if k_ref_cap is None else max(0, int(k_ref_cap)))
        self.k_pair_cap: int = int(cap_default if k_pair_cap is None else max(0, int(k_pair_cap)))
        self.gamma_thaw: float = float(gamma_thaw)
        self.k_thaw_min: int = max(0, int(k_thaw_min))
        self.p_target: int = max(1, int(p_target))
        self.q_max: int = max(1, int(q_max))
        self.epsilon_stir: float = float(epsilon_stir)
        self.epsilon_pd_stir: float = float(epsilon_pd_stir)
        self.echo_layers: int = max(0, int(echo_layers))
        self.echo_scale_auto: bool = bool(echo_scale_auto)
        self.echo_scale_base: float = float(echo_scale_base)
        self.use_bridges: bool = bool(use_bridges)

        # Occupancies
        self.n_occ_spatial: int = max(0, min(self.m_spatial, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.m_spatial - self.n_occ_spatial)

        # Derived fixed items
        self.hf_state = self._build_hf_state()
        self.echo_scale: float = self._compute_echo_scale()

        # Edge sets and grouping
        self.tree_edges: List[Tuple[int, int]] = self._build_tree_edges()
        self.nn_edges: List[Tuple[int, int]] = self._chain_pairs(dist=1)
        self.dist2_edges: List[Tuple[int, int]] = self._chain_pairs(dist=2) if self.m_spatial >= 3 else []

        # Candidate edge pool for thaw/bin selection (limit by d_max)
        self.candidate_edges: List[Tuple[int, int]] = self._build_candidate_edges()
        self.edge_scores: Dict[Tuple[int, int], float] = self._edge_importance_scores(self.candidate_edges)
        self.thaw_edges, self.bin_edges, self.num_bins = self._thaw_and_bin(self.candidate_edges, self.edge_scores)

        # Stirring matchings (two disjoint NN matchings)
        self.matchings: List[List[Tuple[int, int]]] = self._build_matchings()

        # Reference and pair-hopping pairs
        self.ref_pairs: List[Tuple[int, int]] = self._select_ref_pairs()
        self.pair_hoppings: List[Tuple[int, int]] = self._select_pair_hopping()

        # Bridges (long-range)
        self.bridge_pairs: List[Tuple[int, int]] = self._select_bridges() if self.use_bridges else []

        # Build parameter indexing
        self._build_param_indexing()

    # ----------------------- helpers (indices/wires) -----------------------
    def _alpha(self, sidx: int) -> int:
        return 2 * sidx

    def _beta(self, sidx: int) -> int:
        return 2 * sidx + 1

    def _edge(self, p: int, q: int) -> Tuple[int, int]:
        return (p, q) if p < q else (q, p)

    def _wire_interval(self, w_start: int, w_end: int) -> List[int]:
        if w_start <= w_end:
            return list(range(w_start, w_end + 1))
        return list(range(w_start, w_end - 1, -1))

    def _build_hf_state(self) -> List[int]:
        state = [0] * self.n_qubits
        to_fill = min(self.n_qubits, self.n_electrons)
        for k in range(to_fill):
            state[k] = 1
        return state

    def _compute_echo_scale(self) -> float:
        if not self.echo_scale_auto:
            return self.echo_scale_base
        # s = 1 − 0.2·min(1, |A|/20) with |A| ~ m_spatial
        return 1.0 - 0.2 * min(1.0, float(self.m_spatial) / 20.0)

    # ----------------------- edge construction -----------------------
    def _chain_pairs(self, dist: int = 1) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for p in range(self.m_spatial - dist):
            pairs.append((p, p + dist))
        return pairs

    def _build_tree_edges(self) -> List[Tuple[int, int]]:
        # Balanced butterfly-style tree: connect block boundaries with increasing block size
        edges: List[Tuple[int, int]] = []
        block = 2
        while block <= self.m_spatial:
            step = block
            half = block // 2
            for start in range(0, self.m_spatial - block + 1, step):
                left = start + half - 1
                right = start + half
                edges.append(self._edge(left, right))
            block *= 2
        # If size is odd, add local leaf pairs (0,1),(2,3),... to ensure coverage
        if self.m_spatial >= 2:
            for p in range(0, self.m_spatial - 1, 2):
                e = self._edge(p, p + 1)
                if e not in edges:
                    edges.append(e)
        return edges

    def _build_candidate_edges(self) -> List[Tuple[int, int]]:
        edges: Set[Tuple[int, int]] = set()
        # include tree edges
        edges.update(self.tree_edges)
        # include chain up to d_max
        for d in range(1, self.d_max + 1):
            for e in self._chain_pairs(dist=d):
                edges.add(self._edge(*e))
        return sorted(list(edges))

    def _edge_importance_scores(self, edges: List[Tuple[int, int]]) -> Dict[Tuple[int, int], float]:
        # Simple, robust proxy using distance, degree centrality, and occ-virt crossing
        if not edges:
            return {}
        # degrees
        deg = [0] * self.m_spatial
        for (p, q) in edges:
            deg[p] += 1
            deg[q] += 1
        max_deg = max(1, max(deg))
        # components
        dists = [abs(p - q) for (p, q) in edges]
        max_dist = max(1, max(dists))
        # occupancy indicator
        def occ_flag(x: int) -> int:
            return 1 if x < self.n_occ_spatial else 0
        scores: Dict[Tuple[int, int], float] = {}
        # weights (α, β share same simple proxy here), γ, δ
        alpha, beta, gamma, delta = 0.6, 0.25, 0.1, 0.05
        for (p, q) in edges:
            d = abs(p - q)
            proxy = 1.0 / (1.0 + d)  # MP2/Fock simple surrogate
            mp2_norm = proxy  # used for both
            fock_norm = proxy
            central = (deg[p] + deg[q]) / (2.0 * max_deg)
            delta_n = abs(occ_flag(p) - occ_flag(q))
            s = alpha * mp2_norm + beta * fock_norm + gamma * central + delta * delta_n
            scores[(p, q)] = float(s)
        # normalize to [0,1]
        smax = max(1e-12, max(scores.values()))
        for k in list(scores.keys()):
            scores[k] = scores[k] / smax
        return scores

    def _thaw_and_bin(
        self, edges: List[Tuple[int, int]], scores: Dict[Tuple[int, int], float]
    ) -> Tuple[List[Tuple[int, int]], List[List[Tuple[int, int]]], int]:
        if not edges:
            return [], [], 0
        ranked = sorted(edges, key=lambda e: scores.get(e, 0.0), reverse=True)
        k_thaw = max(self.k_thaw_min, int(math.ceil(self.gamma_thaw * len(edges))))
        k_thaw = min(k_thaw, len(ranked))
        thaw = ranked[:k_thaw]
        remaining = ranked[k_thaw:]
        if not remaining:
            return thaw, [], 0
        # determine number of bins Q
        q = min(self.q_max, max(1, int(math.ceil(len(remaining) / float(self.p_target)))))
        # quantile split by score
        bins: List[List[Tuple[int, int]]] = [[] for _ in range(q)]
        for idx, e in enumerate(remaining):
            b = min(q - 1, int(idx * q / len(remaining)))
            bins[b].append(e)
        # ensure no empty bins if possible
        bins = [b for b in bins if len(b) > 0]
        return thaw, bins, len(bins)

    def _build_matchings(self) -> List[List[Tuple[int, int]]]:
        # Two disjoint NN matchings: even-odd and odd-even
        m1 = [(p, p + 1) for p in range(0, self.m_spatial - 1, 2)]
        m2 = [(p, p + 1) for p in range(1, self.m_spatial - 1, 2)]
        return [m1, m2]

    def _select_ref_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        k_ref = min(self.k_ref_cap, self.n_occ_spatial, self.n_virt_spatial)
        for r in range(k_ref):
            i = r
            a = self.n_occ_spatial + r
            if a < self.m_spatial:
                pairs.append((i, a))
        return pairs

    def _select_pair_hopping(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        k_pair = min(self.k_pair_cap, self.n_occ_spatial, self.n_virt_spatial)
        for r in range(k_pair):
            i = r
            a = self.n_occ_spatial + r
            if a < self.m_spatial:
                pairs.append((i, a))
        return pairs

    def _select_bridges(self) -> List[Tuple[int, int]]:
        bridges: List[Tuple[int, int]] = []
        if self.m_spatial >= 2:
            bridges.append((0, self.m_spatial - 1))
        if self.m_spatial >= 6:
            bridges.append((self.m_spatial // 3, 2 * self.m_spatial // 3))
        return bridges

    # ----------------------- parameter indexing -----------------------
    def _build_param_indexing(self) -> None:
        idx = 0
        # Global tree Gaussian strengths (shared across edges)
        self.idx_chi_T: int = idx
        idx += 1
        self.idx_chi_T2: int = idx
        idx += 1

        # U_ref (geminal seeds)
        self.idx_ref: List[int] = []
        for _ in self.ref_pairs:
            self.idx_ref.append(idx)
            idx += 1

        # U_L1 thawed parameters
        self.idx_thaw: List[int] = []
        for _ in self.thaw_edges:
            self.idx_thaw.append(idx)
            idx += 1

        # U_L1 bins
        self.idx_bins: List[int] = []
        for _ in range(self.num_bins):
            self.idx_bins.append(idx)
            idx += 1

        # U_BW two-scale brickwork (global)
        self.idx_bw1: int = idx
        idx += 1
        self.idx_bw2: int = idx
        idx += 1

        # U_pair (compact pair-hopping)
        self.idx_kappa: List[int] = []
        for _ in self.pair_hoppings:
            self.idx_kappa.append(idx)
            idx += 1

        # Jastrow diagonal strengths per group (thaw + bins)
        self.idx_lambda_thaw: List[int] = []
        for _ in self.thaw_edges:
            self.idx_lambda_thaw.append(idx)
            idx += 1
        self.idx_lambda_bins: List[int] = []
        for _ in range(self.num_bins):
            self.idx_lambda_bins.append(idx)
            idx += 1

        # Pair-density diagonal strengths per group (thaw + bins)
        self.idx_eta_thaw: List[int] = []
        for _ in self.thaw_edges:
            self.idx_eta_thaw.append(idx)
            idx += 1
        self.idx_eta_bins: List[int] = []
        for _ in range(self.num_bins):
            self.idx_eta_bins.append(idx)
            idx += 1

        # Bridges
        self.idx_bridges: List[int] = []
        for _ in self.bridge_pairs:
            self.idx_bridges.append(idx)
            idx += 1

        self.n_params = idx

    # ----------------------- group parameter access -----------------------
    def _theta_for_edge(self, e: Tuple[int, int], params: qml.numpy.ndarray):
        # priority: thawed → binned → 0.0
        if e in self.thaw_edges:
            i = self.thaw_edges.index(e)
            return params[self.idx_thaw[i]]
        # find bin membership
        for b_idx, blist in enumerate(self.bin_edges):
            if e in blist:
                return params[self.idx_bins[b_idx]]
        return 0.0

    def _lambda_for_edge(self, e: Tuple[int, int], params: qml.numpy.ndarray):
        if e in self.thaw_edges:
            i = self.thaw_edges.index(e)
            return params[self.idx_lambda_thaw[i]]
        for b_idx, blist in enumerate(self.bin_edges):
            if e in blist:
                return params[self.idx_lambda_bins[b_idx]]
        return 0.0

    def _eta_for_edge(self, e: Tuple[int, int], params: qml.numpy.ndarray):
        if e in self.thaw_edges:
            i = self.thaw_edges.index(e)
            return params[self.idx_eta_thaw[i]]
        for b_idx, blist in enumerate(self.bin_edges):
            if e in blist:
                return params[self.idx_eta_bins[b_idx]]
        return 0.0

    # ----------------------- circuit -----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Initialize HF reference
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        # U_ref: compact geminal seeds
        for k, (i, a) in enumerate(self.ref_pairs):
            xi = params[self.idx_ref[k]]
            qml.FermionicDoubleExcitation(
                weight=xi, wires1=[self._alpha(i), self._beta(i)], wires2=[self._alpha(a), self._beta(a)]
            )

        # U_G^{tree}: global tree Gaussian (shared strength) + optional dist-2
        chi_T = params[self.idx_chi_T]
        for (p, q) in self.tree_edges:
            qml.OrbitalRotation(phi=chi_T, wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)])
        if self.dist2_edges:
            chi_T2 = params[self.idx_chi_T2]
            for (p, q) in self.dist2_edges:
                qml.OrbitalRotation(
                    phi=chi_T2, wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)]
                )

        # U_L1: thawed independent + binned tied parameters
        for t_idx, (p, q) in enumerate(self.thaw_edges):
            th = params[self.idx_thaw[t_idx]]
            qml.OrbitalRotation(phi=th, wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)])
        for b_idx, blist in enumerate(self.bin_edges):
            if not blist:
                continue
            theta_b = params[self.idx_bins[b_idx]]
            for (p, q) in blist:
                qml.OrbitalRotation(
                    phi=theta_b, wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)]
                )

        # U_BW: two-scale brickwork (global ϑ1 for NN, ϑ2 for dist-2)
        bw1 = params[self.idx_bw1]
        for (p, q) in self.nn_edges:
            qml.OrbitalRotation(phi=bw1, wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)])
        bw2 = params[self.idx_bw2]
        for (p, q) in self.dist2_edges:
            qml.OrbitalRotation(phi=bw2, wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)])

        # U_pair: compact singlet pair-hopping
        for k, (i, a) in enumerate(self.pair_hoppings):
            kappa = params[self.idx_kappa[k]]
            qml.FermionicDoubleExcitation(
                weight=kappa, wires1=[self._alpha(i), self._beta(i)], wires2=[self._alpha(a), self._beta(a)]
            )

        # U_J^{alt-stir}: alternating-stir Jastrow per matching
        for m_idx, match in enumerate(self.matchings):
            sigma = 1.0 if m_idx % 2 == 0 else -1.0
            for (p, q) in match:
                e = self._edge(p, q)
                lam = self._lambda_for_edge(e, params)
                if lam == 0.0 and self.epsilon_stir == 0.0:
                    continue
                # pre-stir with G
                if self.epsilon_stir != 0.0:
                    qml.OrbitalRotation(
                        phi=sigma * self.epsilon_stir,
                        wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)],
                    )
                # diagonal Jastrow approx: ZZ on alpha pair and beta pair
                if lam != 0.0:
                    qml.IsingZZ(phi=lam, wires=[self._alpha(p), self._alpha(q)])
                    qml.IsingZZ(phi=lam, wires=[self._beta(p), self._beta(q)])
                # post-stir inverse
                if self.epsilon_stir != 0.0:
                    qml.OrbitalRotation(
                        phi=-sigma * self.epsilon_stir,
                        wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)],
                    )

        # U_PD^{alt-stir}: alternating-stir pair-density (diagonal approx via local RZ)
        for m_idx, match in enumerate(self.matchings):
            sigma = 1.0 if m_idx % 2 == 0 else -1.0
            for (p, q) in match:
                e = self._edge(p, q)
                eta = self._eta_for_edge(e, params)
                if eta == 0.0 and self.epsilon_pd_stir == 0.0:
                    continue
                if self.epsilon_pd_stir != 0.0:
                    qml.OrbitalRotation(
                        phi=sigma * self.epsilon_pd_stir,
                        wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)],
                    )
                if eta != 0.0:
                    half = 0.5 * eta
                    qml.RZ(phi=half, wires=self._alpha(p))
                    qml.RZ(phi=half, wires=self._beta(p))
                    qml.RZ(phi=half, wires=self._alpha(q))
                    qml.RZ(phi=half, wires=self._beta(q))
                if self.epsilon_pd_stir != 0.0:
                    qml.OrbitalRotation(
                        phi=-sigma * self.epsilon_pd_stir,
                        wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)],
                    )

        # Off-centered echo layers (reuse θ_e and λ_e with scales)
        s = self.echo_scale
        for _ in range(self.echo_layers):
            # forward products: exp(-i θ G) then exp(-i λ J)
            # operate over thaw and all binned edges
            # G layer
            for e in self.thaw_edges:
                (p, q) = e
                th = self._theta_for_edge(e, params)
                if th != 0.0:
                    qml.OrbitalRotation(
                        phi=-th, wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)]
                    )
            for b_idx, blist in enumerate(self.bin_edges):
                if not blist:
                    continue
                theta_b = params[self.idx_bins[b_idx]]
                if theta_b == 0.0:
                    continue
                for (p, q) in blist:
                    qml.OrbitalRotation(
                        phi=-theta_b,
                        wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)],
                    )
            # J diagonal layer
            for e in self.thaw_edges:
                (p, q) = e
                lam = self._lambda_for_edge(e, params)
                if lam != 0.0:
                    qml.IsingZZ(phi=lam, wires=[self._alpha(p), self._alpha(q)])
                    qml.IsingZZ(phi=lam, wires=[self._beta(p), self._beta(q)])
            for b_idx, blist in enumerate(self.bin_edges):
                if not blist:
                    continue
                lam = params[self.idx_lambda_bins[b_idx]] if b_idx < len(self.idx_lambda_bins) else 0.0
                if lam == 0.0:
                    continue
                for (p, q) in blist:
                    qml.IsingZZ(phi=lam, wires=[self._alpha(p), self._alpha(q)])
                    qml.IsingZZ(phi=lam, wires=[self._beta(p), self._beta(q)])
            # scaled inverse layers: exp(+i sθ θ G) then exp(+i sλ λ J)
            for e in self.thaw_edges:
                (p, q) = e
                th = self._theta_for_edge(e, params)
                if th != 0.0 and s != 0.0:
                    qml.OrbitalRotation(
                        phi=s * th,
                        wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)],
                    )
            for b_idx, blist in enumerate(self.bin_edges):
                if not blist:
                    continue
                theta_b = params[self.idx_bins[b_idx]]
                if theta_b != 0.0 and s != 0.0:
                    for (p, q) in blist:
                        qml.OrbitalRotation(
                            phi=s * theta_b,
                            wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)],
                        )
            for e in self.thaw_edges:
                (p, q) = e
                lam = self._lambda_for_edge(e, params)
                if lam != 0.0 and s != 0.0:
                    qml.IsingZZ(phi=s * lam, wires=[self._alpha(p), self._alpha(q)])
                    qml.IsingZZ(phi=s * lam, wires=[self._beta(p), self._beta(q)])
            for b_idx, blist in enumerate(self.bin_edges):
                if not blist:
                    continue
                lam = params[self.idx_lambda_bins[b_idx]] if b_idx < len(self.idx_lambda_bins) else 0.0
                if lam != 0.0 and s != 0.0:
                    for (p, q) in blist:
                        qml.IsingZZ(phi=s * lam, wires=[self._alpha(p), self._alpha(q)])
                        qml.IsingZZ(phi=s * lam, wires=[self._beta(p), self._beta(q)])

        # Bridges (long-range orbital rotations)
        for b, (p, q) in enumerate(self.bridge_pairs):
            phi = params[self.idx_bridges[b]]
            qml.OrbitalRotation(phi=phi, wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)])
