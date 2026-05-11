from typing import cast, List, Tuple, Optional, Dict, Set

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SPMRHEAAnsatz(BaseVQEAnsatz):
    """SP-MRHEA: Symmetry-Projected Multi-Reference Hardware-Efficient Ansatz.

    Backbone: selected Single/Double excitations build a multi-reference superposition.
    Dressing: per-layer sparse Jastrow (ZZ), backflow (XY), and optional on-site phases.

    Parameter order:
      - Backbone singles: theta for each (i,a)
      - Backbone doubles: theta_d for each (i,j,a,b); if double_phase=True, then one extra phi_d per double
      - For each layer l=1..L:
          * Jastrow: if share_bins=True -> [lambda_bin[0..B-1]] else per-edge lambdas
          * Backflow: theta per backflow edge
          * On-site: gamma per active wire if enable_onsite

    Args:
        device (BaseDevice): backend device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of correlation dressing layers. Default: 2
        K_ref_s (int, optional): number of single excitations in backbone. Default: 4
        K_ref_d (int, optional): number of double excitations in backbone. Default: 2
        double_phase (bool, optional): include one ZZ phase parameter per double excitation. Default: True
        k_J (int, optional): top-k Jastrow neighbors per node (intra-spin). Default: 3
        B (int, optional): number of Jastrow magnitude bins (if share_bins). Default: 3
        share_bins (bool, optional): share one parameter per bin and scale by edge weight. Default: True
        xi_J (float, optional): Jastrow weight length scale (active-index distance). Default: 2.0
        k_B (int, optional): top-k backflow neighbors per node (intra-spin). Default: 2
        xi_B (float, optional): Backflow neighbor scoring length scale. Default: 2.0
        active_space (Optional[List[int]], optional): active spin-orbital wires; if None, auto near Fermi. Default: None
        split_spin (bool, optional): restrict all two-qubit interactions to same-spin wires. Default: True
        enable_onsite (bool, optional): include on-site RZ phases per active qubit. Default: True
        xi_ref (float, optional): length scale for ranking reference excitations by distance. Default: 1.5
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        K_ref_s: int = 4,
        K_ref_d: int = 2,
        double_phase: bool = True,
        k_J: int = 3,
        B: int = 3,
        share_bins: bool = True,
        xi_J: float = 2.0,
        k_B: int = 2,
        xi_B: float = 2.0,
        active_space: Optional[List[int]] = None,
        split_spin: bool = True,
        enable_onsite: bool = True,
        xi_ref: float = 1.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes (allowed getters only)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.K_ref_s: int = max(0, int(K_ref_s))
        self.K_ref_d: int = max(0, int(K_ref_d))
        self.double_phase: bool = bool(double_phase)
        self.k_J: int = max(0, int(k_J))
        self.B: int = max(1, int(B))
        self.share_bins: bool = bool(share_bins)
        self.xi_J: float = max(1e-6, float(xi_J))
        self.k_B: int = max(0, int(k_B))
        self.xi_B: float = max(1e-6, float(xi_B))
        self.split_spin: bool = bool(split_spin)
        self.enable_onsite: bool = bool(enable_onsite)
        self.xi_ref: float = max(1e-6, float(xi_ref))

        # Active space (auto: window around Fermi with small margin)
        if active_space is None:
            N = self.n_qubits
            n_e = max(0, min(self.n_electrons, N))
            margin = min(4, int(math.ceil(0.1 * max(1, N))))
            n_active_target = max(2, min(N, 2 * n_e + 2 * margin))
            start = max(0, n_e - n_active_target // 2)
            end = min(N, start + n_active_target)
            if end - start < n_active_target:
                start = max(0, end - n_active_target)
            self.active_wires: List[int] = list(range(start, end))
        else:
            filt = [int(i) for i in active_space if 0 <= int(i) < self.n_qubits]
            self.active_wires = sorted(list(dict.fromkeys(filt)))
            if len(self.active_wires) == 0:
                self.active_wires = list(range(self.n_qubits))
        self.n_active: int = len(self.active_wires)
        self._pos_in_active: Dict[int, int] = {w: i for i, w in enumerate(self.active_wires)}

        # HF reference occupation: first n_electrons as occupied
        self.n_occ_spin: int = max(0, min(self.n_electrons, self.n_qubits))

        # Occupied/Virtual sets within active space
        self.occ_active: List[int] = [w for w in self.active_wires if w < self.n_occ_spin]
        self.virt_active: List[int] = [w for w in self.active_wires if w >= self.n_occ_spin]

        # Build backbone excitation sets
        self.S1_singles: List[Tuple[int, int]] = self._select_singles()
        self.S2_doubles: List[Tuple[int, int, int, int]] = self._select_doubles()

        # Dressing graphs
        (
            self.jastrow_edges,
            self.jastrow_weights,
            self.jastrow_bins_idx,
            self.jastrow_sublayers,
        ) = self._build_jastrow()
        self.backflow_edges, self.backflow_sublayers = self._build_backflow()

        # Parameter counting
        self.n_backbone_params: int = len(self.S1_singles)  # singles
        self.n_backbone_params += len(self.S2_doubles)  # doubles angles
        if self.double_phase:
            self.n_backbone_params += len(self.S2_doubles)  # one extra per double

        if self.share_bins:
            n_lambda = self.B if len(self.jastrow_edges) > 0 else 0
        else:
            n_lambda = len(self.jastrow_edges)
        n_theta = len(self.backflow_edges)
        n_gamma = self.n_active if self.enable_onsite else 0
        self.n_params_per_layer: int = n_lambda + n_theta + n_gamma
        self.n_params: int = self.n_backbone_params + self.L * self.n_params_per_layer

    # -------------------------- selection helpers --------------------------
    def _sectorize(self, nodes: Optional[List[int]] = None) -> List[List[int]]:
        arr = self.active_wires if nodes is None else nodes
        if not self.split_spin:
            return [arr]
        even = [w for w in arr if (w % 2) == 0]
        odd = [w for w in arr if (w % 2) == 1]
        out: List[List[int]] = []
        if len(even) > 0:
            out.append(even)
        if len(odd) > 0:
            out.append(odd)
        return out if len(out) > 0 else [arr]

    def _dist(self, p: int, q: int) -> int:
        return abs(self._pos_in_active[p] - self._pos_in_active[q])

    def _score_pair(self, p: int, q: int, xi: float) -> float:
        return math.exp(-float(self._dist(p, q)) / float(xi))

    def _select_singles(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int, float]] = []
        if len(self.occ_active) == 0 or len(self.virt_active) == 0:
            return []
        for occ_sector in self._sectorize(self.occ_active):
            spin = 0 if len(occ_sector) == 0 else (occ_sector[0] % 2)
            virt_sector = [v for v in self.virt_active if ((v % 2) == spin) or (not self.split_spin)]
            for i in occ_sector:
                for a in virt_sector:
                    s = self._score_pair(i, a, self.xi_ref)
                    pairs.append((i, a, s))
        pairs.sort(key=lambda t: (-t[2], self._dist(t[0], t[1]), t[0], t[1]))
        uniq: List[Tuple[int, int]] = []
        seen: Set[Tuple[int, int]] = set()
        for i, a, _ in pairs:
            e = (min(i, a), max(i, a))
            if e in seen:
                continue
            seen.add(e)
            uniq.append((i, a))
            if len(uniq) >= self.K_ref_s:
                break
        return uniq

    def _select_doubles(self) -> List[Tuple[int, int, int, int]]:
        quads: List[Tuple[int, int, int, int, float]] = []
        if len(self.occ_active) < 2 or len(self.virt_active) < 2:
            return []
        # Build best single pairs per spin, then combine
        singles_up = [(i, a) for (i, a) in self.S1_singles if (i % 2) == 0]
        singles_dn = [(i, a) for (i, a) in self.S1_singles if (i % 2) == 1]
        # ensure some candidates if S1 is small: generate top pairs directly
        def best_pairs_of_spin(parity: int) -> List[Tuple[int, int]]:
            occ = [i for i in self.occ_active if (i % 2) == parity or (not self.split_spin)]
            virt = [a for a in self.virt_active if (a % 2) == parity or (not self.split_spin)]
            cand: List[Tuple[int, int, float]] = []
            for i in occ:
                for a in virt:
                    cand.append((i, a, self._score_pair(i, a, self.xi_ref)))
            cand.sort(key=lambda t: (-t[2], self._dist(t[0], t[1])))
            out: List[Tuple[int, int]] = []
            seen: Set[Tuple[int, int]] = set()
            for i, a, _ in cand:
                e = (min(i, a), max(i, a))
                if e in seen:
                    continue
                seen.add(e)
                out.append((i, a))
                if len(out) >= max(2, self.K_ref_d):
                    break
            return out
        if len(singles_up) == 0:
            singles_up = best_pairs_of_spin(0)
        if len(singles_dn) == 0:
            singles_dn = best_pairs_of_spin(1)
        # Combine one up and one down pair
        for (i, a) in singles_up:
            for (j, b) in singles_dn:
                score = self._score_pair(i, a, self.xi_ref) + self._score_pair(j, b, self.xi_ref)
                quads.append((i, j, a, b, score))
        # Same-spin doubles if needed (still Sz-conserving)
        if len(quads) < self.K_ref_d:
            pool = singles_up + singles_dn
            for idx1 in range(len(pool)):
                for idx2 in range(idx1 + 1, len(pool)):
                    (i, a) = pool[idx1]
                    (j, b) = pool[idx2]
                    # avoid using the same orbital twice
                    if len({i, j, a, b}) < 4:
                        continue
                    score = self._score_pair(i, a, self.xi_ref) + self._score_pair(j, b, self.xi_ref)
                    quads.append((i, j, a, b, score))
        quads.sort(key=lambda q: (-q[4], self._dist(q[0], q[2]) + self._dist(q[1], q[3])))
        out: List[Tuple[int, int, int, int]] = []
        seen: Set[Tuple[int, int, int, int]] = set()
        for (i, j, a, b, _) in quads:
            key = tuple(sorted([i, j]) + sorted([a, b]))  # type: ignore
            if key in seen:
                continue
            seen.add(key)
            out.append((i, j, a, b))
            if len(out) >= self.K_ref_d:
                break
        return out

    # -------------------------- dressing graph helpers --------------------------
    def _weight_from_distance(self, d: int, xi: float) -> float:
        return math.exp(-float(d) / float(xi))

    def _topk_edges_in_sector(self, nodes: List[int], k: int, xi: float) -> Tuple[Set[Tuple[int, int]], Dict[Tuple[int, int], float]]:
        edges: Set[Tuple[int, int]] = set()
        weights: Dict[Tuple[int, int], float] = {}
        if len(nodes) < 2 or k <= 0:
            return edges, weights
        pos = {w: self._pos_in_active[w] for w in nodes}
        for p in nodes:
            cand: List[Tuple[int, int, float]] = []
            for q in nodes:
                if q == p:
                    continue
                d = abs(pos[p] - pos[q])
                wgt = self._weight_from_distance(d=d, xi=xi)
                cand.append((p, q, wgt))
            cand.sort(key=lambda t: (-t[2], abs(pos[t[0]] - pos[t[1]]), t[1]))
            for _, q, wgt in cand[:k]:
                a, b = (p, q) if p < q else (q, p)
                if (a, b) not in edges:
                    edges.add((a, b))
                    weights[(a, b)] = wgt
        if len(weights) > 0:
            wmax = max(abs(v) for v in weights.values())
            if wmax > 0:
                for e in list(weights.keys()):
                    weights[e] = float(abs(weights[e]) / wmax)
        return edges, weights

    def _build_matchings(self, edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        remaining = list(edges)
        matchings: List[List[Tuple[int, int]]] = []
        while remaining:
            used: Set[int] = set()
            layer: List[Tuple[int, int]] = []
            next_remaining: List[Tuple[int, int]] = []
            for (u, v) in remaining:
                if (u not in used) and (v not in used):
                    layer.append((u, v))
                    used.add(u)
                    used.add(v)
                else:
                    next_remaining.append((u, v))
            matchings.append(layer)
            remaining = next_remaining
        return matchings

    def _build_jastrow(self) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], float], Dict[Tuple[int, int], int], List[List[Tuple[int, int]]]]:
        all_edges: Set[Tuple[int, int]] = set()
        weights: Dict[Tuple[int, int], float] = {}
        for sector in self._sectorize():
            e_set, w_map = self._topk_edges_in_sector(sector, k=self.k_J, xi=self.xi_J)
            all_edges |= e_set
            weights.update(w_map)
        edges = sorted(list(all_edges))
        for e in edges:
            if e not in weights:
                p, q = e
                d = self._dist(p, q)
                weights[e] = self._weight_from_distance(d=d, xi=self.xi_J)
        if len(edges) > 0:
            wmax = max(abs(weights[e]) for e in edges)
            if wmax > 0:
                for e in edges:
                    weights[e] = float(abs(weights[e]) / wmax)
        bins_idx: Dict[Tuple[int, int], int] = {}
        if len(edges) > 0:
            # quantile-like binning by rank
            order = sorted(edges, key=lambda e: weights[e])
            m = len(edges)
            for r, e in enumerate(order):
                b = int((r * self.B) // m)
                if b >= self.B:
                    b = self.B - 1
                bins_idx[e] = b
        sublayers = self._build_matchings(edges)
        return edges, weights, bins_idx, sublayers

    def _build_backflow(self) -> Tuple[List[Tuple[int, int]], List[List[Tuple[int, int]]]]:
        all_edges: Set[Tuple[int, int]] = set()
        for sector in self._sectorize():
            e_set, _ = self._topk_edges_in_sector(sector, k=self.k_B, xi=self.xi_B)
            all_edges |= e_set
        edges = sorted(list(all_edges))
        sublayers = self._build_matchings(edges)
        return edges, sublayers

    # -------------------------- circuit --------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SP-MRHEA circuit."""
        # Prepare HF reference |1..1 0..0|
        if self.n_qubits > 0:
            occ = [1 if i < self.n_occ_spin else 0 for i in range(self.n_qubits)]
            qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=list(range(self.n_qubits)))

        if self.n_active == 0:
            return

        idx = 0
        # Backbone: singles
        for (i, a) in self.S1_singles:
            theta = params[idx]
            idx += 1
            qml.SingleExcitation(phi=theta, wires=(i, a))
        # Backbone: doubles (+ optional phase)
        for (i, j, a, b) in self.S2_doubles:
            theta_d = params[idx]
            idx += 1
            qml.DoubleExcitation(phi=theta_d, wires=[i, j, a, b])
            if self.double_phase:
                phi_d = params[idx]
                idx += 1
                # identical phase applied on each excitation path to control relative phase
                qml.IsingZZ(phi=phi_d, wires=(i, a))
                qml.IsingZZ(phi=phi_d, wires=(j, b))

        # Correlation dressing layers
        for _ in range(self.L):
            # Jastrow stage
            if len(self.jastrow_edges) > 0:
                if self.share_bins:
                    lam_bins: List[float] = []
                    for _b in range(self.B):
                        lam_bins.append(params[idx])
                        idx += 1
                    for sub in self.jastrow_sublayers:
                        for (p, q) in sub:
                            e = (p, q) if p < q else (q, p)
                            b = self.jastrow_bins_idx.get(e, 0)
                            w = self.jastrow_weights.get(e, 1.0)
                            qml.IsingZZ(phi=lam_bins[b] * w, wires=(p, q))
                else:
                    for sub in self.jastrow_sublayers:
                        for (p, q) in sub:
                            lam = params[idx]
                            idx += 1
                            qml.IsingZZ(phi=lam, wires=(p, q))

            # Backflow (XY) stage
            if len(self.backflow_edges) > 0:
                for sub in self.backflow_sublayers:
                    for (p, q) in sub:
                        theta = params[idx]
                        idx += 1
                        qml.IsingXY(phi=-2.0 * theta, wires=(p, q))

            # On-site Z phases
            if self.enable_onsite:
                for w in self.active_wires:
                    gamma = params[idx]
                    idx += 1
                    qml.RZ(phi=gamma, wires=w)
        # end circuit
