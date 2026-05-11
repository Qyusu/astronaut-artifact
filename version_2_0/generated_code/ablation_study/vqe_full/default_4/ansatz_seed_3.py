from typing import cast, List, Tuple, Optional, Dict

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class COTNAAnsatz(BaseVQEAnsatz):
    """COTNA: Clustered Orbital Tree-Network Ansatz

    Structure per layer:
      1) Intra-cluster balanced binary trees with number-conserving exchanges (IsingXY) and ZZ phases.
      2) Inter-cluster bridge entanglers across selected boundary edges with shared parameters.
      3) Optional per-node Z phases.

    Clustering and weights are constructed without accessing integrals: clusters are contiguous
    segments (or user-specified), trees are balanced over cluster order, and bridges connect
    adjacent clusters via a few boundary edges. This preserves number and (optionally) Sz by
    restricting gates to same-spin wires (even/odd indices) when split_spin=True.

    Args:
        device (BaseDevice): backend device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of layers. Default: 3
        K (Optional[int], optional): number of clusters. If None, determined by S_max. Default: None
        S_max (int, optional): maximum cluster size when K is None. Default: 10
        s (int, optional): number of bridge edges per adjacent cluster pair. Default: 2
        tau (float, optional): adjacency span fraction for active cluster pairs (0..1].
            Effective span d_max = max(1, ceil(tau*(K-1))). Default: 0.1
        active_space (Optional[List[int]], optional): list of active spin-orbital wires; if None, use all.
            Default: None
        split_spin (bool, optional): restrict gates to same-spin (even-even, odd-odd) wires. Default: True
        enable_onsite (bool, optional): include on-site RZ phases per active qubit. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        K: Optional[int] = None,
        S_max: int = 10,
        s: int = 2,
        tau: float = 0.1,
        active_space: Optional[List[int]] = None,
        split_spin: bool = True,
        enable_onsite: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes via allowed getters
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.S_max: int = max(2, int(S_max))
        self.s: int = max(0, int(s))
        self.tau: float = float(max(0.0, min(1.0, tau)))
        self.split_spin: bool = bool(split_spin)
        self.enable_onsite: bool = bool(enable_onsite)

        # Active space selection (default: all wires)
        if active_space is None:
            self.active_wires: List[int] = list(range(self.n_qubits))
        else:
            filt = [int(i) for i in active_space if 0 <= int(i) < self.n_qubits]
            self.active_wires = sorted(list(dict.fromkeys(filt)))
            if len(self.active_wires) == 0:
                self.active_wires = list(range(self.n_qubits))
        self.n_active: int = len(self.active_wires)
        self._pos_in_active: Dict[int, int] = {w: i for i, w in enumerate(self.active_wires)}

        # HF reference occupation: first n_electrons are occupied
        self.n_occ_spin: int = max(0, min(self.n_electrons, self.n_qubits))

        # Build clusters
        self.clusters: List[List[int]] = self._build_clusters(K_user=K)
        self.K: int = len(self.clusters)

        # Build intra-cluster tree schedules (sublayers of disjoint edges)
        self.cluster_tree_sublayers: List[List[List[Tuple[int, int]]]] = []
        for nodes in self.clusters:
            sublayers = self._build_cluster_tree_sublayers(nodes)
            self.cluster_tree_sublayers.append(sublayers)
        self.num_tree_edges: int = sum(len(sub) for subs in self.cluster_tree_sublayers for sub in subs)

        # Build inter-cluster bridges between nearby clusters
        self.bridge_pairs: List[Tuple[int, int]] = []  # list of (a_idx, b_idx)
        self.bridge_edges: List[List[Tuple[int, int]]] = []  # per pair, selected edges
        self.bridge_matchings: List[List[List[Tuple[int, int]]]] = []  # per pair, matchings (list of sublayers)
        self._build_bridges()
        self.num_bridge_pairs: int = len(self.bridge_pairs)

        # Parameter counting per layer
        # - Intra-cluster: for each tree edge: theta_uv and lambda_uv (2 params)
        # - Bridges: per cluster pair: shared THETA_ab and LAMBDA_ab (2 params)
        # - On-site: gamma_p per active qubit (optional)
        self.n_params_per_layer: int = 2 * self.num_tree_edges + 2 * self.num_bridge_pairs
        if self.enable_onsite:
            self.n_params_per_layer += self.n_active
        self.n_params: int = self.L * self.n_params_per_layer

    # -------------------------- construction helpers --------------------------
    def _build_clusters(self, K_user: Optional[int]) -> List[List[int]]:
        clusters: List[List[int]] = []
        if self.n_active == 0:
            return clusters
        if K_user is not None:
            K = max(1, int(K_user))
        else:
            K = max(1, int(math.ceil(self.n_active / float(self.S_max))))
        # contiguous partitioning
        base = self.n_active // K
        rem = self.n_active % K
        start = 0
        for k in range(K):
            size = base + (1 if k < rem else 0)
            end = start + size
            if k == K - 1:
                end = self.n_active
            cluster_nodes = self.active_wires[start:end]
            if len(cluster_nodes) > 0:
                clusters.append(cluster_nodes)
            start = end
        return clusters

    def _tree_edges_sublayers(self, nodes: List[int]) -> List[List[Tuple[int, int]]]:
        """Build balanced tree edges for an ordered node list using array-heap parenthood,
        scheduled into disjoint matchings: two sublayers per depth (left/right children).
        """
        m = len(nodes)
        if m < 2:
            return []
        by_level_lr: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for j in range(1, m):
            parent = (j - 1) // 2
            u = nodes[parent]
            v = nodes[j]
            level = int(math.floor(math.log2(j + 1)))
            leftflag = 1 if (j % 2 == 1) else 0  # 1: left child, 0: right child
            key = (level, leftflag)
            by_level_lr.setdefault(key, []).append((u, v))
        # order by level ascending, left before right
        levels = sorted(set(l for (l, _) in by_level_lr.keys()))
        sublayers: List[List[Tuple[int, int]]] = []
        for lev in levels:
            for lf in (1, 0):
                if (lev, lf) in by_level_lr:
                    sublayers.append(by_level_lr[(lev, lf)])
        return sublayers

    def _build_cluster_tree_sublayers(self, nodes: List[int]) -> List[List[Tuple[int, int]]]:
        if not self.split_spin:
            return self._tree_edges_sublayers(nodes)
        # split by spin parity and build trees independently
        even_nodes = [w for w in nodes if (w % 2) == 0]
        odd_nodes = [w for w in nodes if (w % 2) == 1]
        subs: List[List[Tuple[int, int]]] = []
        subs += self._tree_edges_sublayers(even_nodes)
        subs += self._tree_edges_sublayers(odd_nodes)
        return subs

    def _select_bridge_edges(self, A: List[int], B: List[int], bnd: int, s_max: int) -> List[Tuple[int, int]]:
        if len(A) == 0 or len(B) == 0 or s_max <= 0:
            return []
        A_boundary = A[max(0, len(A) - bnd) : len(A)]
        B_boundary = B[0 : min(bnd, len(B))]
        cand: List[Tuple[int, int]] = []
        for p in A_boundary:
            for q in B_boundary:
                if self.split_spin and ((p % 2) != (q % 2)):
                    continue
                cand.append((p, q))
        if len(cand) == 0:
            return []
        # sort by proximity in active order (encourages local bridges)
        cand.sort(key=lambda e: abs(self._pos_in_active[e[0]] - self._pos_in_active[e[1]]))
        return cand[:s_max]

    def _build_matchings(self, edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        remaining = list(edges)
        matchings: List[List[Tuple[int, int]]] = []
        while remaining:
            used: set = set()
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

    def _build_bridges(self) -> None:
        if self.K <= 1 or self.s <= 0:
            return
        # adjacency span in cluster index difference
        d_limit = max(1, int(math.ceil(self.tau * max(1, self.K - 1))))
        bnd = max(1, self.s)
        for a in range(self.K):
            for b in range(a + 1, self.K):
                if (b - a) > d_limit:
                    continue
                edges = self._select_bridge_edges(self.clusters[a], self.clusters[b], bnd=bnd, s_max=self.s)
                if len(edges) == 0:
                    continue
                self.bridge_pairs.append((a, b))
                self.bridge_edges.append(edges)
                self.bridge_matchings.append(self._build_matchings(edges))

    # -------------------------- circuit --------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the COTNA ansatz circuit.

        Parameter order per layer:
          - Intra-cluster tree edges (traversing clusters, sublayers, edges):
              for each edge: theta_uv (XY), then after all thetas, lambda_uv (ZZ)
          - Inter-cluster pairs (in stored order):
              THETA_ab (shared XY), then LAMBDA_ab (shared ZZ) per pair
          - Optional on-site phases: gamma_p for each active wire
        """
        # Prepare HF reference |1..1 0..0|
        if self.n_qubits > 0:
            occ = [1 if i < self.n_occ_spin else 0 for i in range(self.n_qubits)]
            qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=list(range(self.n_qubits)))

        if self.n_active == 0:
            return

        idx = 0
        for _ in range(self.L):
            # Intra-cluster XY (theta parameters)
            for sublayers in self.cluster_tree_sublayers:
                for sub in sublayers:
                    for (u, v) in sub:
                        theta = params[idx]
                        idx += 1
                        qml.IsingXY(phi=-2.0 * theta, wires=(u, v))

            # Intra-cluster ZZ (lambda parameters) in the same edge order
            for sublayers in self.cluster_tree_sublayers:
                for sub in sublayers:
                    for (u, v) in sub:
                        lam = params[idx]
                        idx += 1
                        qml.IsingZZ(phi=lam, wires=(u, v))

            # Inter-cluster bridges: shared angles per cluster pair
            for pair_idx, matchings in enumerate(self.bridge_matchings):
                # XY shared angle
                TH = params[idx]
                idx += 1
                for sub in matchings:
                    for (p, q) in sub:
                        qml.IsingXY(phi=-2.0 * TH, wires=(p, q))
                # ZZ shared angle
                LA = params[idx]
                idx += 1
                for sub in matchings:
                    for (p, q) in sub:
                        qml.IsingZZ(phi=LA, wires=(p, q))

            # On-site phases
            if self.enable_onsite:
                for w in self.active_wires:
                    gamma = params[idx]
                    idx += 1
                    qml.RZ(phi=gamma, wires=w)
        # end circuit
