from typing import cast, Dict, List, Optional, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class OVSeededKHybridSXLite(BaseVQEAnsatz):
    """OV-Seeded kHybrid + SX-Lite ansatz.

    Number-preserving, Sz-preserving, and qubit-count independent implementation.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian
        mapping: informational tag ('bk' or 'jw'). Defaults to 'bk'.
        flo_s: number of virtuals per occupied for FLO screening; default min(3, ceil(log2 M)).
        degree_cap_flo: per-occupied degree cap for FLO edges. Default 3.
        degree_cap_main: per-orbital degree cap for main XY edges. Default 3.
        degree_cap_pair: per-orbital cap for early pair hopping edges. Default 1.
        k_clusters: max number of delocalizer clusters. Default 3.
        use_tail: enable minimal tail layers (pair-density Jastrow and tiny exchange). Default False.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "bk",
        flo_s: Optional[int] = None,
        degree_cap_flo: int = 3,
        degree_cap_main: int = 3,
        degree_cap_pair: int = 1,
        k_clusters: int = 3,
        use_tail: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.M: int = max(0, self.n_qubits // 2)

        # Electrons (active -> total fallback)
        e_active: Optional[int] = None
        try:
            e_active = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                e_active = int(self.hamiltonian.get_electrons())
            except Exception:
                e_active = min(self.n_qubits, 2 * self.M)
        self.n_elec: int = max(0, min(int(e_active), self.n_qubits))

        # Hyperparameters
        self.mapping: str = mapping.lower() if mapping.lower() in ("bk", "jw") else "bk"
        self.degree_cap_flo: int = max(1, int(degree_cap_flo))
        self.degree_cap_main: int = max(1, int(degree_cap_main))
        self.degree_cap_pair: int = max(1, int(degree_cap_pair))
        self.k_clusters: int = max(1, int(k_clusters))
        self.use_tail: bool = bool(use_tail)

        default_s = max(1, min(3, int(math.ceil(math.log2(self.M))) if self.M > 1 else 1))
        self.flo_s: int = int(default_s if flo_s is None else max(1, min(int(flo_s), max(1, self.M))))

        # HF state (1α,1β,...,Mα,Mβ)
        self.hf_state = self._build_hf_state()

        # Occ/vir partitions by electron count
        self.occ_pairs = min(self.M, self.n_elec // 2)
        self.occ_full: List[int] = list(range(self.occ_pairs))
        self.vir_full: List[int] = list(range(self.occ_pairs, self.M))

        # Connectivity construction
        self.edges_flo: List[Tuple[int, int]] = self._build_flo_edges()
        self.match_A, self.match_B = self._build_seed_matchings()
        self.edges_xy1: List[Tuple[int, int]] = self._build_main_xy_edges()
        self.edges_xy2: List[Tuple[int, int]] = list(self.edges_xy1)
        self.edges_pair_early: List[Tuple[int, int]] = self._build_pair_edges_early()

        # SX micro-layer uses distance bins (1,2) over main-graph footprint
        self.dist_bins_sx: List[int] = [1, 2] if self.M >= 3 else [1]

        # Clusters for hybrid delocalizer
        self.clusters: List[List[int]] = self._build_clusters()
        self.small_clusters: List[List[int]] = [c for c in self.clusters if len(c) < 4]

        # Inter-cluster connectors (two bins)
        self.connectors_len1, self.connectors_len2 = self._build_intercluster_connectors()

        # NN booster coloring
        self.nn_color0, self.nn_color1 = self._build_nn_edges()

        # Distance bins for k-hybrid and pair layers
        self.dist_bins_global: List[int] = [1, 2] if self.M >= 3 else [1]
        self.dist_bins_early: List[int] = [1]
        self.dist_bins_late: List[int] = list(self.dist_bins_global)

        # Parameter bookkeeping
        n_flo = len(self.edges_flo)                  # per FLO edge
        n_seed = 2                                   # lambda_A, lambda_B
        n_xy1 = len(self.edges_xy1)                  # per XY(1) edge
        n_sx = len(self.dist_bins_sx)                # distance-binned SX
        n_xy2 = len(self.edges_xy2)                  # per XY(2) edge
        n_kappa = len(self.dist_bins_global)         # k-XY bins
        n_eta_k = len(self.dist_bins_global)         # k-pair bins
        n_gamma_boundary = len(self.dist_bins_global)
        n_gamma_small = 2 * len(self.small_clusters) # two distances per small cluster
        n_xc = 2                                     # connectors (two bins)
        n_nn = 1                                     # NN booster shared
        n_tail = 2 if self.use_tail else 0           # chi, xi1
        n_pair_early = len(self.dist_bins_early)     # early pair
        n_pair_late = len(self.dist_bins_late)       # late pair

        self.slices: Dict[str, Tuple[int, int]] = {}
        idx = 0
        def take(name: str, count: int) -> None:
            nonlocal idx
            self.slices[name] = (idx, count)
            idx += count

        take("flo", n_flo)
        take("seed", n_seed)
        take("xy1", n_xy1)
        take("sx", n_sx)
        take("xy2", n_xy2)
        take("kappa", n_kappa)
        take("eta_k", n_eta_k)
        take("gamma_boundary", n_gamma_boundary)
        take("gamma_small", n_gamma_small)
        take("xc", n_xc)
        take("nn", n_nn)
        if self.use_tail:
            take("tail", n_tail)
        take("pair_early", n_pair_early)
        take("pair_late", n_pair_late)

        self.n_params = idx

    # -----------------------------
    # Helpers
    # -----------------------------
    def _build_hf_state(self) -> qml.numpy.ndarray:
        state = np.zeros(self.n_qubits, dtype=int)
        e = int(self.n_elec)
        pairs = min(self.M, e // 2)
        for p in range(pairs):
            state[2 * p] = 1
            state[2 * p + 1] = 1
        if e % 2 == 1 and pairs < self.M:
            state[2 * pairs] = 1
        return qml.numpy.array(state, dtype=int)

    def _build_flo_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.M <= 1 or len(self.vir_full) == 0 or len(self.occ_full) == 0:
            return edges
        for i in self.occ_full:
            added = 0
            for off in range(1, self.M + 1):
                a = i + off
                if a in self.vir_full:
                    edges.append((i, a))
                    added += 1
                    if added >= min(self.flo_s, self.degree_cap_flo):
                        break
        if len(edges) == 0 and len(self.occ_full) > 0 and len(self.vir_full) > 0:
            edges.append((self.occ_full[0], self.vir_full[0]))
        return list(dict.fromkeys(edges))

    def _build_seed_matchings(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        A: List[Tuple[int, int]] = []
        B: List[Tuple[int, int]] = []
        if len(self.occ_full) == 0 or len(self.vir_full) == 0:
            return A, B
        # weights by proximity
        weighted: List[Tuple[float, Tuple[int, int]]] = []
        for i in self.occ_full:
            for a in self.vir_full:
                w = 1.0 / (1.0 + abs(a - i))
                weighted.append((w, (i, a)))
        weighted.sort(key=lambda x: (-x[0], x[1][0], x[1][1]))
        used_i, used_a = set(), set()
        for _, (i, a) in weighted:
            if i in used_i or a in used_a:
                continue
            A.append((i, a))
            used_i.add(i)
            used_a.add(a)
        used_i_B, used_a_B = set(used_i), set(used_a)
        for _, (i, a) in weighted:
            if i in used_i_B or a in used_a_B:
                continue
            B.append((i, a))
            used_i_B.add(i)
            used_a_B.add(a)
        if len(A) == 0 and len(weighted) > 0:
            A.append(weighted[0][1])
        if len(B) == 0:
            for _, pair in weighted:
                if pair not in A:
                    B.append(pair)
                    break
        return A, B

    def _build_main_xy_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.M <= 1:
            return edges
        deg: Dict[int, int] = {p: 0 for p in range(self.M)}
        for i in self.occ_full:
            for off in range(1, self.M + 1):
                a = i + off
                if a in self.vir_full and deg[i] < self.degree_cap_main and deg[a] < self.degree_cap_main:
                    edges.append((i, a))
                    deg[i] += 1
                    deg[a] += 1
                if deg[i] >= self.degree_cap_main:
                    break
        if len(edges) < 2:
            for p in range(self.M - 1):
                if deg[p] < self.degree_cap_main and deg[p + 1] < self.degree_cap_main:
                    edges.append((p, p + 1))
                    deg[p] += 1
                    deg[p + 1] += 1
                if len(edges) >= 2:
                    break
        dedup = list(dict.fromkeys(tuple(sorted(e)) for e in edges))
        return [(a, b) for (a, b) in dedup]

    def _build_pair_edges_early(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.M <= 1:
            return edges
        deg: Dict[int, int] = {p: 0 for p in range(self.M)}
        for (p, q) in self.edges_xy1:
            if abs(q - p) == 1:
                if deg[p] < self.degree_cap_pair and deg[q] < self.degree_cap_pair:
                    edges.append((p, q))
                    deg[p] += 1
                    deg[q] += 1
        return list(dict.fromkeys(tuple(sorted(e)) for e in edges))

    def _build_clusters(self) -> List[List[int]]:
        if self.M == 0:
            return []
        K = min(self.k_clusters, max(1, self.M))
        base = self.M // K
        rem = self.M % K
        clusters: List[List[int]] = []
        start = 0
        for k in range(K):
            size = base + (1 if k < rem else 0)
            if size > 0:
                clusters.append(list(range(start, start + size)))
                start += size
        return clusters

    def _build_intercluster_connectors(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        if len(self.clusters) <= 1:
            return [], []
        medoids = [c[len(c) // 2] for c in self.clusters]
        len1: List[Tuple[int, int]] = []
        len2: List[Tuple[int, int]] = []
        for i in range(len(medoids) - 1):
            len1.append((medoids[i], medoids[i + 1]))
        for i in range(len(medoids) - 2):
            len2.append((medoids[i], medoids[i + 2]))
        return len1[: max(1, min(2, len(len1)))], len2[: max(0, min(2, len(len2)))]

    def _build_nn_edges(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        color0: List[Tuple[int, int]] = []
        color1: List[Tuple[int, int]] = []
        for p in range(0, self.M - 1, 2):
            color0.append((p, p + 1))
        for p in range(1, self.M - 1, 2):
            color1.append((p, p + 1))
        return color0, color1

    @staticmethod
    def _w_alpha(p: int) -> int:
        return 2 * p

    @staticmethod
    def _w_beta(p: int) -> int:
        return 2 * p + 1

    @staticmethod
    def _parity_path(w0: int, w1: int) -> List[int]:
        a, b = (w0, w1) if w0 <= w1 else (w1, w0)
        return list(range(a, b + 1))

    # -----------------------------
    # Circuit
    # -----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV-Seeded kHybrid + SX-Lite ansatz circuit.

        Args:
            params (qml.numpy.ndarray): optimization parameters of length n_params.
        """
        # HF reference
        qml.BasisState(state=self.hf_state, wires=list(range(self.n_qubits)))

        def block(name: str) -> qml.numpy.ndarray:
            s, c = self.slices[name]
            return params[s : s + c]

        # 1) U_FLO
        flo = block("flo")
        for idx, (i, a) in enumerate(self.edges_flo):
            theta = flo[idx]
            w_a = self._parity_path(self._w_alpha(i), self._w_alpha(a))
            qml.FermionicSingleExcitation(weight=theta, wires=w_a)
            w_b = self._parity_path(self._w_beta(i), self._w_beta(a))
            qml.FermionicSingleExcitation(weight=theta, wires=w_b)

        # 2-3) Seeds A and B (shared angles)
        if self.slices["seed"][1] >= 2:
            lamA, lamB = block("seed")
        else:
            tmp = block("seed")
            lamA = tmp[0] if len(tmp) > 0 else 0.0
            lamB = lamA
        for (i, a) in self.match_A:
            w_a = self._parity_path(self._w_alpha(i), self._w_alpha(a))
            qml.FermionicSingleExcitation(weight=lamA, wires=w_a)
            w_b = self._parity_path(self._w_beta(i), self._w_beta(a))
            qml.FermionicSingleExcitation(weight=lamA, wires=w_b)
        for (i, a) in self.match_B:
            w_a = self._parity_path(self._w_alpha(i), self._w_alpha(a))
            qml.FermionicSingleExcitation(weight=lamB, wires=w_a)
            w_b = self._parity_path(self._w_beta(i), self._w_beta(a))
            qml.FermionicSingleExcitation(weight=lamB, wires=w_b)

        # 4) U_XY^(1) per-edge angles
        xy1 = block("xy1")
        for idx, (p, q) in enumerate(self.edges_xy1):
            phi = xy1[idx]
            w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
            qml.FermionicSingleExcitation(weight=phi, wires=w_a)
            w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
            qml.FermionicSingleExcitation(weight=phi, wires=w_b)

        # 5) U_SX (Lite): distance-binned shared angles over O* distances
        sx = block("sx")
        for b_idx, d in enumerate(self.dist_bins_sx):
            if d >= self.M:
                continue
            zeta = sx[b_idx]
            # apply tied-spin Givens on distance-d pairs in O* footprint
            # same-spin channels serve as SX-lite surrogate while preserving N and Sz
            for p in range(self.M - d):
                q = p + d
                w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                qml.FermionicSingleExcitation(weight=zeta, wires=w_a)
                w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                qml.FermionicSingleExcitation(weight=zeta, wires=w_b)

        # 6) U_XY^(2)
        xy2 = block("xy2")
        for idx, (p, q) in enumerate(self.edges_xy2):
            phi = xy2[idx]
            w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
            qml.FermionicSingleExcitation(weight=phi, wires=w_a)
            w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
            qml.FermionicSingleExcitation(weight=phi, wires=w_b)

        # 7) U_k^Hybrid (real-space circulant surrogate with shared |k| bins)
        kappa = block("kappa")
        eta_k = block("eta_k")
        # Large clusters (>=4): shared per distance
        for c in self.clusters:
            if len(c) >= 4:
                for d_idx, d in enumerate(self.dist_bins_global):
                    if d >= len(c):
                        continue
                    # k-XY (tied-spin Givens)
                    for i in range(len(c) - d):
                        p = c[i]
                        q = c[i + d]
                        phi = kappa[d_idx]
                        w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                        qml.FermionicSingleExcitation(weight=phi, wires=w_a)
                        w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                        qml.FermionicSingleExcitation(weight=phi, wires=w_b)
                    # k-pair (singlet pair hopping)
                    eta_val = eta_k[d_idx]
                    for i in range(len(c) - d):
                        p = c[i]
                        q = c[i + d]
                        w1 = self._parity_path(self._w_beta(p), self._w_alpha(p))
                        w2 = self._parity_path(self._w_beta(q), self._w_alpha(q))
                        qml.FermionicDoubleExcitation(weight=eta_val, wires1=w1, wires2=w2)
        # Small clusters: local circulant with two angles provided in gamma_small
        gamma_small = block("gamma_small") if self.slices.get("gamma_small", (0, 0))[1] > 0 else qml.numpy.array([])
        gidx = 0
        for c in self.clusters:
            if 2 <= len(c) < 4:
                for d in self.dist_bins_global:
                    if gidx >= len(gamma_small):
                        break
                    phi = gamma_small[gidx]
                    gidx += 1
                    if d >= len(c):
                        continue
                    for i in range(len(c) - d):
                        p = c[i]
                        q = c[i + d]
                        w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                        qml.FermionicSingleExcitation(weight=phi, wires=w_a)
                        w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                        qml.FermionicSingleExcitation(weight=phi, wires=w_b)
        # Boundary circulant for distances 1,2
        gamma_boundary = block("gamma_boundary")
        for d_idx, d in enumerate(self.dist_bins_global):
            if d >= self.M:
                continue
            phi = gamma_boundary[d_idx]
            for p in range(self.M - d):
                q = p + d
                w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                qml.FermionicSingleExcitation(weight=phi, wires=w_a)
                w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                qml.FermionicSingleExcitation(weight=phi, wires=w_b)

        # 8) U_XY^xc (connectors)
        xc = block("xc")
        if len(xc) >= 1:
            lam1 = xc[0]
            for (p, q) in self.connectors_len1:
                w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                qml.FermionicSingleExcitation(weight=lam1, wires=w_a)
                w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                qml.FermionicSingleExcitation(weight=lam1, wires=w_b)
        if len(xc) >= 2:
            lam2 = xc[1]
            for (p, q) in self.connectors_len2:
                w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                qml.FermionicSingleExcitation(weight=lam2, wires=w_a)
                w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                qml.FermionicSingleExcitation(weight=lam2, wires=w_b)

        # 9) U_XY^NN (two-color booster)
        lam_nn = block("nn")[0]
        for (p, q) in self.nn_color0:
            w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
            qml.FermionicSingleExcitation(weight=lam_nn, wires=w_a)
            w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
            qml.FermionicSingleExcitation(weight=lam_nn, wires=w_b)
        for (p, q) in self.nn_color1:
            w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
            qml.FermionicSingleExcitation(weight=lam_nn, wires=w_a)
            w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
            qml.FermionicSingleExcitation(weight=lam_nn, wires=w_b)

        # 10) Minimal tails (hard-gated; default off)
        if self.use_tail and self.slices.get("tail", (0, 0))[1] == 2:
            chi, xi1 = block("tail")
            # Tiny exchange set: first connector(s) if any, else first NN pair per color
            ex_pairs = ([] if len(self.connectors_len1) == 0 else self.connectors_len1[:1])
            if len(ex_pairs) == 0:
                ex_pairs = self.nn_color0[:1] + self.nn_color1[:1]
            for (p, q) in ex_pairs:
                w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                qml.FermionicSingleExcitation(weight=chi, wires=w_a)
                w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                qml.FermionicSingleExcitation(weight=chi, wires=w_b)
            # Pair-density Jastrow (d=1): ZZ across nearest neighbors with xi1/2
            for p in range(self.M - 1):
                q = p + 1
                phi = xi1 / 2.0
                qml.IsingZZ(phi=phi, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.IsingZZ(phi=phi, wires=[self._w_alpha(p), self._w_beta(q)])
                qml.IsingZZ(phi=phi, wires=[self._w_beta(p), self._w_alpha(q)])
                qml.IsingZZ(phi=phi, wires=[self._w_beta(p), self._w_beta(q)])

        # 11) U_pair^(1) early (distance=1 bin)
        pair1 = block("pair_early")
        if len(pair1) > 0 and len(self.edges_pair_early) > 0:
            eta1 = pair1[0]
            for (p, q) in self.edges_pair_early:
                w1 = self._parity_path(self._w_beta(p), self._w_alpha(p))
                w2 = self._parity_path(self._w_beta(q), self._w_alpha(q))
                qml.FermionicDoubleExcitation(weight=eta1, wires1=w1, wires2=w2)

        # 12) U_pair^(2) late over all bins
        pair2 = block("pair_late")
        for d_idx, d in enumerate(self.dist_bins_late):
            if d >= self.M:
                continue
            eta2 = pair2[d_idx]
            for p in range(self.M - d):
                q = p + d
                w1 = self._parity_path(self._w_beta(p), self._w_alpha(p))
                w2 = self._parity_path(self._w_beta(q), self._w_alpha(q))
                qml.FermionicDoubleExcitation(weight=eta2, wires1=w1, wires2=w2)
