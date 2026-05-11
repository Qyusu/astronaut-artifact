import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Deque
from collections import deque


class CPRDAJMBCPMCZZFeatureMap(BaseFeatureMap):
    """CPR-DA-JMB-CP-MCZZ feature map (reproducible, topology-aware, multiscale ZZ).

    Deterministic linear embeddings with CRT+chirp permutation, per-layer ZZ couplings
    compiled to a chosen topology, and macro energy normalization.

    Args:
        n_qubits (int): number of qubits
        theta_max (float): global angle budget controller
        gamma (float): mixer RX angle per qubit per layer
        S_single (float): macro energy target for single-qubit banks (shared by Z and Y)
        S_ZZ (List[float] | None): macro energy targets per ZZ distance (same length as distances_zz)
        distances_zz (List[int] | None): ZZ coupling distances (ring metric, sanitized modulo n)
        topology (str): 'all_to_all', 'line', 'ring', or 'grid' for ZZ compilation
        compile_zz (bool): if True, compile long-range ZZ into nearest-neighbor CNOT chains for the given topology
        chirp_u (int): CRT+chirp parameter u (mod 16)
        chirp_v (int): CRT+chirp parameter v (mod 5)
        a_stride (int): stride a in feature index mapping f(l,q) = P[(a*q + b*l) mod 80]
        b_stride (int): stride b in feature index mapping
    """

    _M: int = 80  # PCA output dimension

    def __init__(
        self,
        n_qubits: int,
        theta_max: float = 0.6,
        gamma: float = 0.22,
        S_single: float = 1.0,
        S_ZZ: List[float] | None = None,
        distances_zz: List[int] | None = None,
        topology: str = "all_to_all",
        compile_zz: bool = False,
        chirp_u: int = 3,
        chirp_v: int = 2,
        a_stride: int = 1,
        b_stride: int = 11,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.theta_max: float = float(theta_max)
        self.gamma: float = float(gamma)
        self.S_single: float = float(S_single)
        self.S_ZZ: List[float] = S_ZZ if S_ZZ is not None else [0.5, 0.35, 0.25]
        self.distances_zz_in: List[int] = distances_zz if distances_zz is not None else [2, 8, 20]
        self.topology: str = str(topology)
        self.compile_zz: bool = bool(compile_zz)
        # permutation/assignment params
        self.chirp_u: int = int(chirp_u) % 16
        self.chirp_v: int = int(chirp_v) % 5
        self.a_stride: int = int(a_stride)
        self.b_stride: int = int(b_stride)

        # precompute fixed CRT+chirp permutation P over [0..79]
        self._P: List[int] = self._build_chirp_perm(u=self.chirp_u, v=self.chirp_v)

    # ---------------- permutation & indexing -----------------
    def _build_chirp_perm(self, u: int, v: int) -> List[int]:
        # Tile 80 features on a 16x5 grid in row-major (i in [0,15], j in [0,4])
        P = [0] * self._M
        for f in range(self._M):
            i = f % 16
            j = f // 16
            i2 = (i + u * j) % 16
            j2 = (j + v * i) % 5
            P[f] = j2 * 16 + i2
        return P

    def _feat_idx(self, l: int, q: int) -> int:
        idx = (self.a_stride * q + self.b_stride * l) % self._M
        return self._P[idx]

    def _edge_feat_idx(self, l: int, i: int, d: int) -> int:
        # small linear mixing of indices to diversify edges deterministically
        idx = (self.a_stride * i + self.b_stride * l + 3 * d) % self._M
        return self._P[idx]

    # ---------------- topology handling -----------------
    def _sanitized_distances(self) -> List[int]:
        n = self.n_qubits
        out: List[int] = []
        for d in self.distances_zz_in:
            dd = d % n
            if dd == 0:
                continue
            if dd not in out:
                out.append(dd)
        return out if out else [1] if n > 1 else []

    def _adjacency(self) -> List[List[int]]:
        n = self.n_qubits
        topo = self.topology
        adj: List[List[int]] = [[] for _ in range(n)]
        if topo == "all_to_all":
            for i in range(n):
                for j in range(n):
                    if i != j:
                        adj[i].append(j)
        elif topo == "line":
            for i in range(n - 1):
                adj[i].append(i + 1)
                adj[i + 1].append(i)
        elif topo == "ring":
            for i in range(n):
                adj[i].append((i + 1) % n)
                adj[(i + 1) % n].append(i)
        elif topo == "grid":
            # rectangular grid close to square, row-major mapping
            rows = int(np.floor(np.sqrt(n))) or 1
            cols = int(np.ceil(n / rows))
            def rc(x: int) -> Tuple[int, int]:
                return (x // cols, x % cols)
            def lin(r: int, c: int) -> int:
                return r * cols + c
            for i in range(n):
                r, c = rc(i)
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < rows and 0 <= cc < cols:
                        j = lin(rr, cc)
                        if j < n and j != i:
                            adj[i].append(j)
        else:
            # default: all_to_all
            for i in range(n):
                for j in range(n):
                    if i != j:
                        adj[i].append(j)
        return adj

    def _shortest_path(self, src: int, dst: int, adj: List[List[int]]) -> List[int]:
        if src == dst:
            return [src]
        n = len(adj)
        prev = [-1] * n
        seen = [False] * n
        q: Deque[int] = deque([src])
        seen[src] = True
        while q:
            u = q.popleft()
            # lexicographic expansion for determinism
            for v in sorted(adj[u]):
                if not seen[v]:
                    seen[v] = True
                    prev[v] = u
                    if v == dst:
                        q.clear()
                        break
                    q.append(v)
        # reconstruct path
        path = [dst]
        p = prev[dst]
        while p != -1:
            path.append(p)
            p = prev[p]
        path.reverse()
        if path[0] != src:
            # fallback to direct if disconnected (should not happen for our topologies)
            return [src, dst]
        return path

    def _apply_compiled_ZZ(self, i: int, j: int, angle: float, adj: List[List[int]]) -> int:
        """Apply e^{-i angle Z_i Z_j} using topology-aware routing.
        Returns the path length in edges used (>=1 if compiled, 1 if direct neighbor, 0 if same qubit).
        """
        if i == j:
            return 0
        # if all_to_all and not compile_zz, use native IsingZZ
        if (self.topology == "all_to_all") and (not self.compile_zz):
            qml.IsingZZ(phi=2.0 * angle, wires=[i, j])
            return 1
        # otherwise, route via shortest path and use parity-chain decomposition
        path = self._shortest_path(i, j, adj)
        m = len(path) - 1
        if m <= 1 and not self.compile_zz:
            qml.IsingZZ(phi=2.0 * angle, wires=[i, j])
            return 1
        # gather
        for t in range(m):
            qml.CNOT(wires=[path[t], path[t + 1]])
        # local phase
        qml.RZ(phi=2.0 * angle, wires=path[-1])
        # uncompute
        for t in range(m - 1, -1, -1):
            qml.CNOT(wires=[path[t], path[t + 1]])
        return max(1, m)

    # ---------------- circuit -----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        wires = list(range(n))
        x = np.asarray(x)
        assert x.shape[0] == self._M, "Input x must have 80 features"
        x_c = x - 0.5

        # number of layers
        L0 = int(np.ceil(self._M / max(1, n)))

        # distances and budgets
        distances = self._sanitized_distances()
        K = len(distances)

        # base per-term coefficients (||row||_1 = 1 for our one-hot rows)
        base_alpha = self.theta_max / np.pi
        base_beta = self.theta_max / (np.pi * np.sqrt(max(1, K)))

        # macro normalization
        # single-qubit: both Z and Y share the same eta_single
        E_single = L0 * n * (base_alpha ** 2)
        eta_single = np.sqrt(self.S_single / max(E_single, 1e-12))

        # two-qubit per-distance normalizers
        S_ZZ_vec = (self.S_ZZ + [0.0] * K)[:K]
        eta_ZZ = []
        for k_idx in range(K):
            E_zz_k = L0 * n * (base_beta ** 2)
            eta_ZZ.append(np.sqrt(S_ZZ_vec[k_idx] / max(E_zz_k, 1e-12)))

        # precompute adjacency for compilation if needed
        adj = self._adjacency()

        # entry Hadamards
        for q in wires:
            qml.Hadamard(wires=q)

        # layers
        for l in range(L0):
            # data-driven multiscale ZZ couplings
            if n > 1 and K > 0:
                for k_idx, d in enumerate(distances):
                    beta_k = eta_ZZ[k_idx] * base_beta
                    for i in range(n):
                        j = (i + d) % n
                        f_e = self._edge_feat_idx(l=l, i=i, d=d)
                        # optional path-aware attenuation: divide by sqrt(path length)
                        if self.compile_zz or (self.topology != "all_to_all"):
                            # find path length without actually emitting gates here
                            path = self._shortest_path(i, j, adj)
                            plen = max(1, len(path) - 1)
                            beta_eff = beta_k / np.sqrt(plen)
                            vartheta = 2.0 * np.pi * beta_eff * float(x_c[f_e])
                            self._apply_compiled_ZZ(i=i, j=j, angle=vartheta, adj=adj)
                        else:
                            vartheta = 2.0 * np.pi * beta_k * float(x_c[f_e])
                            qml.IsingZZ(phi=2.0 * vartheta, wires=[i, j])

            # single-qubit linear embeddings (RZ then RY), followed by RX mixer
            for q in wires:
                f_q = self._feat_idx(l=l, q=q)
                alpha_eff = eta_single * base_alpha
                theta_z = 2.0 * np.pi * alpha_eff * float(x_c[f_q])
                theta_y = 2.0 * np.pi * alpha_eff * float(x_c[f_q])
                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)
            for q in wires:
                qml.RX(phi=self.gamma, wires=q)

        # exit Hadamards
        for q in wires:
            qml.Hadamard(wires=q)
