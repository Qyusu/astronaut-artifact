import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class IPR_NEP_BiC_DxS_ZZFeatureMap(BaseFeatureMap):
    """I-PR-NEP-BiC-D×S-ZZ feature map (canonical schedule, flow-packed supports).

    Args:
        n_qubits (int): number of qubits
        depth_factor (int, optional): repeats of the canonical depth L0=ceil(F/n_qubits). Defaults to 1.
        theta_max (float, optional): max rotation budget used in per-parameter caps. Defaults to 0.6.
        k_support (int, optional): nonzero entries per ZZ support vector (per edge, per layer). Defaults to 4.
        epsilon (float, optional): jitter level for r-vectors. Defaults to 2**-12.
        alpha_Q (float, optional): absolute cap for all coefficients. Defaults to 0.5.
        chi (float, optional): RX pre/post angle for constant conjugated ZZ scaffolding. Defaults to 0.35.
        phi_pre (float, optional): internal ZZ phase within RX sandwich (fixed scaffold). Defaults to 0.12.
        seed (int, optional): RNG seed for deterministic tie-breaking. Defaults to 23.

    Notes:
        - F is fixed to 80 (MNIST PCA-80). The implementation is dynamic in n_qubits.
        - No measurements are applied. This class only prepares a unitary feature map circuit.
    """

    def __init__(
        self,
        n_qubits: int,
        depth_factor: int = 1,
        theta_max: float = 0.6,
        k_support: int = 4,
        epsilon: float = 2 ** -12,
        alpha_Q: float = 0.5,
        chi: float = 0.35,
        phi_pre: float = 0.12,
        seed: int = 23,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.theta_max: float = float(theta_max)
        self.k_support: int = int(max(1, k_support))
        self.epsilon: float = float(epsilon)
        self.alpha_Q: float = float(alpha_Q)
        self.chi: float = float(chi)
        self.phi_pre: float = float(phi_pre)
        self.seed: int = int(seed)

        # constants / derived
        self.F: int = 80
        self._rng = np.random.RandomState(self.seed)

        # canonical depth
        L0 = int(np.ceil(self.F / max(1, self.n_qubits)))
        self.L: int = max(1, int(depth_factor) * L0)

        # canonical cyclic mapping from (layer, qubit) -> feature index
        # j_c(l,q) = ((l*n + q) mod F)
        self._feat_map = np.fromfunction(
            lambda l, q: ((l * self.n_qubits + q) % self.F),
            (self.L, self.n_qubits),
            dtype=int,
        ).astype(int)

        # build r-vectors (one-hot + jitter), channels Z and Y identical supports
        self.rZ: np.ndarray = np.zeros((self.L, self.n_qubits, self.F), dtype=float)
        self.rY: np.ndarray = np.zeros((self.L, self.n_qubits, self.F), dtype=float)
        for l in range(self.L):
            for q in range(self.n_qubits):
                j = int(self._feat_map[l, q])
                v = np.zeros(self.F, dtype=float)
                v[j] = 1.0
                # zero-mean jitter for numerical tie-breaking
                jitter = self.epsilon * self._rng.choice([-1.0, 1.0], size=self.F)
                self.rZ[l, q] = v + jitter
                self.rY[l, q] = v + jitter

        # per-slot caps and Box∩L2 projection with global scaling
        self.alphaZ: np.ndarray = self._compute_alpha(self.rZ)
        self.alphaY: np.ndarray = self._compute_alpha(self.rY)

        # canonical commuting matchings per layer (cyclic) on available wires
        self.layer_pairs: List[List[Tuple[int, int]]] = self._build_layer_pairs()

        # per-layer flow-packed supports h (disjoint within layer) and beta coefficients
        self.h_per_layer: List[List[np.ndarray]]
        self.beta_per_layer: List[np.ndarray]
        self.h_per_layer, self.beta_per_layer = self._build_zz_supports_and_betas()

    # -------------------------- helpers: coefficients -------------------------- #
    def _compute_alpha(self, r: np.ndarray) -> np.ndarray:
        # r shape: (L, n, F). Return alpha (L, n) nonnegative.
        hat_alpha = np.zeros((self.L, self.n_qubits), dtype=float)
        for l in range(self.L):
            for q in range(self.n_qubits):
                l1 = float(np.sum(np.abs(r[l, q])))
                cap = 0.0 if l1 == 0.0 else min(self.theta_max / (np.pi * l1), self.alpha_Q)
                hat_alpha[l, q] = max(0.0, cap)
        # per-layer L2 projection to radius R_layer = sqrt(n)
        R_layer = float(np.sqrt(max(1, self.n_qubits)))
        proj = np.zeros_like(hat_alpha)
        total_sq = 0.0
        for l in range(self.L):
            u = hat_alpha[l].copy()
            nrm = float(np.linalg.norm(u))
            if nrm > R_layer and nrm > 0.0:
                u *= (R_layer / nrm)
            proj[l] = u
            total_sq += float(np.dot(u, u))
        # global scaling η to meet Σ||alpha_l||^2 ≤ n*L deterministically
        target = float(self.n_qubits * self.L)
        eta = 1.0 if total_sq <= 0.0 else min(1.0, float(np.sqrt(target / total_sq)))
        return proj * eta

    # ----------------------------- helpers: pairs ------------------------------ #
    def _build_layer_pairs(self) -> List[List[Tuple[int, int]]]:
        pairs_per_layer: List[List[Tuple[int, int]]] = []
        if self.n_qubits < 2:
            return [[] for _ in range(self.L)]
        # even subset for perfect matching
        n_match = self.n_qubits if self.n_qubits % 2 == 0 else self.n_qubits - 1
        base_idx = list(range(n_match))
        for l in range(self.L):
            rot = l % n_match
            perm = base_idx[rot:] + base_idx[:rot]
            layer_pairs: List[Tuple[int, int]] = []
            for i in range(0, n_match, 2):
                a = perm[i]
                b = perm[i + 1]
                layer_pairs.append((a, b))
            pairs_per_layer.append(layer_pairs)
        return pairs_per_layer

    # ----------------------- helpers: flow-packed supports --------------------- #
    def _edmonds_karp(self, cap: np.ndarray, adj: List[List[int]], s: int, t: int) -> Tuple[float, np.ndarray]:
        # Simple Edmonds-Karp for small bipartite graphs
        n = cap.shape[0]
        flow = np.zeros_like(cap)
        maxflow = 0.0
        while True:
            parent = [-1] * n
            parent[s] = s
            q = [s]
            while q and parent[t] == -1:
                u = q.pop(0)
                for v in adj[u]:
                    residual = cap[u, v] - flow[u, v]
                    if residual > 1e-12 and parent[v] == -1:
                        parent[v] = u
                        q.append(v)
                        if v == t:
                            break
            if parent[t] == -1:
                break
            # bottleneck
            v = t
            bottleneck = float('inf')
            while v != s:
                u = parent[v]
                bottleneck = min(bottleneck, cap[u, v] - flow[u, v])
                v = u
            # augment
            v = t
            while v != s:
                u = parent[v]
                flow[u, v] += bottleneck
                flow[v, u] -= bottleneck
                v = u
            maxflow += bottleneck
        return maxflow, flow

    def _solve_layer_flow(self, E_l: int, k: int) -> List[List[int]]:
        # Build bipartite network: source->coords (F), coords->edges (E_l), edges->sink
        # Node indexing: s=0, coords: [1..F], edges: [F+1..F+E_l], t=F+E_l+1
        F = self.F
        s = 0
        t = F + E_l + 1
        n_nodes = t + 1
        cap = np.zeros((n_nodes, n_nodes), dtype=float)
        adj: List[List[int]] = [[] for _ in range(n_nodes)]

        def add_edge(u: int, v: int, c: float) -> None:
            cap[u, v] = c
            adj[u].append(v)
            adj[v].append(u)

        for cj in range(1, F + 1):
            add_edge(s, cj, 1.0)
        for e_idx in range(E_l):
            v = F + 1 + e_idx
            add_edge(v, t, float(k))
        # allow all coordinates for all edges (admissible set = full)
        for cj in range(1, F + 1):
            for e_idx in range(E_l):
                v = F + 1 + e_idx
                add_edge(cj, v, 1.0)

        maxflow, flow = self._edmonds_karp(cap, adj, s, t)
        needed = float(E_l * k)
        if maxflow + 1e-9 < needed:
            return []  # infeasible
        # extract assignments: if flow[cj, edge]>0 then coordinate assigned to that edge
        assigns: List[List[int]] = [[] for _ in range(E_l)]
        for e_idx in range(E_l):
            v = F + 1 + e_idx
            for cj in range(1, F + 1):
                if flow[cj, v] > 0.5:  # integral flows
                    assigns[e_idx].append(cj - 1)
        # ensure each edge has exactly k entries
        for e_idx in range(E_l):
            if len(assigns[e_idx]) != k:
                # deterministic trimming/padding (should not happen due to integral flow)
                assigns[e_idx] = assigns[e_idx][:k]
        return assigns

    def _build_zz_supports_and_betas(self) -> Tuple[List[List[np.ndarray]], List[np.ndarray]]:
        h_layers: List[List[np.ndarray]] = []
        beta_layers: List[np.ndarray] = []
        if self.n_qubits < 2:
            return [[] for _ in range(self.L)], [np.zeros(0)] * self.L

        for l in range(self.L):
            pairs = self.layer_pairs[l]
            E_l = len(pairs)
            # try flow with current k; if infeasible, reduce k until feasible
            k = int(self.k_support)
            assigns: List[List[int]] = []
            while k > 0:
                assigns = self._solve_layer_flow(E_l=E_l, k=k)
                if assigns:
                    break
                k -= 1
            if not assigns:
                # fallback: each edge picks empty support
                layer_h = [np.zeros(self.F, dtype=float) for _ in range(E_l)]
                h_layers.append(layer_h)
                beta_layers.append(np.zeros(E_l, dtype=float))
                continue
            # build h vectors with alternating signs for balance
            layer_h: List[np.ndarray] = []
            for e_idx in range(E_l):
                idxs = assigns[e_idx]
                signs = [1 if (i % 2 == 0) else -1 for i in range(len(idxs))]
                v = np.zeros(self.F, dtype=float)
                for t, sgn in zip(idxs, signs):
                    v[t] = float(sgn)
                if len(idxs) > 0:
                    v /= np.sqrt(float(len(idxs)))
                layer_h.append(v)
            # beta caps per edge
            b_cap = min(self.theta_max / (np.pi * np.sqrt(max(1, k))), self.alpha_Q)
            beta = np.full(E_l, b_cap, dtype=float)
            # layer-wise L2 projection to radius sqrt(E_l)
            nrm = float(np.linalg.norm(beta))
            R = float(np.sqrt(max(1, E_l)))
            if nrm > R and nrm > 0.0:
                beta *= (R / nrm)
            h_layers.append(layer_h)
            beta_layers.append(beta)
        return h_layers, beta_layers

    # ------------------------------- main circuit ------------------------------ #
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.F:
            raise ValueError(f"Expected x shape ({self.F},), got {x.shape}.")
        x_prime = x - 0.5

        # Canonical layered schedule with commuting matchings
        for l in range(self.L):
            pairs = self.layer_pairs[l]

            # Pre-conjugated constant ZZ scaffold (RX sandwich)
            for (a, b) in pairs:
                qml.RX(phi=self.chi, wires=a)
                qml.RX(phi=self.chi, wires=b)
                qml.IsingZZ(phi=2.0 * self.phi_pre, wires=[a, b])
                qml.RX(phi=-self.chi, wires=a)
                qml.RX(phi=-self.chi, wires=b)

            # Single-qubit data encoders (Z then Y)
            for q in range(self.n_qubits):
                aZ = self.alphaZ[l, q]
                if aZ != 0.0:
                    rz = 2.0 * np.pi * aZ * float(np.dot(self.rZ[l, q], x_prime))
                    if rz != 0.0:
                        qml.RZ(phi=rz, wires=q)
                aY = self.alphaY[l, q]
                if aY != 0.0:
                    ry = 2.0 * np.pi * aY * float(np.dot(self.rY[l, q], x_prime))
                    if ry != 0.0:
                        qml.RY(phi=ry, wires=q)

            # Data-dependent ZZ encoders on commuting pairs
            beta = self.beta_per_layer[l]
            h_list = self.h_per_layer[l]
            for e_idx, (a, b) in enumerate(pairs):
                h = h_list[e_idx]
                bval = float(beta[e_idx]) if e_idx < beta.shape[0] else 0.0
                arg = 2.0 * np.pi * bval * float(np.dot(h, x_prime))
                if arg != 0.0:
                    qml.IsingZZ(phi=2.0 * arg, wires=[a, b])
