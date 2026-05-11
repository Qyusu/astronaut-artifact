import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class IYZECMCFeatureMap(BaseFeatureMap):
    """IYZ-ECMC feature map (final) with numeric calibration, normalization, and depth tradeoffs.

    - Dense, orthonormal DCT rows for single-qubit encodings (unit L2 rows).
    - Sparse unit-L2 edge features for ZZ data gates.
    - Deterministic cap selection: alpha = min(alpha_det(L1 cap), alpha_prob(delta)).
    - Macrocycle depth L chosen by depth/color rule and normalized to preserve total alpha^2.
    - Deterministic chord scheduling + micro-shuffle and small fixed ZZ entangler per layer.
    """

    def __init__(
        self,
        n_qubits: int,
        delta_prob: float = 1e-3,
        k_edge_features: int = 20,
        L_cap: int = 64,
        seed: int = 2025,
    ) -> None:
        """Initialize the IYZ-ECMC feature map.

        Args:
            n_qubits (int): number of qubits.
            delta_prob (float, optional): failure prob for Hoeffding cap. Defaults to 1e-3.
            k_edge_features (int, optional): nonzeros per ZZ edge feature (unit-L2). Defaults to 20.
            L_cap (int, optional): hard cap on macrocycle depth. Defaults to 64.
            seed (int, optional): deterministic seed for scheduling. Defaults to 2025.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.dim: int = 80
        self.delta_prob: float = float(delta_prob)
        self.k_edge_features: int = max(1, int(k_edge_features))
        self.L_cap: int = max(2, int(L_cap))
        self.seed: int = int(seed)

        # Precompute dense orthonormal basis (DCT-II, unit L2 rows)
        self.W_dense: np.ndarray = self._dct2_matrix(self.dim)

        # Choose chord set S and build macrocycle schedule
        self.S: List[int] = self._default_chords(self.n_qubits)
        self.L0: int = int(math.ceil(self.dim / max(1, self.n_qubits)))  # base half-cycle count
        self.base_layers: int = max(2, 2 * self.L0)
        self.C_colors: int = self._color_count(self.n_qubits, self.S)
        self.L: int = min(max(self.base_layers, self.C_colors), self.L_cap)

        # Deterministic permutation of chord steps to micro-shuffle across layers
        self.steps_by_layer: List[int] = self._permute_steps_over_layers(self.S, self.L)
        self.offsets_by_layer: List[int] = [(l * 3 + 1) % max(1, self.n_qubits) for l in range(self.L)]

        # Build per-layer matchings (edge lists) and per-edge feature vectors h_e (unit-L2, sparse)
        self.layer_edges: List[List[Tuple[int, int]]] = [
            self._matching(step=self.steps_by_layer[l], offset=self.offsets_by_layer[l]) for l in range(self.L)
        ]
        self.h_layers: List[np.ndarray] = [
            self._build_edge_features(layer=l, n_edges=len(self.layer_edges[l]), k=self.k_edge_features)
            for l in range(self.L)
        ]

        # Calibrate per-channel caps.
        # Dense rows are unit L2; compute per-layer L1 maxima for odd/even layers.
        Mz_list: List[float] = []  # for Z (odd layers index 0-based -> l%2==0)
        My_list: List[float] = []  # for Y (even layers -> l%2==1)
        for l in range(self.L):
            # n rows used this layer -> take n consecutive rows from W_dense with wrap
            l1_vals = []
            for q in range(self.n_qubits):
                ridx = (l * self.n_qubits + q) % self.dim
                l1_vals.append(float(np.sum(np.abs(self.W_dense[ridx]))))
            Ml = max(l1_vals) if l1_vals else 1.0
            if l % 2 == 0:
                Mz_list.append(Ml)
            else:
                My_list.append(Ml)
        Mz = max(Mz_list) if Mz_list else 1.0
        My = max(My_list) if My_list else 1.0
        # Sparse edge features are unit L2 with k nonzeros -> L1 = sqrt(k)
        Hmax = math.sqrt(float(self.k_edge_features))

        # Deterministic L1 caps
        alpha_det_z = 1.0 / (2.0 * Mz)
        alpha_det_y = 1.0 / (2.0 * My)
        beta_det = 1.0 / (2.0 * Hmax)

        # Probabilistic Hoeffding caps for unit-L2 rows (rho=1)
        def alpha_prob(delta: float) -> float:
            # 1/(2*sqrt(2)*sqrt(-ln(delta/2)))
            val = 1.0 / (2.0 * math.sqrt(2.0) * math.sqrt(max(1e-18, -math.log(max(1e-18, delta / 2.0)))))
            return float(val)

        a_prob = alpha_prob(self.delta_prob)
        self.alpha_z_base: float = min(alpha_det_z, a_prob)
        self.alpha_y_base: float = min(alpha_det_y, a_prob)
        self.beta_base: float = min(beta_det, a_prob)

        # Macrocycle normalization to preserve cumulative alpha^2 relative to base_layers
        norm_factor = math.sqrt(self.base_layers / float(self.L))
        self.alpha_z: float = self.alpha_z_base * norm_factor
        self.alpha_y: float = self.alpha_y_base * norm_factor
        self.beta: float = self.beta_base * norm_factor

        # Fixed ZZ entangler phase pool + small deterministic jitter per layer
        self.phi_pool: List[float] = [
            math.pi * (math.sqrt(2.0) - 1.0),
            0.5 * math.pi * (math.sqrt(3.0) - 1.0),
            2.0 * math.pi / (1.0 + math.sqrt(5.0)),
        ]
        self.phi_eps: float = 0.01

    # ----------------------------- utilities -----------------------------
    @staticmethod
    def _dct2_matrix(N: int) -> np.ndarray:
        # Orthonormal DCT-II (rows unit L2)
        W = np.zeros((N, N), dtype=float)
        scale0 = math.sqrt(1.0 / N)
        scale = math.sqrt(2.0 / N)
        for k in range(N):
            c = scale0 if k == 0 else scale
            for j in range(N):
                W[k, j] = c * math.cos(math.pi * (j + 0.5) * k / N)
        return W

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    def _color_count(self, n: int, S: List[int]) -> int:
        # C(n,S)=sum_s gcd(n,s)*chi_e(n/gcd), chi_e(L)=2 if L even else 3
        total = 0
        for s in S:
            if s <= 0 or s >= n:
                continue
            g = self._gcd(n, s)
            L = n // max(1, g)
            chi = 2 if (L % 2 == 0) else 3
            total += g * chi
        return max(2, total)

    def _default_chords(self, n: int) -> List[int]:
        # Base chord set promoting mixing; exclude invalid or duplicate steps
        base = [1, 2, 3, 5]
        steps = []
        for s in base:
            if 0 < s < n and (n % 2 == 0 and s != n // 2 or n % 2 == 1):
                steps.append(s)
        if not steps:
            steps = [1] if n > 1 else []
        return sorted(set(steps))

    def _permute_steps_over_layers(self, S: List[int], L: int) -> List[int]:
        # Deterministic micro-shuffle using modular arithmetic
        if not S:
            return [1] * L
        m = len(S)
        order = []
        for l in range(L):
            idx = (l * 1103515245 + self.seed) % m
            order.append(S[idx])
        return order

    def _matching(self, step: int, offset: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n < 2:
            return []
        used = [False] * n
        edges: List[Tuple[int, int]] = []
        for t in range(n):
            u = (t + offset) % n
            if used[u]:
                continue
            v = (u + step) % n
            if used[v]:
                continue
            edges.append((u, v))
            used[u] = True
            used[v] = True
        return edges

    def _hash_u32(self, x: int) -> int:
        # Simple xorshift32 for deterministic pseudo-randomness
        x &= 0xFFFFFFFF
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= (x >> 17) & 0xFFFFFFFF
        x ^= (x << 5) & 0xFFFFFFFF
        return x & 0xFFFFFFFF

    def _build_edge_features(self, layer: int, n_edges: int, k: int) -> np.ndarray:
        # Build sparse unit-L2 vectors with exactly k nonzeros at ±1/sqrt(k)
        d = self.dim
        if k > d:
            k = d
        H = np.zeros((n_edges, d), dtype=float)
        for e in range(n_edges):
            # choose k unique indices deterministically
            idxs = set()
            base = self._hash_u32((self.seed ^ (layer + 1) * 0x9E3779B1 ^ (e + 7) * 0x85EBCA6B) & 0xFFFFFFFF)
            while len(idxs) < k:
                base = self._hash_u32(base + 0x27D4EB2D)
                idxs.add(int(base % d))
            s = 1.0 / math.sqrt(float(k))
            for t, j in enumerate(sorted(list(idxs))):
                sign = -1.0 if (self._hash_u32(base + t) & 1) else 1.0
                H[e, j] = sign * s
        return H

    # --------------------------- feature map ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n <= 0:
            return
        x_centered = x.astype(float) - 0.5  # in [-0.5, 0.5]

        # Pre Hadamards
        for w in range(n):
            qml.Hadamard(wires=w)

        two_pi = 2.0 * math.pi
        two_pi_alpha_z = two_pi * self.alpha_z
        two_pi_alpha_y = two_pi * self.alpha_y
        two_pi_beta = two_pi * self.beta

        for l in range(self.L):
            # Fixed ZZ entangler on the matching for this layer (IsingZZ with small, incommensurate phi)
            if n >= 2:
                phi_base = self.phi_pool[l % len(self.phi_pool)]
                jitter = self.phi_eps * ((l % 5) / 5.0)
                phi_ent = float(phi_base + jitter)
                for (u, v) in self.layer_edges[l]:
                    qml.IsingZZ(phi=phi_ent, wires=(u, v))

            # Data-dependent ZZ gates on the same matching
            edges = self.layer_edges[l]
            if edges:
                h_mat = self.h_layers[l]
                zz_angles_vec = h_mat @ x_centered  # shape (|E|,)
                for e_idx, (u, v) in enumerate(edges):
                    phi = two_pi_beta * float(zz_angles_vec[e_idx])
                    if phi != 0.0:
                        qml.IsingZZ(phi=phi, wires=(u, v))

            # Single-qubit data encodings: odd layers RZ, even layers RY (0-based l)
            if l % 2 == 0:
                # RZ with dense unit-L2 rows
                for q in range(n):
                    ridx = (l * n + q) % self.dim
                    angle = two_pi_alpha_z * float(np.dot(self.W_dense[ridx], x_centered))
                    if angle != 0.0:
                        qml.RZ(phi=angle, wires=q)
            else:
                # RY with dense unit-L2 rows
                for q in range(n):
                    ridx = (l * n + q + (self.dim // 2)) % self.dim
                    angle = two_pi_alpha_y * float(np.dot(self.W_dense[ridx], x_centered))
                    if angle != 0.0:
                        qml.RY(phi=angle, wires=q)

        # Post Hadamards
        for w in range(n):
            qml.Hadamard(wires=w)
