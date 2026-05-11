import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class DoseMCZZv12FeatureMap(BaseFeatureMap):
    """DOSE-MCZZ v1.2 feature map with multi-layer safety and spectral-gap-based entanglers.

    Args:
        BaseFeatureMap: base feature map class

    Notes:
        - Works for any number of qubits (n >= 2 recommended).
        - Uses linear, non-trainable embeddings of 80-dim PCA features.
    """

    def __init__(
        self,
        n_qubits: int,
        L_max: int = 12,
        d_max: int = 6,
        zeta: float = 1e-3,
        k_edge_features: int = 3,
        rx_angle: float = float(np.pi / 8.0),
        alpha_min_expr: float = 3e-3,
        seed: int = 1337,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            L_max (int, optional): maximum circuit depth (layers). Defaults to 12.
            d_max (int, optional): max graph degree used in chord selection (including ring degree=2). Defaults to 6.
            zeta (float, optional): BCH bound budget controlling second-order terms. Defaults to 1e-3.
            k_edge_features (int, optional): sparsity of ZZ feature vector per edge. Defaults to 3.
            rx_angle (float, optional): fixed RX angle per layer. Defaults to pi/8.
            alpha_min_expr (float, optional): minimal expressivity threshold. Defaults to 3e-3.
            seed (int, optional): deterministic seed for hashing. Defaults to 1337.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.dim: int = 80
        self.L_max: int = max(2, int(L_max))
        self.d_max: int = max(2, int(d_max))
        self.zeta: float = float(zeta)
        self.k_edge_features: int = max(1, int(k_edge_features))
        self.rx_angle: float = float(rx_angle)
        self.alpha_min_expr: float = float(alpha_min_expr)
        self.seed: int = int(seed)

        # Derived layer count L = min(ceil(80/(2n)), L_max), L >= 2
        L0 = int(math.ceil(self.dim / (2 * max(1, self.n_qubits))))
        self.L: int = max(2, min(self.L_max, L0))

        # Precompute structures; may reduce L deterministically if alpha too small
        self._initialize_schedule_and_matrices()

    # ----------------------------- helpers -----------------------------
    @staticmethod
    def _fnv1a32(x: bytes) -> int:
        """Deterministic 32-bit FNV-1a hash."""
        h = 0x811C9DC5
        for b in x:
            h ^= b
            h = (h * 0x01000193) & 0xFFFFFFFF
        return h

    def _sign(self, *items: int) -> int:
        key = (str(self.seed) + ":" + ":".join(str(int(i)) for i in items)).encode()
        return -1 if (self._fnv1a32(key) & 1) else 1

    def _steps_spectral_gap(self, steps: List[int]) -> float:
        # Laplacian spectral gap for the circulant graph with given steps (includes ring step 1)
        n = self.n_qubits
        steps = list(sorted(set(s for s in steps if 0 < s < n and s != n // 2)))
        deg = 2 * len(steps)
        gaps = []
        for k in range(1, n):  # skip k=0 eigenvalue
            val = deg
            for s in steps:
                val -= 2.0 * math.cos(2.0 * math.pi * k * s / n)
            gaps.append(val)
        return min(gaps) if gaps else 0.0

    def _select_chords(self) -> List[int]:
        # Include ring step 1, then greedily add chords up to degree cap using spectral gap
        n = self.n_qubits
        base_steps = [1]
        budget_steps = max(0, (self.d_max - 2) // 2)  # each added s adds +2 degree
        if budget_steps <= 0 or n < 3:
            return base_steps

        s_max = max(2, int(math.ceil(n / 4)))
        candidates = [s for s in range(2, s_max + 1) if s < n and s != n // 2]
        chosen = list(base_steps)
        for _ in range(budget_steps):
            best_s = None
            best_gap = -1.0
            for s in candidates:
                trial = sorted(set(chosen + [s]))
                gap = self._steps_spectral_gap(trial)
                if gap > best_gap or (abs(gap - best_gap) < 1e-12 and (best_s is None or s < best_s)):
                    best_gap = gap
                    best_s = s
            if best_s is None:
                break
            chosen.append(best_s)
            candidates.remove(best_s)
        return sorted(set(chosen))

    def _matching(self, step: int, offset: int) -> List[Tuple[int, int]]:
        # Build a maximal matching for edges (i, i+step) with a starting offset to decorrelate across layers
        n = self.n_qubits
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

    def _build_edge_features(self, layer: int, n_edges: int) -> np.ndarray:
        # Build h_e^(l) vectors for ZZ angles: sparse with k_edge_features entries ±1/sqrt(k)
        k = self.k_edge_features
        h = np.zeros((n_edges, self.dim), dtype=float)
        for e in range(n_edges):
            chosen = set()
            for t in range(k):
                # deterministic feature index
                raw = self._fnv1a32(f"{self.seed}|l{layer}|e{e}|t{t}".encode())
                idx = raw % self.dim
                # ensure distinct indices for this edge
                tries = 0
                while idx in chosen and tries < self.dim:
                    raw = self._fnv1a32((str(raw) + "_").encode())
                    idx = raw % self.dim
                    tries += 1
                chosen.add(idx)
                sgn = self._sign(layer, e, t)
                h[e, idx] = sgn / math.sqrt(k)
        return h

    def _assign_features_rows(self, L: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        # Build A_l and B_l (n x 80) with one nonzero per row when available, using deterministic sign decorrelation
        n = self.n_qubits
        dim = self.dim
        half = dim // 2
        features_z = list(range(0, half))
        features_y = list(range(half, dim))
        A_layers: List[np.ndarray] = []
        B_layers: List[np.ndarray] = []
        idx_z = 0
        idx_y = 0
        for l in range(L):
            A = np.zeros((n, dim), dtype=float)
            B = np.zeros((n, dim), dtype=float)
            for q in range(n):
                if idx_z < len(features_z):
                    fz = features_z[idx_z]
                    A[q, fz] = float(self._sign(l, q))  # support size 1
                    idx_z += 1
                if idx_y < len(features_y):
                    fy = features_y[idx_y]
                    B[q, fy] = float(self._sign(l, q, 1))
                    idx_y += 1
            A_layers.append(A)
            B_layers.append(B)
        return A_layers, B_layers

    def _initialize_schedule_and_matrices(self) -> None:
        # Build chord steps and per-layer matchings
        self.steps: List[int] = self._select_chords()  # includes 1
        # Assign each layer one step in round-robin and vary matching offset for decorrelation
        self.layer_steps: List[int] = [self.steps[l % len(self.steps)] for l in range(self.L)]
        self.layer_offsets: List[int] = [l % self.n_qubits for l in range(self.L)]
        self.layer_edges: List[List[Tuple[int, int]]] = [
            self._matching(step=self.layer_steps[l], offset=self.layer_offsets[l]) for l in range(self.L)
        ]

        # Build A_l, B_l and h_e^(l)
        self.A_layers, self.B_layers = self._assign_features_rows(self.L)
        self.h_layers: List[np.ndarray] = [
            self._build_edge_features(l, len(self.layer_edges[l])) for l in range(self.L)
        ]

        # Compute deterministic alpha bounds
        # Per-layer worst-case caps: angle <= pi/2 for Z, Y, ZZ channels
        Mz = 0.0
        My = 0.0
        for l in range(self.L):
            if self.A_layers[l].size:
                Mz = max(Mz, float(np.max(np.sum(np.abs(self.A_layers[l]), axis=1))))
            if self.B_layers[l].size:
                My = max(My, float(np.max(np.sum(np.abs(self.B_layers[l]), axis=1))))
        Mzz = 0.0
        for l in range(self.L):
            if self.h_layers[l].size:
                Mzz = max(Mzz, float(np.max(np.sum(np.abs(self.h_layers[l]), axis=1))))
        caps = []
        if Mz > 0:
            caps.append(1.0 / (2.0 * Mz))
        if My > 0:
            caps.append(1.0 / (2.0 * My))
        if Mzz > 0:
            caps.append(1.0 / (2.0 * Mzz))
        alpha_worst = min(caps) if caps else 1.0

        # Deterministic multi-layer sum bound: per-qubit cumulative angle budget pi/2
        alpha_sum = 1.0 / (2.0 * self.L * (1.0 + 1.0 + 0.5))  # Z + Y + ZZ/2

        # BCH/commutator second-order bound: L^2 * alpha^2 * C <= zeta, C<=2 for Pauli strings
        C = 2.0
        alpha_bch = math.sqrt(max(1e-18, self.zeta) / (self.L * self.L * C))

        self.alpha: float = min(alpha_worst, alpha_sum, alpha_bch)

        # If alpha too small, deterministically reduce L (>=2) and rebuild once per reduction
        while self.alpha < self.alpha_min_expr and self.L > 2:
            self.L = max(2, int(math.ceil(self.L / 2)))
            # Rebuild with new L
            self.layer_steps = [self.steps[l % len(self.steps)] for l in range(self.L)]
            self.layer_offsets = [l % self.n_qubits for l in range(self.L)]
            self.layer_edges = [
                self._matching(step=self.layer_steps[l], offset=self.layer_offsets[l]) for l in range(self.L)
            ]
            self.A_layers, self.B_layers = self._assign_features_rows(self.L)
            self.h_layers = [self._build_edge_features(l, len(self.layer_edges[l])) for l in range(self.L)]

            # recompute caps
            Mz = 0.0
            My = 0.0
            for l in range(self.L):
                if self.A_layers[l].size:
                    Mz = max(Mz, float(np.max(np.sum(np.abs(self.A_layers[l]), axis=1))))
                if self.B_layers[l].size:
                    My = max(My, float(np.max(np.sum(np.abs(self.B_layers[l]), axis=1))))
            Mzz = 0.0
            for l in range(self.L):
                if self.h_layers[l].size:
                    Mzz = max(Mzz, float(np.max(np.sum(np.abs(self.h_layers[l]), axis=1))))
            caps = []
            if Mz > 0:
                caps.append(1.0 / (2.0 * Mz))
            if My > 0:
                caps.append(1.0 / (2.0 * My))
            if Mzz > 0:
                caps.append(1.0 / (2.0 * Mzz))
            alpha_worst = min(caps) if caps else 1.0
            alpha_sum = 1.0 / (2.0 * self.L * (1.0 + 1.0 + 0.5))
            alpha_bch = math.sqrt(max(1e-18, self.zeta) / (self.L * self.L * 2.0))
            self.alpha = min(alpha_worst, alpha_sum, alpha_bch)
            if self.L == 2:
                break

    # --------------------------- feature map ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        L = self.L
        # center to [-0.5, 0.5]
        x_centered = x.astype(float) - 0.5

        # Pre/post Hadamards
        for w in range(n):
            qml.Hadamard(wires=w)

        two_pi_alpha = 2.0 * math.pi * self.alpha

        for l in range(L):
            # ZZ entanglers for the layer
            edges = self.layer_edges[l]
            if len(edges) > 0:
                h_mat = self.h_layers[l]
                # angles for edges
                phis = h_mat @ x_centered
                for e_idx, (u, v) in enumerate(edges):
                    phi = two_pi_alpha * float(phis[e_idx])
                    if phi != 0.0:
                        qml.IsingZZ(phi=phi, wires=(u, v))

            # Z rotations
            Az = self.A_layers[l]
            thetaz = Az @ x_centered
            for q in range(n):
                angle = two_pi_alpha * float(thetaz[q])
                if angle != 0.0:
                    qml.RZ(phi=angle, wires=q)

            # Fixed RX layer
            for q in range(n):
                qml.RX(phi=self.rx_angle, wires=q)

            # Y rotations
            By = self.B_layers[l]
            thetay = By @ x_centered
            for q in range(n):
                angle = two_pi_alpha * float(thetay[q])
                if angle != 0.0:
                    qml.RY(phi=angle, wires=q)

        for w in range(n):
            qml.Hadamard(wires=w)
