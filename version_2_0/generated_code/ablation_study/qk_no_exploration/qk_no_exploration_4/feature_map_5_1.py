import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional
import math


class QCDOmsZMCZZFeatureMap(BaseFeatureMap):
    """Quantile‑Calibrated Dual‑Orthogonal with Multiscale‑Sparse Z and Multi‑Chord Data‑ZZ (QC‑DOmsZ‑MCZZ).

    Notes
    - Deterministic, number-of-qubits agnostic construction.
    - Uses dual single-qubit channels (Z dense/sparse mix via multiscale tiles, Y dense DCT-II) and
      multi-chord IsingZZ entanglers with data-dependent phases.
    - Encodes 80 PCA-compressed, [0,1]-normalized features.
    - Default scaling follows conservative sub-Gaussian/worst-case bounds; offline calibration
      (e.g., quantile caps, covariance-driven scaling) can be injected by overriding scales.

    Args:
        n_qubits (int): Number of qubits.
        depth (Optional[int]): Number of encoding layers L. If None, uses ceil(80 / n_qubits).
        chords (Optional[List[int]]): Chord distances per layer for ZZ edges. Defaults to [1, 3] if n_qubits >= 4, else [1].
        alpha_scale (float): Global scale for single-qubit encoders after hard bound. Default 0.7.
        beta_scale (float): Global scale for ZZ encoders after hard bound. Default 0.5.
        rx_angle (float): Constant RX angle per qubit per layer. Default math.pi/8.
        use_hadamards (bool): Apply H^{\otimes n} at input and output. Default True.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        chords: Optional[List[int]] = None,
        alpha_scale: float = 0.7,
        beta_scale: float = 0.5,
        rx_angle: float = math.pi / 8.0,
        use_hadamards: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80

        # Depth determination (L0 = ceil(80 / n))
        self.depth: int = int(math.ceil(self.n_features / max(1, n_qubits))) if depth is None else int(depth)
        self.depth = max(1, self.depth)

        # Chords for ZZ edges
        if chords is None:
            self.chords: List[int] = [1, 3] if n_qubits >= 4 else [1]
        else:
            self.chords = [int(c) for c in chords if int(c) > 0]
            if len(self.chords) == 0:
                self.chords = [1]

        # Scaling and constants
        # Hard bound M_row = 0.5 * sqrt(80) for unit-L2 rows and x' in [-0.5,0.5]^80.
        cap = 0.5 * math.sqrt(float(self.n_features))
        self.alpha_hard_base: float = 1.0 / (2.0 * cap)  # = 1/sqrt(80)
        self.beta_hard_base: float = 1.0 / (2.0 * cap)
        self.alpha_scale: float = float(alpha_scale)
        self.beta_scale: float = float(beta_scale)
        self.rx_angle: float = float(rx_angle)
        self.use_hadamards: bool = bool(use_hadamards)

        # Precompute deterministic row pools and per-layer assignments
        self._init_rows_and_edges()

    # ---------------------------- helpers: deterministic linear rows ----------------------------
    @staticmethod
    def _dct2_basis(n: int) -> np.ndarray:
        """Create an orthonormal DCT-II basis (N x N)."""
        N = float(n)
        k = np.arange(n, dtype=float)
        m = np.arange(n, dtype=float)
        # DCT-II kernel: cos(pi/N * (m + 0.5) * k)
        M = np.cos(np.pi / N * (m[:, None] + 0.5) * k[None, :])
        M[:, 0] *= 1.0 / math.sqrt(N)
        M[:, 1:] *= math.sqrt(2.0 / N)
        return M.T  # rows are basis vectors

    @staticmethod
    def _dct4_basis(n: int) -> np.ndarray:
        """Create an orthonormal DCT-IV basis (N x N)."""
        N = float(n)
        p = np.arange(n, dtype=float)
        q = np.arange(n, dtype=float)
        # DCT-IV kernel: sqrt(2/N) * cos(pi/N * (p+0.5)*(q+0.5))
        M = math.sqrt(2.0 / N) * np.cos(np.pi / N * (p[:, None] + 0.5) * (q[None, :] + 0.5))
        return M  # rows are basis vectors

    def _multiscale_tile_pool(self, N: int, tile_sizes: List[int]) -> List[np.ndarray]:
        """Build multiscale tile-local unit-L2 row pool using local DCT-II on each tile.
        For each tile, include first K_low basis vectors (low-frequency) to keep L1 low.
        """
        pool: List[np.ndarray] = []
        for t in tile_sizes:
            if t <= 0:
                continue
            num_tiles = N // t
            K_low = min(3, t)  # keep low-frequency modes only
            local_basis = self._dct2_basis(t)  # shape (t, t)
            for tile in range(num_tiles):
                start = tile * t
                end = start + t
                for k in range(K_low):
                    v = np.zeros(N, dtype=float)
                    v[start:end] = local_basis[k]
                    # ensure unit L2
                    v = v / max(1e-12, np.linalg.norm(v))
                    pool.append(v)
        # Fallback if pool is empty
        if len(pool) == 0:
            eye = np.eye(N)
            for i in range(N):
                pool.append(eye[i])
        return pool

    def _assign_rows(self, pool: List[np.ndarray], count: int) -> List[np.ndarray]:
        """Deterministically pick 'count' rows by cycling pool."""
        if len(pool) == 0:
            return [np.zeros(self.n_features, dtype=float) for _ in range(count)]
        out: List[np.ndarray] = []
        for i in range(count):
            out.append(pool[i % len(pool)])
        return out

    def _edges_for_layer(self) -> List[Tuple[int, int]]:
        """Build deterministic multi-chord edge list for current n_qubits."""
        edges: List[Tuple[int, int]] = []
        n = self.n_qubits
        for c in self.chords:
            c_eff = int(c) % n
            if c_eff == 0:
                continue
            for i in range(n):
                j = (i + c_eff) % n
                if i < j:
                    edges.append((i, j))
                else:
                    # avoid duplicates by ordering
                    edges.append((j, i))
        # deduplicate pairs
        edges = list(dict.fromkeys(edges))
        return edges

    def _init_rows_and_edges(self) -> None:
        """Prepare per-layer row assignments and ZZ edge feature rows."""
        N = self.n_features
        L = self.depth
        n = self.n_qubits

        # Dense Y-channel: global DCT-II rows
        dct2 = self._dct2_basis(N)  # (N, N)

        # Z-channel: multiscale-sparse pool (tiles)
        tile_sizes = [5, 10, 20]
        pool_Z = self._multiscale_tile_pool(N, tile_sizes)

        # ZZ pool: DCT-IV rows
        dct4 = self._dct4_basis(N)  # (N, N)

        # Allocate per-layer per-qubit rows
        total_positions = L * n
        rowsY_flat = self._assign_rows([dct2[k] for k in range(N)], total_positions)
        rowsZ_flat = self._assign_rows(pool_Z, total_positions)

        self.rows_Y: List[List[np.ndarray]] = []  # shape (L, n, 80)
        self.rows_Z: List[List[np.ndarray]] = []  # shape (L, n, 80)
        idx = 0
        for _ in range(L):
            layerY: List[np.ndarray] = []
            layerZ: List[np.ndarray] = []
            for _q in range(n):
                vY = rowsY_flat[idx]
                vZ = rowsZ_flat[idx]
                # Ensure unit L2
                vY = vY / max(1e-12, np.linalg.norm(vY))
                vZ = vZ / max(1e-12, np.linalg.norm(vZ))
                layerY.append(vY)
                layerZ.append(vZ)
                idx += 1
            self.rows_Y.append(layerY)
            self.rows_Z.append(layerZ)

        # Edges per layer and corresponding ZZ rows (one vector per edge)
        base_edges = self._edges_for_layer()
        self.edges_per_layer: List[List[Tuple[int, int]]] = [base_edges[:] for _ in range(L)]
        # Assign ZZ feature rows deterministically from DCT-IV
        self.rows_ZZ: List[List[np.ndarray]] = []
        for l in range(L):
            layer_edges = self.edges_per_layer[l]
            zz_rows: List[np.ndarray] = []
            for e_idx, _ in enumerate(layer_edges):
                v = dct4[(l * len(layer_edges) + e_idx) % N]
                v = v / max(1e-12, np.linalg.norm(v))
                zz_rows.append(v)
            self.rows_ZZ.append(zz_rows)

    # ---------------------------- main feature map circuit ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the QC-DOmsZ-MCZZ feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Center features to x' in [-0.5, 0.5]
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self.n_features, "Input must have 80 features."
        x_c = x - 0.5

        # Optional input Hadamards for superposition
        if self.use_hadamards:
            for w in range(self.n_qubits):
                qml.Hadamard(wires=w)

        # Precompute scales
        aZ = self.alpha_scale * self.alpha_hard_base
        aY = self.alpha_scale * self.alpha_hard_base
        bZZ = self.beta_scale * self.beta_hard_base

        # Layered encoding
        for l in range(self.depth):
            # Single-qubit encoders
            for q in range(self.n_qubits):
                rz_arg = 2.0 * np.pi * aZ * float(np.dot(self.rows_Z[l][q], x_c))
                ry_arg = 2.0 * np.pi * aY * float(np.dot(self.rows_Y[l][q], x_c))
                qml.RZ(phi=rz_arg, wires=q)
                qml.RY(phi=ry_arg, wires=q)
                qml.RX(phi=self.rx_angle, wires=q)

            # Data-driven ZZ entanglers along multi-chords
            edges = self.edges_per_layer[l]
            for e_idx, (i, j) in enumerate(edges):
                phi = 2.0 * np.pi * bZZ * float(np.dot(self.rows_ZZ[l][e_idx], x_c))
                qml.IsingZZ(phi=phi, wires=[i, j])

        # Optional output Hadamards
        if self.use_hadamards:
            for w in range(self.n_qubits):
                qml.Hadamard(wires=w)
