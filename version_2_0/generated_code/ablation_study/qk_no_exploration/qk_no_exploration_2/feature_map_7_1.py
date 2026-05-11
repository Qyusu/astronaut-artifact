import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple, Dict
from math import gcd


class TriAxisAXDEC_EPE_CalCovFeatureMap(BaseFeatureMap):
    """TriAxis‑AXDEC‑EPE v10‑CalCov feature map.

    Design highlights
    - Linear, offline-style bases (deterministic here): three orthonormal bases C, U, V
      with runtime embedding s^B(x) = (B x) / p99_B, using fixed p99_B (default ones).
    - Tri-axis single-qubit encoding (RX, RY, RZ) per layer.
    - Echoed ZZ entanglers: main layer (negative sign), echo layer (scaled by alpha_echo),
      with deterministic edge signs sigma_{ij} to break trivial alignment.
    - Dynamic with respect to number of qubits; defaults tuned for stable small-angle regime.

    Args:
        n_qubits (int): Number of qubits.
        depth (int, optional): Number of macro-layers (singles + entanglers). Default: 3.
        theta_single (float, optional): Single-qubit rotation strength (rad). Default: 0.18.
        theta_zz (float, optional): ZZ entangler base strength (rad). Default: 0.09.
        alpha_echo (float, optional): Echo layer scaling factor in (0, 1]. Default: 0.7.
        input_dim (int, optional): Classical feature dimension (default 80 for PCA-compressed MNIST).
        seed (int, optional): Deterministic seed for basis/structure construction. Default: 20240229.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        theta_single: float = 0.18,
        theta_zz: float = 0.09,
        alpha_echo: float = 0.7,
        input_dim: int = 80,
        seed: int = 20240229,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.theta_single: float = float(theta_single)
        self.theta_zz: float = float(theta_zz)
        self.alpha_echo: float = float(alpha_echo)
        self.input_dim: int = int(input_dim)
        self.seed: int = int(seed)

        # Deterministic orthonormal bases C, U, V (80x80 by default).
        # Option B of the idea: deterministic orthonormal rotations (no centering at runtime).
        self.B_C: np.ndarray = np.eye(self.input_dim, dtype=float)
        self.B_U: np.ndarray = self._orthonormal_from_seed(self.seed + 11, self.input_dim)
        # Ensure V has low coherence with C and U using a second deterministic rotation
        # and a light re-orthogonalization via QR.
        self.B_V: np.ndarray = self._orthonormal_from_seed(self.seed + 29, self.input_dim)

        # Fixed p99 divisors (runtime linearity preserved). Use ones as conservative default.
        # Users may replace with offline-calibrated vectors via setter if desired.
        self.p99_C: np.ndarray = np.ones(self.input_dim, dtype=float)
        self.p99_U: np.ndarray = np.ones(self.input_dim, dtype=float)
        self.p99_V: np.ndarray = np.ones(self.input_dim, dtype=float)

        # Precompute per-layer/per-qubit feature index schedules to ensure uniform coverage.
        self.idx_C: np.ndarray
        self.idx_U: np.ndarray
        self.idx_V: np.ndarray
        self.idx_C, self.idx_U, self.idx_V = self._build_index_schedules()

        # Build entangler edge sets and deterministic signs sigma_{ij}
        self.edges_main, self.edges_echo, self.sigma = self._build_edges_and_signs()

    def _orthonormal_from_seed(self, seed: int, dim: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((dim, dim))
        Q, R = np.linalg.qr(A)
        # Fix sign ambiguity for determinism
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        Q = Q * d
        return Q.astype(float)

    def _build_index_schedules(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Use coprime strides to cycle through all 80 features uniformly.
        D = self.input_dim
        n = self.n_qubits
        L = self.depth
        # Coprime strides and shifts for each basis
        # All chosen to be coprime with 80, ensuring full coverage.
        step_C, shift_C, off_C = 13, 17, 0
        step_U, shift_U, off_U = 19, 23, 1
        step_V, shift_V, off_V = 29, 31, 2

        idx_C = np.empty((L, n), dtype=int)
        idx_U = np.empty((L, n), dtype=int)
        idx_V = np.empty((L, n), dtype=int)
        for t in range(L):
            for q in range(n):
                idx_C[t, q] = (off_C + t * step_C + q * shift_C) % D
                idx_U[t, q] = (off_U + t * step_U + q * shift_U) % D
                idx_V[t, q] = (off_V + t * step_V + q * shift_V) % D
        return idx_C, idx_U, idx_V

    def _smallest_coprime_shift(self, n: int) -> int:
        # Choose the smallest k in [2..n-1] coprime to n
        for k in range(2, max(3, n)):
            if gcd(k, n) == 1:
                return k
        return 1  # fallback (won't be used for n>2)

    def _unique_edge(self, i: int, j: int) -> Tuple[int, int]:
        return (i, j) if i < j else (j, i)

    def _build_edges_and_signs(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], Dict[Tuple[int, int], int]]:
        n = self.n_qubits
        if n <= 1:
            return [], [], {}

        # Main edges: ring
        ring_edges = [self._unique_edge(i, (i + 1) % n) for i in range(n)]
        ring_edges = sorted(set(ring_edges))

        # Echo edges: coprime wrap
        k = self._smallest_coprime_shift(n)
        wrap_edges = [self._unique_edge(i, (i + k) % n) for i in range(n)]
        wrap_edges = sorted(set(wrap_edges))

        sigma: Dict[Tuple[int, int], int] = {}
        # Deterministic alternating signs for main edges by starting index
        for i in range(n):
            e = self._unique_edge(i, (i + 1) % n)
            if e not in sigma:
                sigma[e] = 1 if (i % 2 == 0) else -1
        # Deterministic signs for echo edges, decorrelated by a different pattern
        for i in range(n):
            e = self._unique_edge(i, (i + k) % n)
            if e not in sigma:
                # Use a different parity rule to avoid alignment with main
                sigma[e] = 1 if ((3 * i + 1) % 2 == 0) else -1
        return ring_edges, wrap_edges, sigma

    def _standardize(self, B: np.ndarray, x: np.ndarray, p99: np.ndarray) -> np.ndarray:
        # Linear standardization without centering; safe divide with clip
        s = B @ x
        denom = np.where(p99 > 0.0, p99, 1.0)
        return s / denom

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Validate input
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Expected x.shape[0]=={self.input_dim}, got {x.shape[0]}")

        n = self.n_qubits
        if n == 0:
            return

        # Compute standardized coordinates s^B(x) for each basis
        sC = self._standardize(B=self.B_C, x=x, p99=self.p99_C)
        sU = self._standardize(B=self.B_U, x=x, p99=self.p99_U)
        sV = self._standardize(B=self.B_V, x=x, p99=self.p99_V)

        # Macro-layers: singles (tri-axis) + entanglers (main + echo)
        for t in range(self.depth):
            # Tri-axis singles: RX from C, RY from U, RZ from V
            for q in range(n):
                idx_c = int(self.idx_C[t, q])
                ang_x = self.theta_single * float(sC[idx_c])
                qml.RX(phi=ang_x, wires=q)
            for q in range(n):
                idx_u = int(self.idx_U[t, q])
                ang_y = self.theta_single * float(sU[idx_u])
                qml.RY(phi=ang_y, wires=q)
            for q in range(n):
                idx_v = int(self.idx_V[t, q])
                ang_z = self.theta_single * float(sV[idx_v])
                qml.RZ(phi=ang_z, wires=q)

            # Main ZZ entanglers (negative sign), angles depend on C (source) and U (target)
            for (i, j) in self.edges_main:
                sig = float(self.sigma[(i, j)])
                idx_ci = int(self.idx_C[t, i])
                idx_uj = int(self.idx_U[t, j])
                phi_main = -self.theta_zz * sig * (float(sC[idx_ci]) + float(sU[idx_uj]))
                qml.IsingZZ(phi=phi_main, wires=[i, j])

            # Echo ZZ entanglers (positive sign, scaled by alpha_echo), use V for target
            for (i, j) in self.edges_echo:
                sig = float(self.sigma[(i, j)])
                idx_ci = int(self.idx_C[t, i])
                idx_vj = int(self.idx_V[t, j])
                phi_echo = self.alpha_echo * self.theta_zz * sig * (float(sC[idx_ci]) + float(sV[idx_vj]))
                qml.IsingZZ(phi=phi_echo, wires=[i, j])
