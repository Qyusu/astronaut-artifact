import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class CPTri3uFinalFeatureMap(BaseFeatureMap):
    """CP-TRI-3µ (Final): Anchored Coprime Tri-Axis with Deterministic Scheduling.

    - Uses a fixed orthonormal DCT-II spreading matrix W (80x80) to form x_spread = W x.
    - Anchor rows (one-hot over 80 features) are embedded into the single-qubit local block angles
      with a deterministic mapping over qubits per layer; anchors are summed at runtime.
    - Each layer has exactly one local block U_loc and three two-qubit micro-steps (ZZ, YY, XX)
      on expander-like coprime strides.
    - Rotation strengths are rationalized using Q = 2**53.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of layers (each has U_loc + 3 micro-steps). Defaults to 3.
        scale_single (float, optional): global multiplier for single-qubit angles. Defaults to 1.0.
        scale_pair (float, optional): global multiplier for two-qubit angles. Defaults to 1.0.
    """

    # fixed design constants
    _DATA_DIM: int = 80
    _Q_INT: int = 2 ** 53  # rational denominator for alpha rationalization
    _SEED: int = 20240529

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        scale_single: float = 1.0,
        scale_pair: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.depth: int = max(1, int(depth))
        self.scale_single: float = float(scale_single)
        self.scale_pair: float = float(scale_pair)

        # data dimension fixed by design
        self.data_dim: int = self._DATA_DIM

        # deterministic orthonormal spreading matrix W (DCT-II, orthonormal)
        self.W: np.ndarray = self._dct2_orthonormal(self.data_dim)

        # deterministic tri-axis strides (coprime set) for ZZ/YY/XX micro-steps
        sA, sB, sC = self._three_coprime_strides(self.n_qubits)
        self.strides: Tuple[int, int, int] = (sA, sB, sC)
        self.edges_A: List[Tuple[int, int]] = self._edges_for_stride(self.n_qubits, sA)
        self.edges_B: List[Tuple[int, int]] = self._edges_for_stride(self.n_qubits, sB)
        self.edges_C: List[Tuple[int, int]] = self._edges_for_stride(self.n_qubits, sC)

        # deterministic anchor scheduling params (coprime with n and 80)
        self.R_step: int = self._first_coprime_both(self.n_qubits, self.data_dim, start=3)
        self.J0: int = (self.n_qubits // 3) % self.n_qubits if self.n_qubits > 0 else 0
        self.R_offset: int = self._first_coprime_both(self.n_qubits, self.data_dim, start=5)

        # local additional single-qubit sparse generators (non-anchor), deterministic
        k_local = max(6, self.data_dim // 8)
        self.local_mix: np.ndarray = np.zeros((self.depth, self.n_qubits, self.data_dim), dtype=float)
        for l in range(self.depth):
            for q in range(self.n_qubits):
                self.local_mix[l, q] = self._sparse_rademacher(
                    key=self._mix_key(1001, l, q), dim=self.data_dim, k=k_local
                )

        # integer-rationalized family scales (rounded with Q=2**53, then converted to float)
        # chosen constants: alpha_single_true = sqrt(2)/4; alpha_single_mix_true = sqrt(3)/16
        # alpha_xx_true = phi/8; alpha_yy_true = sqrt(3)/8; alpha_zz_true = sqrt(2)/8
        self.alpha_single: float = self._alpha_rationalized(math.sqrt(2.0) / 4.0) * self.scale_single
        self.alpha_single_mix: float = self._alpha_rationalized(math.sqrt(3.0) / 16.0) * self.scale_single
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self.alpha_xx: float = self._alpha_rationalized(phi / 8.0) * self.scale_pair
        self.alpha_yy: float = self._alpha_rationalized(math.sqrt(3.0) / 8.0) * self.scale_pair
        self.alpha_zz: float = self._alpha_rationalized(math.sqrt(2.0) / 8.0) * self.scale_pair

        # constants for feature-pair mapping per edge and micro-step
        self._P1: int = 97
        self._P2: int = 193
        self._P3: int = 389
        self._P4: int = 571
        self._DELTA: int = 17  # coprime w.r.t. 80

    # ------------------------ helpers ------------------------
    def _dct2_orthonormal(self, N: int) -> np.ndarray:
        # Orthonormal DCT-II matrix of size NxN
        W = np.zeros((N, N), dtype=float)
        factor = math.pi / float(N)
        c0 = 1.0 / math.sqrt(float(N))
        c = math.sqrt(2.0 / float(N))
        for k in range(N):
            ck = c0 if k == 0 else c
            for n in range(N):
                W[k, n] = ck * math.cos(factor * (n + 0.5) * k)
        return W

    def _three_coprime_strides(self, n: int) -> Tuple[int, int, int]:
        if n <= 1:
            return (1, 1, 1)
        s1 = 1
        s_list: List[int] = [s1]
        s = 2
        while len(s_list) < 3 and s < 4 * n + 10:
            if math.gcd(s, n) == 1 and s not in s_list:
                s_list.append(s)
            s += 1
        while len(s_list) < 3:
            s_list.append(1)
        return (s_list[0], s_list[1], s_list[2])

    def _edges_for_stride(self, n: int, s: int) -> List[Tuple[int, int]]:
        if n <= 1:
            return []
        edges = set()
        s = int(abs(s)) % n
        if s == 0:
            s = 1
        for i in range(n):
            j = (i + s) % n
            if i == j:
                continue
            u, v = (i, j) if i < j else (j, i)
            edges.add((u, v))
        return sorted(edges)

    def _first_coprime_both(self, a: int, b: int, start: int = 2) -> int:
        x = max(1, start)
        while True:
            if math.gcd(x, a if a > 0 else 1) == 1 and math.gcd(x, b if b > 0 else 1) == 1:
                return x
            x += 1

    def _mix_key(self, a: int, b: int, c: int) -> int:
        x = (self._SEED ^ (a * 0x9E3779B185EBCA87)) & 0xFFFFFFFFFFFFFFFF
        x ^= (b * 0xD1B54A32D192ED03) & 0xFFFFFFFFFFFFFFFF
        x ^= (c * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return int(x)

    def _rng(self, key: int) -> np.random.Generator:
        return np.random.default_rng(np.random.PCG64(key))

    def _sparse_rademacher(self, key: int, dim: int, k: int) -> np.ndarray:
        k = int(max(1, min(dim, k)))
        rng = self._rng(key)
        idx = rng.choice(dim, size=k, replace=False)
        signs = rng.integers(0, 2, size=k) * 2 - 1
        w = np.zeros(dim, dtype=float)
        w[idx] = signs.astype(float) / float(k)
        return w

    def _alpha_rationalized(self, alpha_true: float) -> float:
        p = int(round(alpha_true * float(self._Q_INT)))
        return float(p) / float(self._Q_INT)

    def _pair_indices_and_sign(self, u: int, v: int, layer: int, micro_id: int) -> Tuple[int, int, int]:
        # Deterministic two-feature selector with sign
        base = (
            u * self._P1 + v * self._P2 + layer * self._P3 + micro_id * self._P4
        ) % self.data_dim
        i = int(base)
        j = int((base + self._DELTA) % self.data_dim)
        s = 1 if ((u + v + layer + micro_id) % 2 == 0) else -1
        return i, j, s

    # ------------------------ circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the CP-TRI-3µ (Final) feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        d = self.data_dim
        two_pi = 2.0 * math.pi

        # spread features deterministically
        # x is assumed normalized in [0,1]; use float64 for numerical stability
        x = np.asarray(x, dtype=float)
        if x.shape[0] != d:
            raise ValueError(f"Expected input of shape ({d},), got {x.shape}.")
        x_spread = self.W @ x  # shape (80,)

        # Initialize with Hadamard layer
        for w in range(n):
            qml.Hadamard(wires=int(w))

        # Layers: each has U_loc + three micro-steps (ZZ, YY, XX)
        for l in range(self.depth):
            # --- U_loc with anchors embedded ---
            theta_x = np.zeros(n, dtype=float)
            theta_z = np.zeros(n, dtype=float)

            # anchor assignment: micro_time(i) = i % 3; qubit index deterministic
            for i in range(d):
                q = int((i + self.R_step * l + self.J0 + l * self.R_offset) % n)
                mt = i % 3  # micro-time used to split RX/RZ contributions
                val = float(x_spread[i])
                if mt == 0:
                    theta_x[q] += two_pi * self.alpha_single * val
                elif mt == 1:
                    theta_z[q] += two_pi * self.alpha_single * val
                else:
                    theta_x[q] += two_pi * (0.5 * self.alpha_single) * val
                    theta_z[q] += two_pi * (0.5 * self.alpha_single) * val

            # add deterministic non-anchor local mixture (RX only)
            for q in range(n):
                vmix = float(np.dot(self.local_mix[l, q], x_spread))
                theta_x[q] += two_pi * self.alpha_single_mix * vmix

            # apply local rotations
            for q in range(n):
                qml.RX(phi=float(theta_x[q]), wires=int(q))
                qml.RZ(phi=float(theta_z[q]), wires=int(q))
                qml.RX(phi=float(theta_x[q]), wires=int(q))
                qml.RY(phi=(math.pi / 16.0), wires=int(q))

            # --- Micro-step A: ZZ on stride sA edges ---
            for (u, v) in self.edges_A:
                i, j, sgn = self._pair_indices_and_sign(u, v, l, micro_id=0)
                dot_val = 0.5 * (float(x_spread[i]) + float(sgn) * float(x_spread[j]))
                angle = two_pi * self.alpha_zz * dot_val
                qml.IsingZZ(phi=float(angle), wires=[int(u), int(v)])

            # --- Micro-step B: YY on stride sB edges ---
            for (u, v) in self.edges_B:
                i, j, sgn = self._pair_indices_and_sign(u, v, l, micro_id=1)
                dot_val = 0.5 * (float(x_spread[i]) + float(sgn) * float(x_spread[j]))
                angle = two_pi * self.alpha_yy * dot_val
                qml.IsingYY(phi=float(angle), wires=[int(u), int(v)])

            # --- Micro-step C: XX on stride sC edges ---
            for (u, v) in self.edges_C:
                i, j, sgn = self._pair_indices_and_sign(u, v, l, micro_id=2)
                dot_val = 0.5 * (float(x_spread[i]) + float(sgn) * float(x_spread[j]))
                angle = two_pi * self.alpha_xx * dot_val
                qml.IsingXX(phi=float(angle), wires=[int(u), int(v)])
