import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import sqrt
from typing import Dict, List, Optional, Tuple


class Blend2LinSDv3FeatureMap(BaseFeatureMap):
    """Blend2-Lin-SD-v3 feature map (Option C: mid-depth, n-independent linear mixing).

    - Linear, non-trainable encodings with deterministic dithers.
    - Mid-depth passes with per-pass deterministic linear projections from 80-D input to per-wire slots.
    - Two-qubit layers: local ZZ (checkerboard) + blended long-range YY/XX with parity alternation.
    - Safe-angle mode to prevent excessive wrapping.

    Args:
        n_qubits (int): number of physical qubits.
        P (int, optional): number of passes (reupload depth). Default: 8.
        use_safe_angles (bool, optional): enable safe-angle scaling. Default: True.
        theta_safe (float, optional): safe pre-mod angle bound (radians). Default: np.pi/3.
        delta (float, optional): multiplicative dither amplitude Δ in [0, 0.2]. Default: 0.03.
        seed (int, optional): base RNG seed for deterministic mixing rows. Default: 12345.
        d_mid_ratio (float, optional): YY long-range offset as fraction of n (rounded). Default: 1/3.
        d_far_ratio (float, optional): XX long-range offset as fraction of n (rounded). Default: 1/2.
    """

    def __init__(
        self,
        n_qubits: int,
        P: int = 8,
        use_safe_angles: bool = True,
        theta_safe: float = np.pi / 3.0,
        delta: float = 0.03,
        seed: int = 12345,
        d_mid_ratio: float = 1.0 / 3.0,
        d_far_ratio: float = 1.0 / 2.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.P: int = int(P)
        self.use_safe_angles: bool = bool(use_safe_angles)
        self.theta_safe: float = float(theta_safe)
        self.delta: float = float(delta)
        self.seed: int = int(seed)
        self.d_mid_ratio: float = float(d_mid_ratio)
        self.d_far_ratio: float = float(d_far_ratio)

        # constants
        self._LOGICAL_N: int = 80
        self._TWO_PI: float = 2.0 * np.pi
        self._RY_BIAS: float = np.pi / 32.0

        # canonical alphas (will be safe-scaled deterministically)
        phi = (1.0 + sqrt(5.0)) / 2.0
        self._alpha_canonical: Dict[str, float] = {
            "X": 1.0,
            "Z": np.sqrt(2.0) / 2.0,
            "ZZ": np.sqrt(3.0) / 8.0,
            "XX": np.sqrt(2.0) / 8.0,
            "YY": phi / 16.0,
        }

        # dither phases per family
        self._phi_map: Dict[str, float] = {
            "X": phi,                # golden ratio
            "Z": np.sqrt(2.0),       # sqrt(2)
            "ZZ": np.sqrt(3.0),      # sqrt(3)
            "XX": phi * phi,         # phi^2
            "YY": np.sqrt(2.0),
        }

        # precompute dither tables for q in [0..79] per family
        self._delta_tables: Dict[str, np.ndarray] = {
            fam: self._make_delta_table(phi_value=ph) for fam, ph in self._phi_map.items()
        }

        # compute safe alphas (with analytic C_max bounds under our mixing normalization)
        self._alpha: Dict[str, float] = self._compute_safe_alphas()

    # ----------------------- helpers -----------------------
    def _make_delta_table(self, phi_value: float) -> np.ndarray:
        q = np.arange(self._LOGICAL_N, dtype=float)
        frac = np.mod(q * phi_value, 1.0)
        # multiplicative dithers in [1-Δ, 1+Δ]
        delta = 1.0 + self.delta * (2.0 * frac - 1.0)
        return delta.astype(float)

    def _compute_safe_alphas(self) -> Dict[str, float]:
        # With our mixing rows constructed with L1-normalized coefficients (sum |w_i| = 1),
        # the per-slot value lies in [-1, 1]. Two-qubit averages/differences also lie in [-1, 1].
        # Thus C_max = 1 for all families under the multiplicative dither scaling (1+Δ).
        cmax = 1.0
        safe_scale = self.theta_safe / (self._TWO_PI * (1.0 + self.delta) * cmax)
        alphas: Dict[str, float] = {}
        for fam, a_can in self._alpha_canonical.items():
            alphas[fam] = min(a_can, safe_scale) if self.use_safe_angles else a_can
        return alphas

    def _sign_rows(self, n_rows: int, dim: int, seed: int) -> np.ndarray:
        """Create deterministic sign rows with L1-normalized coefficients.
        Entries in {+1/dim, -1/dim}. Ensures for x in [0,1]^dim, y in [-1,1].
        """
        rng = np.random.default_rng(seed)
        mat = rng.choice([-1.0, 1.0], size=(n_rows, dim)) / float(dim)
        return mat.astype(float)

    def _delta_for(self, fam: str, idx80: int) -> float:
        return float(self._delta_tables[fam][idx80 % self._LOGICAL_N])

    def _logical_idx(self, wire: int, p: int) -> int:
        # deterministic logical index in [0,79] per (wire, pass)
        return int((p * self.n_qubits + wire) % self._LOGICAL_N)

    def _unique_pairs(self, n: int, offset: int, start: int) -> List[Tuple[int, int]]:
        """Create a list of disjoint pairs (a,b) with b = (a + offset) % n.
        Wires are used at most once. The scan starts at index 'start'.
        """
        if n < 2:
            return []
        used = [False] * n
        pairs: List[Tuple[int, int]] = []
        for a in range(start, start + n):
            i = a % n
            if used[i]:
                continue
            b = (i + offset) % n
            if b == i or used[b]:
                continue
            pairs.append((i, b))
            used[i] = True
            used[b] = True
        return pairs

    # ----------------------- circuit -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure shape (80,)
        x_vec = np.asarray(x, dtype=float).ravel()
        if x_vec.size < self._LOGICAL_N:
            x_vec = np.pad(x_vec, (0, self._LOGICAL_N - x_vec.size), mode="constant")
        elif x_vec.size > self._LOGICAL_N:
            x_vec = x_vec[: self._LOGICAL_N]

        n = int(self.n_qubits)
        if n <= 0:
            return

        # choose long-range offsets (ring topology)
        d_mid = int(max(1, round(self.d_mid_ratio * n)) % n)
        d_far = int(max(1, round(self.d_far_ratio * n)) % n)
        if d_mid == 0:
            d_mid = 1
        if d_far == 0:
            d_far = 1
        if d_far == d_mid:
            d_far = (d_mid + 1) % n or 1

        # per-pass deterministic projections for X and Z families
        for p in range(self.P):
            # mixing rows (n rows -> one scalar per wire for RX and RZ blocks)
            rows_X = self._sign_rows(n_rows=n, dim=self._LOGICAL_N, seed=self.seed + 7919 * (2 * p + 0))
            rows_Z = self._sign_rows(n_rows=n, dim=self._LOGICAL_N, seed=self.seed + 7919 * (2 * p + 1))
            sX = rows_X @ x_vec  # in [-1, 1]
            sZ = rows_Z @ x_vec  # in [-1, 1]

            # 1) Local ZZ on checkerboard pairs (0,1), (2,3), ...
            if n >= 2:
                for a in range(0, n - 1, 2):
                    b = a + 1
                    idx_a = self._logical_idx(wire=a, p=p)
                    idx_b = self._logical_idx(wire=b, p=p)
                    beta = 0.5 * (
                        self._delta_for("ZZ", idx_a) + self._delta_for("ZZ", idx_b)
                    )
                    angle = self._TWO_PI * self._alpha["ZZ"] * beta * (0.5 * (sZ[a] + sZ[b]))
                    qml.PauliRot(theta=angle, wires=[a, b], pauli_word="ZZ")

            # 2) Long-range YY with mid offset
            pairs_yy = self._unique_pairs(n=n, offset=d_mid, start=0)
            for a, b in pairs_yy:
                idx_a = self._logical_idx(wire=a, p=p)
                idx_b = self._logical_idx(wire=b, p=p)
                beta = 0.5 * (
                    self._delta_for("YY", idx_a) + self._delta_for("YY", idx_b)
                )
                mix = 0.5 * (sZ[a] + sZ[b])
                angle = self._TWO_PI * self._alpha["YY"] * beta * mix
                qml.PauliRot(theta=angle, wires=[a, b], pauli_word="YY")

            # 3) Long-range XX with far offset (parity alternation for sum/diff)
            pairs_xx = self._unique_pairs(n=n, offset=d_far, start=1)
            use_diff = (p % 2 == 0)
            for a, b in pairs_xx:
                idx_a = self._logical_idx(wire=a, p=p)
                idx_b = self._logical_idx(wire=b, p=p)
                beta = 0.5 * (
                    self._delta_for("XX", idx_a) + self._delta_for("XX", idx_b)
                )
                if use_diff:
                    mix = 0.5 * (sX[a] - sX[b])
                else:
                    mix = 0.5 * (sX[a] + sX[b])
                angle = self._TWO_PI * self._alpha["XX"] * beta * mix
                qml.PauliRot(theta=angle, wires=[a, b], pauli_word="XX")

            # 4) Single-qubit RX-RZ and small RY bias per wire
            for w in range(n):
                idx = self._logical_idx(wire=w, p=p)
                theta_x = self._TWO_PI * self._alpha["X"] * self._delta_for("X", idx) * sX[w]
                theta_z = self._TWO_PI * self._alpha["Z"] * self._delta_for("Z", idx) * sZ[w]
                qml.RX(phi=theta_x, wires=w)
                qml.RZ(phi=theta_z, wires=w)
                qml.RX(phi=theta_x, wires=w)
                qml.RY(phi=self._RY_BIAS, wires=w)
