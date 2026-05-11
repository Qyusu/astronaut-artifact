import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, sqrt
from typing import Optional, List


class TriCycleLinSDConnFeatureMap(BaseFeatureMap):
    """TriCycle‑Lin‑SD‑Conn feature map (n-adaptive, connectivity-aware).

    Design:
    - Strict linear, non-trainable embedding: angles are linear forms of x in [0,1]^80.
    - Tri-cycle over two-body channels: XX, YY, ZX.
    - Two micro-steps per cycle: (S) single-qubit RX/RZ encodings, (D) two-qubit entanglers.
    - Connectivity-aware long-range matchings with bounded per-node degree.

    Defaults target strong performance for n_qubits=10 and scale to any n.

    Args:
        n_qubits (int): number of qubits.
        cycles (int, optional): number of Tri-cycles (depth). Default: 3.
        delta_max (int, optional): per-node long-range degree cap (excluding nearest neighbor).
            Controls number of distinct long-range offsets used. Default: 4.
        include_long_range (bool, optional): include long-range couplings. Default: True.
        long_range_max_offset (int, optional): max offset considered for D_pool selection. Default: 15.
        s_tile (int, optional): feature tiling stride across cycles/wires; kept coprime to 80 when possible.
            Default: 7 (gcd(80,7)=1).
        # Angle strengths (alpha) for theta = 2*pi*alpha*ell(x):
        alpha_X (Optional[float]): single-qubit X channel strength. Default: 1/8.
        alpha_Z (Optional[float]): single-qubit Z channel strength. Default: sqrt(2)/8.
        alpha_xx (Optional[float]): two-qubit XX strength. Default: sqrt(2)/8.
        alpha_yy (Optional[float]): two-qubit YY strength. Default: phi/16 with phi=(1+sqrt(5))/2.
        alpha_zx (Optional[float]): two-qubit ZX strength. Default: 1/8.
    """

    def __init__(
        self,
        n_qubits: int,
        cycles: int = 3,
        delta_max: int = 4,
        include_long_range: bool = True,
        long_range_max_offset: int = 15,
        s_tile: int = 7,
        alpha_X: Optional[float] = None,
        alpha_Z: Optional[float] = None,
        alpha_xx: Optional[float] = None,
        alpha_yy: Optional[float] = None,
        alpha_zx: Optional[float] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.cycles: int = int(cycles)
        self.delta_max: int = int(max(0, delta_max))
        self.include_long_range: bool = bool(include_long_range)
        self.long_range_max_offset: int = int(max(2, long_range_max_offset))
        self.s_tile: int = int(max(1, s_tile))

        # angle strengths (fixed non-trainable defaults)
        phi = (1.0 + sqrt(5.0)) / 2.0
        self.alpha_X: float = float(1.0 / 8.0) if alpha_X is None else float(alpha_X)
        self.alpha_Z: float = float(sqrt(2.0) / 8.0) if alpha_Z is None else float(alpha_Z)
        self.alpha_xx: float = float(sqrt(2.0) / 8.0) if alpha_xx is None else float(alpha_xx)
        self.alpha_yy: float = float(phi / 16.0) if alpha_yy is None else float(alpha_yy)
        self.alpha_zx: float = float(1.0 / 8.0) if alpha_zx is None else float(alpha_zx)

        # precompute n-adaptive quantities
        self.M_features: int = 80  # PCA output dimension
        self.two_pi: float = 2.0 * np.pi
        self.lambda_zx: float = sqrt(2.0) / 2.0

        # n-adaptive computed values (not directly used for measurements, but to guide topology)
        self.L_base: int = int(np.ceil(self.M_features / (2 * max(1, self.n_qubits))))
        self.P_star: int = int(self.M_features // gcd(self.M_features, 2 * max(1, self.n_qubits) * self.L_base))

        # D_pool: pick up to k long-range offsets, coprime with n, excluding NN and symmetric duplicates
        if self.include_long_range:
            self.long_range_offsets: List[int] = self._select_long_range_offsets()
        else:
            self.long_range_offsets = []

    # ------------------------ helpers ------------------------
    def _select_long_range_offsets(self) -> List[int]:
        n = self.n_qubits
        if n <= 2:
            return []
        # candidate offsets in [2..min(n-1, max_offset)]
        max_off = min(self.long_range_max_offset, n - 1)
        cand: List[int] = []
        seen = set()
        for d in range(2, max_off + 1):
            if gcd(d, n) != 1:
                continue
            b = min(d, n - d)
            if b == 1 or b in seen:
                continue
            # prefer odd b when n even to reduce overlapping patterns
            if (n % 2 == 0) and (b % 2 == 0):
                continue
            seen.add(b)
            cand.append(b)
        cand.sort()
        # degree cap: we add at most (delta_max) long-range edges per node over all offsets,
        # but each offset contributes at most 1 matching per layer; keep up to delta_max
        k = max(0, self.delta_max)
        return cand[:k]

    def _idx_single(self, i: int, c: int, shift: int) -> int:
        # feature index for single-qubit channels; stride s_tile and small shift
        return (i + c * self.s_tile + shift) % self.M_features

    def _idx_pair(self, i: int, j: int, c: int, shift: int) -> int:
        # feature index used in pairwise linear forms
        return (i + j + c * self.s_tile + shift) % self.M_features

    def _theta_single(self, x: np.ndarray, i: int, c: int) -> tuple[float, float]:
        # angles for RZ and RX: theta = 2*pi*alpha*ell(x), with ell(x)=x_k
        kz = self._idx_single(i=i, c=c, shift=0)
        kx = self._idx_single(i=i, c=c, shift=13)
        th_z = self.two_pi * self.alpha_Z * float(x[kz])
        th_x = self.two_pi * self.alpha_X * float(x[kx])
        return th_z, th_x

    def _theta_xx(self, x: np.ndarray, i: int, j: int, c: int) -> float:
        # ell(x) = (x_i - x_j)/2 (indices remapped to 80-D space)
        ki = self._idx_pair(i=i, j=j, c=c, shift=0)
        kj = self._idx_pair(i=i, j=j, c=c, shift=7)
        ell = 0.5 * (float(x[ki]) - float(x[kj]))
        return self.two_pi * self.alpha_xx * ell

    def _theta_yy(self, x: np.ndarray, i: int, j: int, c: int) -> float:
        # ell(x) = (x_i + x_j)/2
        ki = self._idx_pair(i=i, j=j, c=c, shift=3)
        kj = self._idx_pair(i=i, j=j, c=c, shift=19)
        ell = 0.5 * (float(x[ki]) + float(x[kj]))
        return self.two_pi * self.alpha_yy * ell

    def _theta_zx(self, x: np.ndarray, i: int, j: int, c: int) -> float:
        # ell(x) = (x_i + lambda x_j)/2 with lambda=sqrt(2)/2
        ki = self._idx_pair(i=i, j=j, c=c, shift=11)
        kj = self._idx_pair(i=i, j=j, c=c, shift=5)
        ell = 0.5 * (float(x[ki]) + self.lambda_zx * float(x[kj]))
        return self.two_pi * self.alpha_zx * ell

    def _apply_zx(self, theta: float, wz: int, wx: int) -> None:
        # Implement e^{-i theta/2 Z⊗X} via H on X-wire then ZZ(theta) then H
        qml.Hadamard(wires=wx)
        qml.IsingZZ(phi=theta, wires=[wz, wx])
        qml.Hadamard(wires=wx)

    # ---------------------- feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Build the TriCycle‑Lin‑SD‑Conn quantum circuit.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0.0, 1.0].
        """
        n = self.n_qubits
        if n <= 0:
            return
        x = np.asarray(x, dtype=float)
        M = self.M_features
        if x.shape[0] != M:
            # simple defensive fallback: tile/crop to 80
            if x.size < M:
                reps = int(np.ceil(M / max(1, x.size)))
                x = np.tile(x, reps)[:M]
            else:
                x = x[:M]

        for c in range(self.cycles):
            # Micro-step S: single-qubit encodings (RZ then RX)
            for i in range(n):
                th_z, th_x = self._theta_single(x=x, i=i, c=c)
                qml.RZ(phi=th_z, wires=i)
                qml.RX(phi=th_x, wires=i)

            # Micro-step D: two-qubit entanglers, channel chosen by cycle
            if n >= 2:
                channel = c % 3  # 0: XX, 1: YY, 2: ZX

                # Local nearest-neighbor ring, alternate parity for disjoint matchings
                parity = c % 2
                for i in range(parity, n, 2):
                    j = (i + 1) % n
                    if channel == 0:
                        theta = self._theta_xx(x=x, i=i, j=j, c=c)
                        qml.IsingXX(phi=theta, wires=[i, j])
                    elif channel == 1:
                        theta = self._theta_yy(x=x, i=i, j=j, c=c)
                        qml.IsingYY(phi=theta, wires=[i, j])
                    else:
                        theta = self._theta_zx(x=x, i=i, j=j, c=c)
                        self._apply_zx(theta=theta, wz=i, wx=j)

                # Long-range matchings per selected offsets (bounded by delta_max)
                if self.include_long_range and self.long_range_offsets:
                    for d in self.long_range_offsets:
                        start = (c + d) % 2
                        for i in range(start, n, 2):
                            j = (i + d) % n
                            if j == i:
                                continue
                            if channel == 0:
                                theta = self._theta_xx(x=x, i=i, j=j, c=c)
                                qml.IsingXX(phi=theta, wires=[i, j])
                            elif channel == 1:
                                theta = self._theta_yy(x=x, i=i, j=j, c=c)
                                qml.IsingYY(phi=theta, wires=[i, j])
                            else:
                                theta = self._theta_zx(x=x, i=i, j=j, c=c)
                                self._apply_zx(theta=theta, wz=i, wx=j)
        # no measurements here; BaseFeatureMap manages execution
