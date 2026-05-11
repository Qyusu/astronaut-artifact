import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class TriAxisAXDECEPEV9cCalCovCayleyDiag2(BaseFeatureMap):
    """TriAxis-AXDEC-EPE v9c-CalCov-Cayley-Diag2 feature map.

    Deterministic, device-independent, linear-only encoding with echoed-palindromic
    entanglers and interleaved tri-axis scheduling. This implementation provides
    a runtime-compatible circuit using pre-tuned defaults; offline constants
    (e.g., sigma_ZZ) are set to analytically stable fallbacks.

    Args:
        n_qubits (int): number of qubits
        layers_per_axis (int, optional): number of repeated sublayers per axis (X,Y,Z).
            Controls circuit depth. Defaults to 2.
        alpha (float, optional): echo scaling coefficient used on the forward entangler.
            Defaults to 0.6.
        single_scale (float, optional): global scale for single-qubit angles. Defaults to np.pi.
        zz_scale (float, optional): global scale for ZZ entanglers. Defaults to np.pi/2.
        schedule (str, optional): 'interleaved' (default) or 'blocked' scheduling across axes.
    """

    def __init__(
        self,
        n_qubits: int,
        layers_per_axis: int = 2,
        alpha: float = 0.6,
        single_scale: float = np.pi,
        zz_scale: float = np.pi / 2.0,
        schedule: str = "interleaved",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers_per_axis: int = max(1, int(layers_per_axis))
        self.alpha: float = float(alpha)
        self.single_scale: float = float(single_scale)
        self.zz_scale: float = float(zz_scale)
        self.schedule: str = schedule if schedule in ("interleaved", "blocked") else "interleaved"

        # Deterministic per-axis shift offsets to stagger Cayley matchings
        self._axis_offsets = {"X": 0, "Y": 1, "Z": 2}
        # Axis order
        self._axes = ("X", "Y", "Z")
        # Fallback normalization for ZZ mixing (analytic sqrt(2) as per spec)
        self._sigma_min = 1e-8
        self._sigma_fallback = np.sqrt(2.0)
        # Deterministic axis strides for feature indexing (co-prime heuristics)
        self._axis_strides = {"X": 3, "Y": 5, "Z": 7}
        # Distinct pre/post matching progressions (helps avoid short cycles)
        self._pre_mul = 2
        self._post_mul = 1

    # ---------------------- helpers ----------------------
    def _next_axis(self, axis: str) -> str:
        i = self._axes.index(axis)
        return self._axes[(i + 1) % len(self._axes)]

    def _shift_for(self, axis: str, t: int, mul: int = 1) -> int:
        # cyclic shifts in [1, n_qubits-1]
        if self.n_qubits <= 1:
            return 0
        return ((mul * (t + self._axis_offsets[axis])) % (self.n_qubits - 1)) + 1

    def _cayley_matching(self, shift: int) -> List[Tuple[int, int]]:
        # Perfect matching using cyclic shift with visitation to avoid duplicates
        pairs: List[Tuple[int, int]] = []
        if self.n_qubits < 2 or shift == 0:
            return pairs
        visited = [False] * self.n_qubits
        for i in range(self.n_qubits):
            if visited[i]:
                continue
            j = (i + shift) % self.n_qubits
            if i == j or visited[j]:
                continue
            pairs.append((i, j))
            visited[i] = True
            visited[j] = True
        return pairs

    def _feature_index(self, axis: str, t: int, q: int, dim: int) -> int:
        # Deterministic, reproducible mapping from (axis, sublayer, qubit) -> feature index
        # Uses axis stride (small prime), layer and qubit to spread coverage.
        stride = self._axis_strides[axis]
        base = (self._axes.index(axis) * 9973 + t * 313 + q * stride)  # reproducible hash
        return base % dim if dim > 0 else 0

    def _std_coord(self, x: np.ndarray, idx: int) -> float:
        # Standardized coordinate s^B_k(x) with p99_B[k]=1 fallback for normalized inputs
        if idx < 0 or idx >= x.shape[0]:
            return 0.0
        return float(x[idx])  # inputs are already [0,1]

    def _single_block(self, axis: str, t: int, x: np.ndarray) -> None:
        # Apply RY, RX, RZ in fixed order; only current-axis rotation is active
        for q in range(self.n_qubits):
            dim = x.shape[0]
            idx = self._feature_index(axis=axis, t=t, q=q, dim=dim)
            s = self._std_coord(x=x, idx=idx)
            th = self.single_scale * s
            if axis == "Y":
                qml.RY(phi=th, wires=q)
                qml.RX(phi=0.0, wires=q)
                qml.RZ(phi=0.0, wires=q)
            elif axis == "X":
                qml.RY(phi=0.0, wires=q)
                qml.RX(phi=th, wires=q)
                qml.RZ(phi=0.0, wires=q)
            else:  # "Z"
                qml.RY(phi=0.0, wires=q)
                qml.RX(phi=0.0, wires=q)
                qml.RZ(phi=th, wires=q)

    def _theta_zz(self, axis_a: str, axis_b: str, t: int, q: int, r: int, x: np.ndarray) -> float:
        # theta^{ZZ} = Theta_ZZ * (s^A_i + s^B_j) / sigma_{AB}
        dim = x.shape[0]
        i_idx = self._feature_index(axis=axis_a, t=t, q=q, dim=dim)
        j_idx = self._feature_index(axis=axis_b, t=t, q=r, dim=dim)
        s_i = self._std_coord(x=x, idx=i_idx)
        s_j = self._std_coord(x=x, idx=j_idx)
        num = s_i + s_j
        sigma = self._sigma_fallback if abs(num) > self._sigma_min else self._sigma_fallback
        return self.zz_scale * (num / sigma)

    def _epe_sublayer(self, axis: str, t: int, x: np.ndarray) -> None:
        # Echoed-palindromic structure with staggered Cayley matchings and cross-axis mixing
        other = self._next_axis(axis)
        # Pre entangler with +i (alpha/2) * theta^{ZZ} ZZ  -> IsingZZ(phi_pre) where phi_pre = -alpha * theta
        shift_pre = self._shift_for(axis=axis, t=t, mul=self._pre_mul)
        for (q, r) in self._cayley_matching(shift=shift_pre):
            theta = self._theta_zz(axis_a=axis, axis_b=other, t=t, q=q, r=r, x=x)
            qml.IsingZZ(phi=-self.alpha * theta, wires=[q, r])
        # Middle single-qubit block
        self._single_block(axis=axis, t=t, x=x)
        # Post entangler with -i (1/2) * theta^{ZZ} ZZ -> IsingZZ(phi_post) where phi_post = +theta
        shift_post = self._shift_for(axis=axis, t=t, mul=self._post_mul)
        for (q, r) in self._cayley_matching(shift=shift_post):
            theta = self._theta_zz(axis_a=axis, axis_b=other, t=t, q=q, r=r, x=x)
            qml.IsingZZ(phi=theta, wires=[q, r])
        # Final single-qubit block (palindrome)
        self._single_block(axis=axis, t=t, x=x)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Defensive: ensure 1D numpy array
        x = np.asarray(x).ravel()

        if self.n_qubits <= 0:
            return

        if self.schedule == "interleaved":
            L = self.layers_per_axis
            for t in range(L):
                for axis in self._axes:
                    if t < self.layers_per_axis:
                        self._epe_sublayer(axis=axis, t=t, x=x)
        else:  # blocked
            for axis in self._axes:
                for t in range(self.layers_per_axis):
                    self._epe_sublayer(axis=axis, t=t, x=x)

        # No measurements here; mapping-only circuit.
