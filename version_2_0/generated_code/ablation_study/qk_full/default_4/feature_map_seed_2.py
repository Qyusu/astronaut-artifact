import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, List
import pennylane as qml


class CWiSEFeatureMap(BaseFeatureMap):
    """CWiSE: Circulant-Window Reuploading with iSWAP Entanglers.

    Encodes 80-D inputs via overlapping circulant windows using complementary RY/RZ
    summaries per qubit, followed by an XX+YY entangling ladder equivalent to an
    iSWAP evolution exp(i*phi*(XX+YY)) with fixed angle.

    Args:
        n_qubits (int): number of qubits.
        window_size (Optional[int], optional): s, number of features per window. If None, uses ceil(80/(2*Q)).
        stride (Optional[int], optional): Δ, shift of the circulant base per layer. If None, uses ceil(window_size/2).
        layers (Optional[int], optional): number of reuploading layers L. If None, chosen by coverage rule L*Q*s >= 80*r.
        repetition (int, optional): r, target average coverage per feature. Default 2.
        encode_scale_y (float, optional): multiplier on RY angle before π. Default 1.0.
        encode_scale_z (float, optional): multiplier on RZ angle before 2π. Default 1.0.
        entangler_angle (float, optional): phi in exp(i*phi*(XX+YY)). Default π/4.
        permute_neighbors (bool, optional): apply brickwork SWAPs after each layer to vary couplings. Default True.
        center_data (bool, optional): center input as x-0.5 prior to encoding. Default True.
    """

    FEATURE_DIM: int = 80

    def __init__(
        self,
        n_qubits: int,
        window_size: Optional[int] = None,
        stride: Optional[int] = None,
        layers: Optional[int] = None,
        repetition: int = 2,
        encode_scale_y: float = 1.0,
        encode_scale_z: float = 1.0,
        entangler_angle: float = math.pi / 4,
        permute_neighbors: bool = True,
        center_data: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # Core hyperparameters
        self.n_qubits: int = n_qubits
        self.window_size: int = int(
            math.ceil(self.FEATURE_DIM / (2 * max(1, n_qubits))) if window_size is None else max(1, int(window_size))
        )
        self.stride: int = int(math.ceil(self.window_size / 2)) if stride is None else max(1, int(stride))
        self.repetition: int = max(1, int(repetition))
        self.encode_scale_y: float = float(encode_scale_y)
        self.encode_scale_z: float = float(encode_scale_z)
        self.entangler_angle: float = float(entangler_angle)
        self.permute_neighbors: bool = bool(permute_neighbors)
        self.center_data: bool = bool(center_data)

        # Determine number of layers by coverage if not provided: L*Q*s >= 80*r
        if layers is None:
            denom = max(1, self.n_qubits * self.window_size)
            self.layers: int = max(1, math.ceil(self.FEATURE_DIM * self.repetition / denom))
        else:
            self.layers: int = max(1, int(layers))

        # Precompute coefficient pattern c_i in {±1} using a Sylvester-Hadamard row
        self._c: np.ndarray = self._build_sign_pattern(self.FEATURE_DIM)

        # Entangler parameters: IsingXX/YY use exp(-i*phi/2 * (XX or YY))
        # We want exp(i*ang*(XX+YY)) => set phi_xx = phi_yy = -2*ang
        self._phi_xx: float = -2.0 * self.entangler_angle
        self._phi_yy: float = -2.0 * self.entangler_angle

    def _build_sign_pattern(self, feature_dim: int) -> np.ndarray:
        """Construct a deterministic ±1 pattern using a Sylvester-Hadamard row.
        We use order N=2^k >= feature_dim and pick a mid-frequency row (index N//3).
        """
        N = 1 << int(math.ceil(math.log2(max(1, feature_dim))))
        H = np.array([[1]], dtype=np.int8)
        while H.shape[0] < N:
            H = np.block([[H, H], [H, -H]])
        row_index = max(1, N // 3)  # avoid the all-ones row
        c = H[row_index % N, :feature_dim].astype(np.float64)
        c[c == 0] = 1.0
        return np.sign(c)

    def _window_indices(self, start: int, size: int, feature_dim: int) -> List[int]:
        return [((start + k) % feature_dim) for k in range(size)]

    def _entangle_iswap_ladder(self) -> None:
        """Apply exp(i*phi*(XX+YY)) on a ring via IsingXX and IsingYY pairs."""
        if self.n_qubits < 2:
            return
        for q in range(self.n_qubits):
            i = q
            j = (q + 1) % self.n_qubits
            qml.IsingXX(phi=self._phi_xx, wires=[i, j])
            qml.IsingYY(phi=self._phi_yy, wires=[i, j])

    def _permute_layer(self, layer_index: int) -> None:
        if not self.permute_neighbors or self.n_qubits < 2:
            return
        # Brickwork SWAPs to reshuffle logical neighbors across rounds
        if layer_index % 2 == 0:
            # swap (0,1), (2,3), ...
            for q in range(0, self.n_qubits - 1, 2):
                qml.SWAP(wires=[q, q + 1])
        else:
            # swap (1,2), (3,4), ...
            for q in range(1, self.n_qubits - 1, 2):
                qml.SWAP(wires=[q, q + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the CWiSE feature map.
        The input data is a sample of MNIST image data compressed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare input vector length 80
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] < self.FEATURE_DIM:
            x = np.pad(x, (0, self.FEATURE_DIM - x.shape[0]), mode="constant", constant_values=0.0)
        elif x.shape[0] > self.FEATURE_DIM:
            x = x[: self.FEATURE_DIM]

        x_eff = x - 0.5 if self.center_data else x

        # Reuploading rounds
        for l in range(self.layers):
            base = (l * self.stride) % self.FEATURE_DIM

            # Per-qubit windowed summaries and encoders
            for q in range(self.n_qubits):
                start_idx = (base + q * self.window_size) % self.FEATURE_DIM
                idxs = self._window_indices(start=start_idx, size=self.window_size, feature_dim=self.FEATURE_DIM)

                # Mean over window and signed mean over window
                mean_y = float(np.sum(x_eff[idxs]) / self.window_size)
                mean_z = float(np.sum(self._c[idxs] * x_eff[idxs]) / self.window_size)

                theta_y = math.pi * self.encode_scale_y * mean_y
                theta_z = 2.0 * math.pi * self.encode_scale_z * mean_z

                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # iSWAP-style entangling ladder on a ring
            self._entangle_iswap_ladder()

            # Optional SWAP permutation to vary coupling graph across layers
            self._permute_layer(layer_index=l)
