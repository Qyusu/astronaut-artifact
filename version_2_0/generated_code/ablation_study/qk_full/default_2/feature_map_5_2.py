import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List


class PH2HLRSMDualMixRxRzV12FeatureMap(BaseFeatureMap):
    """PH2H-LRSM-DualMix-RxRz v1.2 feature map.

    - Two spectral-safe heads (Walsh-Hadamard rows) drive RZ and RX encoders.
    - Dual ancilla mixers: RX-based amplitude mix and RZ-based phase mix (merged if only one ancilla available).
    - Ring entanglers (CZ), basis toggles (H), and SWAP permutation barriers per layer.
    - Works for any number of qubits; last two wires are used as ancillae when available.

    Args:
        n_qubits (int): number of qubits.
        depth (int, optional): encoding depth (number of macro-layers). Defaults to 4.
        gamma (float, optional): global scale for Z encodings. Defaults to np.pi.
        eta (float, optional): global scale for X encodings. Defaults to np.pi/2.
        delta1 (Optional[float], optional): ancilla RX mixer scale. If None, set to (pi/4)*sqrt(12). Defaults to None.
        delta2 (Optional[float], optional): ancilla RZ mixer scale. If None, set to (pi/4)*sqrt(12). Defaults to None.
        use_dual_ancilla (Optional[bool], optional): enable two ancillae if available; if None, auto. Defaults to None.
        permute (bool, optional): enable odd-even SWAP barrier after each layer. Defaults to True.
        layer_decay (float, optional): per-layer decay exponent for angles (1/(layer+1)^layer_decay). Defaults to 1.0.
    """

    # Fixed map constants
    _FEATURE_DIM: int = 80
    _H_SIZE: int = 128  # Sylvester-Hadamard size (power of two >= 80)
    _ROW_STRIDE_Z: int = 29  # co-prime with 128
    _ROW_STRIDE_X: int = 73  # co-prime with 128
    _ANC_ROW_1: int = 17
    _ANC_ROW_2: int = 53

    def __init__(
        self,
        n_qubits: int,
        depth: int = 4,
        gamma: float = float(np.pi),
        eta: float = float(np.pi / 2.0),
        delta1: Optional[float] = None,
        delta2: Optional[float] = None,
        use_dual_ancilla: Optional[bool] = None,
        permute: bool = True,
        layer_decay: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.permute: bool = bool(permute)
        self.layer_decay: float = float(layer_decay)

        # Default ancilla scales targeting std(phi) ~ pi/4 under centered Uniform[−0.5,0.5]
        default_delta = float((np.pi / 4.0) * np.sqrt(12.0))
        self.delta1: float = float(default_delta if delta1 is None else delta1)
        self.delta2: float = float(default_delta if delta2 is None else delta2)

        # Dual ancilla policy
        if use_dual_ancilla is None:
            self.use_dual_ancilla: bool = self.n_qubits >= 3
        else:
            self.use_dual_ancilla: bool = bool(use_dual_ancilla)

        # Precompute Hadamard rows (int8) restricted to first 80 columns
        H_full = self._hadamard(self._H_SIZE)
        self._H_rows80: np.ndarray = H_full[:, : self._FEATURE_DIM].astype(np.int8, copy=False)
        # Row schedules (deterministic permutations)
        self._rows_z: List[int] = [((i * self._ROW_STRIDE_Z + 5) % self._H_SIZE) for i in range(self._H_SIZE)]
        self._rows_x: List[int] = [((i * self._ROW_STRIDE_X + 9) % self._H_SIZE) for i in range(self._H_SIZE)]
        self._sqrt_dim: float = float(np.sqrt(self._FEATURE_DIM))

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare and center features
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._FEATURE_DIM:
            if x.shape[0] < self._FEATURE_DIM:
                x = np.pad(x, (0, self._FEATURE_DIM - x.shape[0]))
            else:
                x = x[: self._FEATURE_DIM]
        x_c = x - 0.5

        wires_all = list(range(self.n_qubits))
        # Determine ancilla/work allocation
        if self.use_dual_ancilla and self.n_qubits >= 3:
            anc_x = wires_all[-1]   # RX mixer ancilla
            anc_z = wires_all[-2]   # RZ mixer ancilla
            work_wires = wires_all[:-2]
        elif self.n_qubits >= 2:
            anc_x = wires_all[-1]
            anc_z = anc_x  # reuse single ancilla for both mixers
            work_wires = wires_all[:-1]
        else:
            anc_x = None
            anc_z = None
            work_wires = wires_all
        n_work = len(work_wires)

        # Initial spread
        for w in work_wires:
            qml.Hadamard(wires=w)

        # Precompute ancilla phases (normalized linear forms)
        phi1 = self.delta1 * self._linear_form(self._H_rows80[self._ANC_ROW_1], x_c)
        phi2 = self.delta2 * self._linear_form(self._H_rows80[self._ANC_ROW_2], x_c)

        for layer in range(self.depth):
            decay = 1.0 / float(layer + 1) ** self.layer_decay

            # Ancilla mixers and couplings
            if anc_x is not None:
                qml.RX(phi=phi1 * decay, wires=anc_x)
            if (anc_z is not None) and (anc_z != anc_x):
                qml.RZ(phi=phi2 * decay, wires=anc_z)
            elif anc_z is not None:
                # Single ancilla case: apply both mixers on the same wire
                qml.RZ(phi=phi2 * decay, wires=anc_z)

            if n_work > 0 and anc_x is not None:
                target = work_wires[layer % n_work]
                # Amplitude/pathway coupling and phase coupling
                qml.CNOT(wires=[anc_x, target])
                if anc_z is not None:
                    qml.CZ(wires=[anc_z, target])

            # Z-head encodings (RZ)
            for i, w in enumerate(work_wires):
                r_idx = self._rows_z[(layer * n_work + i) % self._H_SIZE]
                s = self._linear_form(self._H_rows80[r_idx], x_c)
                qml.RZ(phi=self.gamma * decay * s, wires=w)

            # Ring entangler (CZ)
            if n_work > 1:
                for i in range(n_work):
                    qml.CZ(wires=[work_wires[i], work_wires[(i + 1) % n_work]])

            # Basis toggle
            for w in work_wires:
                qml.Hadamard(wires=w)

            # X-head encodings (RX)
            for i, w in enumerate(work_wires):
                r_idx = self._rows_x[(layer * n_work + i) % self._H_SIZE]
                s = self._linear_form(self._H_rows80[r_idx], x_c)
                qml.RX(phi=self.eta * decay * s, wires=w)

            # Permutation barrier via odd-even SWAPs
            if self.permute and n_work > 1:
                start = layer % 2
                for i in range(start, n_work - 1, 2):
                    qml.SWAP(wires=[work_wires[i], work_wires[i + 1]])

    # Helpers
    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        if n & (n - 1) != 0:
            raise ValueError("Hadamard size must be a power of two.")
        H = np.array([[1]], dtype=np.int8)
        base = np.array([[1, 1], [1, -1]], dtype=np.int8)
        m = 1
        while m < n:
            H = np.kron(H, base)
            m <<= 1
        return H

    def _linear_form(self, signs_row: np.ndarray, x_centered: np.ndarray) -> float:
        return float(np.dot(signs_row.astype(float), x_centered) / self._sqrt_dim)
