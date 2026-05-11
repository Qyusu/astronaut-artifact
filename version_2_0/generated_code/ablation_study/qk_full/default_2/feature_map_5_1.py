import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List


class PH2HLRSMPBv5FeatureMap(BaseFeatureMap):
    """PH2H-LRSM-PB v5 feature map.

    Design highlights:
    - Two Walsh-Hadamard "heads" (spectral-safe rows) feed Z and X encoders.
    - Normalized ancilla mixer RX with deterministic scale (no training dependency needed).
    - Layered ring entanglers and SWAP-based permutation barriers.
    - Works for any n_qubits; the last qubit is used as ancilla when enabled.

    Args:
        n_qubits (int): number of qubits.
        depth (int, optional): number of encoding layers. Defaults to 3.
        gamma (float, optional): global scale for Z-encodings. Defaults to np.pi.
        eta (float, optional): global scale for X-encodings. Defaults to np.pi/2.
        delta (Optional[float], optional): ancilla scaling. If None, sets to (pi/4)/std with std≈1/sqrt(12), i.e., (pi/4)*sqrt(12). Defaults to None.
        use_ancilla (Optional[bool], optional): if None, enabled when n_qubits>=2, else user-specified. Defaults to None.
        permute (bool, optional): enable SWAP permutation barrier after each layer. Defaults to True.
    """

    # Fixed constants and structural choices (not exposed as __init__ args)
    _FEATURE_DIM: int = 80
    _HEAD_SIZE: int = 128  # size of the Sylvester-Hadamard used (power of two >= 80)
    _ROW_STRIDE_Z: int = 11  # co-prime with 128 -> permutation
    _ROW_STRIDE_X: int = 37  # co-prime with 128 -> permutation
    _ANCILLA_ROW_INDEX: int = 13  # deterministic row for ancilla linear form

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        gamma: float = float(np.pi),
        eta: float = float(np.pi / 2.0),
        delta: Optional[float] = None,
        use_ancilla: Optional[bool] = None,
        permute: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.permute: bool = bool(permute)

        # ancilla enablement and scaling
        if use_ancilla is None:
            self.use_ancilla: bool = self.n_qubits >= 2
        else:
            self.use_ancilla: bool = bool(use_ancilla)
        # Default delta targeting empirical std ≈ pi/4 under x in [0,1]^80 with centering by 0.5
        # std of normalized linear form is ~ 1/sqrt(12)
        if delta is None:
            self.delta: float = float((np.pi / 4.0) * np.sqrt(12.0))
        else:
            self.delta: float = float(delta)

        # Precompute Walsh-Hadamard rows (int8) restricted to first 80 columns for efficiency
        H_full = self._hadamard(self._HEAD_SIZE)  # shape (128,128), entries in {+1,-1}
        self._H_rows80: np.ndarray = H_full[:, : self._FEATURE_DIM].astype(np.int8, copy=False)
        # Precompute row index sequences for the two heads (permutations via LCG-like strides)
        self._rows_z: List[int] = [((i * self._ROW_STRIDE_Z + 7) % self._HEAD_SIZE) for i in range(self._HEAD_SIZE)]
        self._rows_x: List[int] = [((i * self._ROW_STRIDE_X + 3) % self._HEAD_SIZE) for i in range(self._HEAD_SIZE)]
        # Cache constants
        self._sqrt_dim: float = float(np.sqrt(self._FEATURE_DIM))

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Defensive casting and centering to stabilize scales
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._FEATURE_DIM:
            # If dimension mismatches, pad or truncate deterministically
            if x.shape[0] < self._FEATURE_DIM:
                pad = np.zeros(self._FEATURE_DIM - x.shape[0], dtype=float)
                x = np.concatenate([x, pad])
            else:
                x = x[: self._FEATURE_DIM]
        x_centered = x - 0.5  # center to zero mean over [0,1]

        wires_all = list(range(self.n_qubits))
        if self.use_ancilla and self.n_qubits >= 1:
            anc_wire = wires_all[-1]
            work_wires = wires_all[:-1]
        else:
            anc_wire = None
            work_wires = wires_all
        n_work = len(work_wires)

        # Initial basis spread
        if n_work > 0:
            for w in work_wires:
                qml.Hadamard(wires=w)

        # Precompute ancilla linear form once (normalized)
        if anc_wire is not None:
            s_anc = self._linear_form(self._H_rows80[self._ANCILLA_ROW_INDEX], x_centered)
            phi = self.delta * s_anc
        else:
            phi = 0.0

        for layer in range(self.depth):
            # Ancilla mixer and light coupling into the work register
            if anc_wire is not None:
                qml.RX(phi=phi, wires=anc_wire)
                if n_work > 0:
                    # Couple ancilla to a rotating work target (spectral-safe CZ)
                    target = work_wires[layer % n_work]
                    qml.CZ(wires=[anc_wire, target])

            # Z-head encoding
            if n_work > 0:
                for i, w in enumerate(work_wires):
                    row_idx = self._rows_z[(layer * n_work + i) % self._HEAD_SIZE]
                    s = self._linear_form(self._H_rows80[row_idx], x_centered)
                    theta_z = (self.gamma / float(layer + 1)) * s
                    qml.RZ(phi=theta_z, wires=w)

            # Ring entangler over work qubits (CZ ring)
            if n_work > 1:
                for i in range(n_work):
                    qml.CZ(wires=[work_wires[i], work_wires[(i + 1) % n_work]])

            # Basis toggle (H2H mid-layer)
            if n_work > 0:
                for w in work_wires:
                    qml.Hadamard(wires=w)

            # X-head encoding
            if n_work > 0:
                for i, w in enumerate(work_wires):
                    row_idx = self._rows_x[(layer * n_work + i) % self._HEAD_SIZE]
                    s = self._linear_form(self._H_rows80[row_idx], x_centered)
                    theta_x = (self.eta / float(layer + 1)) * s
                    qml.RX(phi=theta_x, wires=w)

            # Permutation barrier via SWAP network (odd-even)
            if self.permute and n_work > 1:
                start = layer % 2
                for i in range(start, n_work - 1, 2):
                    qml.SWAP(wires=[work_wires[i], work_wires[i + 1]])

    # -------------------------
    # Helper methods
    # -------------------------
    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        """Construct Sylvester-Hadamard matrix of size n (power of two). Values in {+1,-1}."""
        if n & (n - 1) != 0:
            raise ValueError("Hadamard size must be a power of two.")
        H = np.array([[1]], dtype=np.int8)
        base = np.array([[1, 1], [1, -1]], dtype=np.int8)
        m = 1
        while m < n:
            H = np.kron(H, base)
            m *= 2
        return H

    def _linear_form(self, signs_row: np.ndarray, x_centered: np.ndarray) -> float:
        """Compute normalized linear form s = (signs_row dot x_centered)/sqrt(d)."""
        # signs_row in {+1,-1}^(80), x_centered in R^(80)
        return float(np.dot(signs_row.astype(float), x_centered) / self._sqrt_dim)
