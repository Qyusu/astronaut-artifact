import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional
import pennylane as qml


class WHIPFeatureMap(BaseFeatureMap):
    """WHIP: Walsh–Hadamard Interference Phase Map.

    Deterministic orthogonal linear projections of 80-D inputs via Walsh–Hadamard rows,
    converted to phases with RZ, mixed with a fixed ZZ ring and RX(π/2) per layer.

    Design defaults target n_qubits=10 on a noiseless simulator but work for any qubit count.

    Args:
        n_qubits (int): number of qubits
        layers (Optional[int], optional): number of reuploading layers. If None, uses ceil(80 / n_qubits).
        encode_scale (float, optional): global scaling of encoded phase before 2π. Default 1.0.
        entangler_angle (float, optional): ζ in the ZZ entangler e^{-i (2ζ)/2 Z⊗Z}. Default π/4.
        rx_angle (float, optional): RX mixing angle per layer. Default π/2.
        center_data (bool, optional): center input as x - 0.5 before projection. Default True.

    Example:
        fm = WHIPFeatureMap(n_qubits=10)
    """

    # fixed design constants
    FEATURE_DIM: int = 80

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        encode_scale: float = 1.0,
        entangler_angle: float = math.pi / 4,
        rx_angle: float = math.pi / 2,
        center_data: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, math.ceil(self.FEATURE_DIM / n_qubits) if layers is None else int(layers))
        self.encode_scale: float = float(encode_scale)
        self.entangler_angle: float = float(entangler_angle)  # ζ
        self.rx_angle: float = float(rx_angle)
        self.center_data: bool = bool(center_data)

        # Derived/precomputed quantities
        self._zz_phi: float = 2.0 * self.entangler_angle  # IsingZZ uses exp(-i phi/2 Z⊗Z)
        self._codebook_rows: np.ndarray = self._build_codebook_rows(
            rows_needed=self.layers * self.n_qubits,
            feature_dim=self.FEATURE_DIM,
        )

    def _build_codebook_rows(self, rows_needed: int, feature_dim: int) -> np.ndarray:
        """Build the first `rows_needed` Walsh–Hadamard-like ±1 rows (length=feature_dim).
        Uses a Sylvester-type Hadamard of order N=2^k >= feature_dim and truncates to feature_dim.
        Rows are normalized by sqrt(feature_dim).
        """
        # Next power-of-two order
        N: int = 1 << int(math.ceil(math.log2(max(1, feature_dim))))
        # Sylvester construction
        H = np.array([[1]], dtype=np.int8)
        while H.shape[0] < N:
            H = np.block([[H, H], [H, -H]])
        # Select required rows and truncate to feature_dim columns
        idx = np.arange(rows_needed) % N
        W = H[idx, :feature_dim].astype(np.float64)
        W /= math.sqrt(feature_dim)
        return W  # shape: (rows_needed, feature_dim)

    def _entangle_ring(self) -> None:
        """Apply a ZZ ring entangler with fixed strength."""
        if self.n_qubits < 2:
            return
        for q in range(self.n_qubits):
            i = q
            j = (q + 1) % self.n_qubits
            qml.IsingZZ(phi=self._zz_phi, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare input vector of length 80
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] < self.FEATURE_DIM:
            # zero-pad if shorter
            pad = self.FEATURE_DIM - x.shape[0]
            x = np.pad(x, (0, pad), mode="constant", constant_values=0.0)
        elif x.shape[0] > self.FEATURE_DIM:
            # truncate if longer
            x = x[: self.FEATURE_DIM]

        # Optionally center to reduce DC and bound phases within [-pi, pi]
        x_eff = x - 0.5 if self.center_data else x

        # Layered WHIP pattern
        for l in range(self.layers):
            # 1) Hadamards
            for q in range(self.n_qubits):
                qml.Hadamard(wires=q)

            # 2) Per-qubit phase encoding via RZ with orthogonal projections
            row_start = l * self.n_qubits
            row_end = row_start + self.n_qubits
            rows = self._codebook_rows[row_start:row_end]  # shape (n_qubits, 80)
            # phases: phi_q = 2π * encode_scale * <w_q, x_eff>
            phis = 2.0 * math.pi * self.encode_scale * (rows @ x_eff)
            for q in range(self.n_qubits):
                qml.RZ(phi=float(phis[q]), wires=q)

            # 3) ZZ ring entangler
            self._entangle_ring()

            # 4) Non-commuting mixer
            for q in range(self.n_qubits):
                qml.RX(phi=self.rx_angle, wires=q)
