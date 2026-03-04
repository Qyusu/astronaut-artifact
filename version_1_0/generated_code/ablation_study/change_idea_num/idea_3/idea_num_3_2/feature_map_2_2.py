import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualScaleHybridMultiAngleMap(BaseFeatureMap):
    """Dual-Scale Hybrid Multi-Angle Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning it into two groups:
    the top 40 components (high variance) and the bottom 40 components (low variance).
    For each of the n_qubits (default 10), two non-trainable linear projections are computed using fixed
    weight vectors:
        - The high-variance projection (w_i) determines an RY rotation scaled by high_rot_scale (default π),
          i.e., RY(π * (w_i^T x_H)).
        - The low-variance projection (v_i) determines a subsequent RY rotation scaled by low_rot_scale (default 2π),
          i.e., RY(2π * (v_i^T x_L)).
    After these rotations, the qubits are divided into two groups (first half and second half) and are
    interconnected through a complete bipartite entanglement pattern using controlled-phase (CZ) gates.
    A classical calibration phase can be incorporated externally to fine-tune the fixed scaling factors
    based on hardware noise characteristics.

    Hyperparameters:
        n_qubits (int): Number of qubits (default: 10).
        high_rot_scale (float): Scaling factor for the high-variance rotation (default: π).
        low_rot_scale (float): Scaling factor for the low-variance rotation (default: 2π).
        high_weights (np.ndarray): Weight matrix for high variance features, with shape (n_qubits, 40).
                                   If None, weights are randomly generated in the range [-1, 1].
        low_weights (np.ndarray): Weight matrix for low variance features, with shape (n_qubits, 40).
                                  If None, weights are randomly generated in the range [-1, 1].
    """

    def __init__(self, n_qubits: int = 10, high_rot_scale: float = np.pi, low_rot_scale: float = 2 * np.pi,
                 high_weights: np.ndarray = None, low_weights: np.ndarray = None) -> None:
        """Initialize the Dual-Scale Hybrid Multi-Angle Map feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            high_rot_scale (float): Scaling factor for high-variance rotation (default: π).
            low_rot_scale (float): Scaling factor for low-variance rotation (default: 2π).
            high_weights (np.ndarray): Weight matrix for high variance features, shape (n_qubits, 40).
                If None, weights are randomly generated in the range [-1, 1].
            low_weights (np.ndarray): Weight matrix for low variance features, shape (n_qubits, 40).
                If None, weights are randomly generated in the range [-1, 1].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.high_rot_scale = high_rot_scale
        self.low_rot_scale = low_rot_scale

        # Initialize weight matrices for the two projections
        if high_weights is None:
            self.high_weights = np.random.uniform(low=-1.0, high=1.0, size=(n_qubits, 40))
        else:
            if high_weights.shape != (n_qubits, 40):
                raise ValueError(f"high_weights must have shape ({n_qubits}, 40), but got {high_weights.shape}.")
            self.high_weights = high_weights

        if low_weights is None:
            self.low_weights = np.random.uniform(low=-1.0, high=1.0, size=(n_qubits, 40))
        else:
            if low_weights.shape != (n_qubits, 40):
                raise ValueError(f"low_weights must have shape ({n_qubits}, 40), but got {low_weights.shape}.")
            self.low_weights = low_weights

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Scale Hybrid Multi-Angle Map.

        The 80-dimensional input vector x is partitioned into two parts:
            - x_H: the top 40 components (high variance)
            - x_L: the bottom 40 components (low variance)
        For each qubit i, two rotations are applied sequentially:
            1. RY(high_rot_scale * (w_i^T x_H))
            2. RY(low_rot_scale * (v_i^T x_L))
        After applying the rotations to all qubits, they are divided into two groups (first half and second half)
        and entangled via a complete bipartite pattern using CZ gates.

        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Partition the input vector
        x_high = x[:40]
        x_low = x[40:]

        # Apply dual-scale rotations on each qubit
        for i in range(self.n_qubits):
            # Compute the rotation angles using the fixed weight vectors
            angle_high = self.high_rot_scale * np.dot(self.high_weights[i], x_high)
            angle_low = self.low_rot_scale * np.dot(self.low_weights[i], x_low)
            
            # Apply RY rotations sequentially on qubit i
            qml.RY(phi=angle_high, wires=i)
            qml.RY(phi=angle_low, wires=i)

        # Divide qubits into two groups for complete bipartite entanglement
        group1 = list(range(self.n_qubits // 2))
        group2 = list(range(self.n_qubits // 2, self.n_qubits))

        # Apply CZ gates between every qubit in group1 and every qubit in group2
        for i in group1:
            for j in group2:
                qml.CZ(wires=[i, j])
