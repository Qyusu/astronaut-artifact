import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedUniformStage2OffsetTwoStageLadderFeatureMap(BaseFeatureMap):
    """
    Optimized Uniform Stage-2 Offset Two-Stage Ladder Feature Map.

    In this feature map, an 80-dimensional PCA-reduced MNIST input is evenly divided among the qubits,
    meaning each of the n_qubits (typically 10 for an 80-dimensional input) processes 8 features, split into two
    stages of 4 features each.

    Stage 1:
        Applies a fixed rotation sequence using the following operations on each qubit q:
            R_x(2π * x[q]),
            R_y(2π * x[q + n_qubits]),
            R_z(2π * x[q + 2*n_qubits]),
            R_x(2π * x[q + 3*n_qubits]).

    Stage 2:
        Applies an offset-perturbed rotation sequence on each qubit q as follows:
            R_y(2π * x[q + 4*n_qubits] + δ),
            R_x(2π * x[q + 5*n_qubits] + δ),
            R_z(2π * x[q + 6*n_qubits] + δ),
            R_y(2π * x[q + 7*n_qubits] + δ),
        with a uniform offset δ (default δ = 0.02 radians).

    After each stage, a ladder entangler is applied, which consists of a sequential chain of CNOT gates linking adjacent qubits,
    reinforcing strong local inter-qubit correlations.

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
        delta (float, optional): Uniform offset for Stage 2 rotations. Default is 0.02 radians.
    """

    def __init__(self, n_qubits: int, delta: float = 0.02) -> None:
        """Initialize the Optimized Uniform Stage-2 Offset Two-Stage Ladder Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            delta (float, optional): Uniform offset for Stage 2 rotations. Default is 0.02 radians.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Optimized Uniform Stage-2 Offset Two-Stage Ladder Feature Map.
        
        The 80-dimensional input data is partitioned into two stages for each qubit:
          
        Stage 1 (no offset):
            For qubit q:
                - R_x(2π * x[q])
                - R_y(2π * x[q + n_qubits])
                - R_z(2π * x[q + 2*n_qubits])
                - R_x(2π * x[q + 3*n_qubits])
        Followed by a ladder entangler (CNOT chain).
          
        Stage 2 (with offset):
            For qubit q:
                - R_y(2π * x[q + 4*n_qubits] + delta)
                - R_x(2π * x[q + 5*n_qubits] + delta)
                - R_z(2π * x[q + 6*n_qubits] + delta)
                - R_y(2π * x[q + 7*n_qubits] + delta)
        Followed by a second ladder entangler (CNOT chain).
        
        Args:
            x (np.ndarray): Input data array with shape (80,).
        
        Raises:
            ValueError: If the input data does not contain exactly 80 features.
        """
        expected_features: int = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")
        
        # ---------------- Stage 1: Fixed rotations without offset ----------------
        for q in range(self.n_qubits):
            angle_rx1: float = 2 * np.pi * x[q]                  # R_x for feature x[q]
            angle_ry: float  = 2 * np.pi * x[q + self.n_qubits]     # R_y for feature x[q + n_qubits]
            angle_rz: float  = 2 * np.pi * x[q + 2 * self.n_qubits] # R_z for feature x[q + 2*n_qubits]
            angle_rx2: float = 2 * np.pi * x[q + 3 * self.n_qubits] # R_x for feature x[q + 3*n_qubits]
            
            qml.RX(phi=angle_rx1, wires=[q])
            qml.RY(phi=angle_ry, wires=[q])
            qml.RZ(phi=angle_rz, wires=[q])
            qml.RX(phi=angle_rx2, wires=[q])
        
        # Ladder entangler after Stage 1: apply CNOT between adjacent qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        
        # ---------------- Stage 2: Rotations with uniform offset ----------------
        for q in range(self.n_qubits):
            angle_ry_stage2: float = 2 * np.pi * x[q + 4 * self.n_qubits] + self.delta  # R_y
            angle_rx_stage2: float = 2 * np.pi * x[q + 5 * self.n_qubits] + self.delta  # R_x
            angle_rz_stage2: float = 2 * np.pi * x[q + 6 * self.n_qubits] + self.delta  # R_z
            angle_ry2_stage2: float = 2 * np.pi * x[q + 7 * self.n_qubits] + self.delta # R_y
            
            qml.RY(phi=angle_ry_stage2, wires=[q])
            qml.RX(phi=angle_rx_stage2, wires=[q])
            qml.RZ(phi=angle_rz_stage2, wires=[q])
            qml.RY(phi=angle_ry2_stage2, wires=[q])
        
        # Ladder entangler after Stage 2: apply CNOT between adjacent qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
