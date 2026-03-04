import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformStage2OffsetHybridLadderRingEntanglerFeatureMap(BaseFeatureMap):
    """
    Uniform Stage-2 Offset with Hybrid Ladder–Ring Entangler Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input among n_qubits qubits (typically 10) so that
    each qubit is assigned 8 features divided into two stages.

    Stage 1 (Linear Encoding):
      For each qubit q (0-indexed), apply the rotation sequence:
        U_R1^(q)(x) = R_x(2π * x[q]) → R_y(2π * x[q+n_qubits]) → R_z(2π * x[q+2*n_qubits]) → R_x(2π * x[q+3*n_qubits])
      After the rotations, a ladder entangler (a chain of CNOT gates connecting adjacent qubits) is applied:
        CNOT from qubit 0 to 1, 1 to 2, ..., (n_qubits-2) to (n_qubits-1).

    Stage 2 (Offset Encoding):
      For each qubit q, apply the rotation sequence with a constant offset δ:
        U_R2^(q)(x) = R_y(2π * x[q+4*n_qubits] + δ) → R_x(2π * x[q+5*n_qubits] + δ) → R_z(2π * x[q+6*n_qubits] + δ) → R_y(2π * x[q+7*n_qubits] + δ)
      Then a hybrid ladder–ring entangler is applied: first a ladder of CNOTs (as in Stage 1), then an extra CNOT
      connecting the last qubit back to the first qubit (ring closure).

    The overall circuit implements a QSVM kernel by encoding the input state into a quantum state whose inner product
    squared is evaluated between different samples.

    Args:
        n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input).
        delta (float, optional): Fixed rotation offset for Stage 2 (default is 0.015 radians).
    """

    def __init__(self, n_qubits: int, delta: float = 0.015) -> None:
        """Initialize the Uniform Stage-2 Offset with Hybrid Ladder–Ring Entangler Feature Map.

        Args:
            n_qubits (int): Number of qubits, e.g., 10 for an 80-dimensional input.
            delta (float, optional): Offset added to each Stage 2 rotation (default 0.015 radians).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform Stage-2 Offset with Hybrid Ladder–Ring Entangler Feature Map.

        The input vector x must contain 8*n_qubits elements (80 elements for 10 qubits).

        Stage 1:
            For each qubit q, apply the rotation sequence:
                R_x(2π * x[q])
                R_y(2π * x[q + n_qubits])
                R_z(2π * x[q + 2*n_qubits])
                R_x(2π * x[q + 3*n_qubits])
            Followed by a ladder entangler using sequential CNOTs.

        Stage 2:
            For each qubit q, apply the rotation sequence with offset δ:
                R_y(2π * x[q + 4*n_qubits] + δ)
                R_x(2π * x[q + 5*n_qubits] + δ)
                R_z(2π * x[q + 6*n_qubits] + δ)
                R_y(2π * x[q + 7*n_qubits] + δ)
            Followed by a hybrid entangler that applies a ladder of CNOTs and then a ring closure CNOT
            from the last qubit back to the first.

        Args:
            x (np.ndarray): Input data array with shape (8*n_qubits, ).
        
        Raises:
            ValueError: If the input feature length does not equal 8*n_qubits.
        """
        expected_features: int = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")
        
        # ---------------- Stage 1: Fixed rotations (Linear Encoding) ----------------
        for q in range(self.n_qubits):
            angle_rx = 2 * np.pi * x[q]                              # R_x with angle from x[q]
            angle_ry = 2 * np.pi * x[q + self.n_qubits]                # R_y with angle from x[q+n_qubits]
            angle_rz = 2 * np.pi * x[q + 2 * self.n_qubits]            # R_z with angle from x[q+2*n_qubits]
            angle_rx2 = 2 * np.pi * x[q + 3 * self.n_qubits]           # R_x with angle from x[q+3*n_qubits]
            
            qml.RX(phi=angle_rx, wires=[q])
            qml.RY(phi=angle_ry, wires=[q])
            qml.RZ(phi=angle_rz, wires=[q])
            qml.RX(phi=angle_rx2, wires=[q])
        
        # Ladder entangler for Stage 1: Sequential CNOTs
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        
        # ---------------- Stage 2: Rotations with uniform offset δ ----------------
        for q in range(self.n_qubits):
            angle_ry_stage2 = 2 * np.pi * x[q + 4 * self.n_qubits] + self.delta  # R_y with offset
            angle_rx_stage2 = 2 * np.pi * x[q + 5 * self.n_qubits] + self.delta  # R_x with offset
            angle_rz_stage2 = 2 * np.pi * x[q + 6 * self.n_qubits] + self.delta  # R_z with offset
            angle_ry2_stage2 = 2 * np.pi * x[q + 7 * self.n_qubits] + self.delta # R_y with offset
            
            qml.RY(phi=angle_ry_stage2, wires=[q])
            qml.RX(phi=angle_rx_stage2, wires=[q])
            qml.RZ(phi=angle_rz_stage2, wires=[q])
            qml.RY(phi=angle_ry2_stage2, wires=[q])
        
        # Hybrid Ladder–Ring entangler for Stage 2
        # Apply ladder entangler: Sequential CNOTs
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        # Add extra CNOT for ring closure: Connect last qubit back to the first
        qml.CNOT(wires=[self.n_qubits - 1, 0])
