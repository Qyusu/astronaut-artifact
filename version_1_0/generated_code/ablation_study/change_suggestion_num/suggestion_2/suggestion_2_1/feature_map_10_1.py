import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedUniformStage2OffsetLadderFeatureMap(BaseFeatureMap):
    """
    Optimized Uniform Stage-2 Offset Ladder Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input among 10 qubits such that each qubit
    is assigned 8 features (divided into two equal groups of 4 features).

    Stage 1 (Linear Encoding):
      For each qubit q (0-indexed):
        U_R1^(q)(x) = R_x(2π x[q]) → R_y(2π x[q + 10]) → R_z(2π x[q + 20]) → R_x(2π x[q + 30])
      A forward ladder entangler (a chain of CNOTs connecting adjacent qubits) is applied after Stage 1.

    Stage 2 (Offset Encoding):
      For each qubit q (0-indexed):
        U_R2^(q)(x) = R_y(2π x[q + 40] + δ) → R_x(2π x[q + 50] + δ) → R_z(2π x[q + 60] + δ) → R_y(2π x[q + 70] + δ)
      where δ is a fixed offset (default 0.015 radians).
      A second forward ladder entangler is applied after Stage 2.

    The overall circuit defines the QSVM kernel through the squared inner product of the encoded states.
    
    Args:
        n_qubits (int): The number of qubits. Expected to be 10 for an 80-dimensional input.
        delta (float, optional): Fixed offset added in Stage 2 (default is 0.015 radians).
    """

    def __init__(self, n_qubits: int, delta: float = 0.015) -> None:
        """Initialize the Optimized Uniform Stage-2 Offset Ladder Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            delta (float, optional): Offset added to each rotation in Stage 2. Default is 0.015 radians.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Optimized Uniform Stage-2 Offset Ladder Feature Map.
        
        The input vector x must have 8*n_qubits elements (i.e., 80 elements for 10 qubits).
        
        Stage 1:
          For each qubit q, apply the rotation sequence:
            R_x(2π * x[q])
            R_y(2π * x[q + n_qubits])
            R_z(2π * x[q + 2*n_qubits])
            R_x(2π * x[q + 3*n_qubits])
          Then apply a forward ladder entangler using CNOT gates (from qubit 0 to qubit n_qubits-1).
        
        Stage 2:
          For each qubit q, apply the rotation sequence with an offset δ:
            R_y(2π * x[q + 4*n_qubits] + δ)
            R_x(2π * x[q + 5*n_qubits] + δ)
            R_z(2π * x[q + 6*n_qubits] + δ)
            R_y(2π * x[q + 7*n_qubits] + δ)
          Then apply a second forward ladder entangler using CNOT gates.
        
        Args:
            x (np.ndarray): Input feature vector with shape (8*n_qubits, ).
        
        Raises:
            ValueError: If the input feature length does not match 8*n_qubits.
        """
        expected_features: int = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")
        
        # ---------------- Stage 1: Fixed rotations (Linear Encoding) ----------------
        for q in range(self.n_qubits):
            # Compute rotation angles for Stage 1
            angle_rx1: float = 2 * np.pi * x[q]                           # R_x on feature x[q]
            angle_ry: float  = 2 * np.pi * x[q + self.n_qubits]              # R_y on feature x[q+10]
            angle_rz: float  = 2 * np.pi * x[q + 2 * self.n_qubits]          # R_z on feature x[q+20]
            angle_rx2: float = 2 * np.pi * x[q + 3 * self.n_qubits]          # R_x on feature x[q+30]
            
            qml.RX(phi=angle_rx1, wires=[q])
            qml.RY(phi=angle_ry, wires=[q])
            qml.RZ(phi=angle_rz, wires=[q])
            qml.RX(phi=angle_rx2, wires=[q])
        
        # Forward ladder entangler after Stage 1: CNOT chain
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        
        # ---------------- Stage 2: Rotations with uniform offset δ ----------------
        for q in range(self.n_qubits):
            # Compute rotation angles for Stage 2 with added offset
            angle_ry_stage2: float = 2 * np.pi * x[q + 4 * self.n_qubits] + self.delta  # R_y
            angle_rx_stage2: float = 2 * np.pi * x[q + 5 * self.n_qubits] + self.delta  # R_x
            angle_rz_stage2: float = 2 * np.pi * x[q + 6 * self.n_qubits] + self.delta  # R_z
            angle_ry2_stage2: float = 2 * np.pi * x[q + 7 * self.n_qubits] + self.delta # R_y
            
            qml.RY(phi=angle_ry_stage2, wires=[q])
            qml.RX(phi=angle_rx_stage2, wires=[q])
            qml.RZ(phi=angle_rz_stage2, wires=[q])
            qml.RY(phi=angle_ry2_stage2, wires=[q])
        
        # Forward ladder entangler after Stage 2: CNOT chain
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
