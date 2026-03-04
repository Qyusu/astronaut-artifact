import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class QubitIndexedStage2OffsetTwoStageLadderFeatureMap(BaseFeatureMap):
    """
    Qubit-Indexed Stage-2 Offset Two-Stage Ladder Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input among the qubits such that each qubit
    is assigned 8 features (divided into two blocks of 4 features each).

    Stage 1 (without offset):
      For each qubit q (0-indexed):
        - Apply R_x(2π * x[q])
        - Apply R_y(2π * x[q + n_qubits])
        - Apply R_z(2π * x[q + 2*n_qubits])
        - Apply R_x(2π * x[q + 3*n_qubits])

    A forward ladder entangler (chain of CNOT gates from qubit 0 to qubit n_qubits-1) is applied after Stage 1.

    Stage 2 (with qubit-dependent offset):
      For each qubit q:
        - If q is even, use an offset of 0.02 radians; if q is odd, use an offset of 0.025 radians.
        - Apply R_y(2π * x[q + 4*n_qubits] + offset)
        - Apply R_x(2π * x[q + 5*n_qubits] + offset)
        - Apply R_z(2π * x[q + 6*n_qubits] + offset)
        - Apply R_y(2π * x[q + 7*n_qubits] + offset)

    A second forward ladder entangler (CNOT chain) is applied after Stage 2.

    The overall circuit thus encodes the input data leveraging both linear rotations and controlled
    qubit-dependent perturbations to enhance the robustness of the quantum embedding.

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
        offset_even (float, optional): Offset for even-indexed qubits in Stage 2. Default is 0.02 radians.
        offset_odd (float, optional): Offset for odd-indexed qubits in Stage 2. Default is 0.025 radians.
    """

    def __init__(self, n_qubits: int, offset_even: float = 0.02, offset_odd: float = 0.025) -> None:
        """Initialize the Qubit-Indexed Stage-2 Offset Two-Stage Ladder Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            offset_even (float, optional): Offset for even-indexed qubits (default 0.02 radians).
            offset_odd (float, optional): Offset for odd-indexed qubits (default 0.025 radians).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.offset_even: float = offset_even
        self.offset_odd: float = offset_odd

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Qubit-Indexed Stage-2 Offset Two-Stage Ladder Feature Map.
        
        The input vector x is expected to have shape (n_qubits * 8, ), where each block of
        n_qubits elements corresponds to a set of features used for rotations.
        
        Stage 1 (indices 0 to 3*n_qubits - 1):
          - For each qubit q:
              R_x(2π * x[q])
              R_y(2π * x[q + n_qubits])
              R_z(2π * x[q + 2*n_qubits])
              R_x(2π * x[q + 3*n_qubits])
          - Followed by a forward ladder entangler using CNOT gates connecting adjacent qubits.
        
        Stage 2 (indices 4*n_qubits to 8*n_qubits - 1):
          - For each qubit q, determine the offset based on its index:
              * Even-indexed qubits: offset = offset_even
              * Odd-indexed qubits: offset = offset_odd
          - Then apply the sequence:
              R_y(2π * x[q + 4*n_qubits] + offset)
              R_x(2π * x[q + 5*n_qubits] + offset)
              R_z(2π * x[q + 6*n_qubits] + offset)
              R_y(2π * x[q + 7*n_qubits] + offset)
          - Followed by a second forward ladder entangler using CNOT gates.
        
        Args:
            x (np.ndarray): Input feature vector with shape (n_qubits * 8, ).
        
        Raises:
            ValueError: If the input’s feature length does not match n_qubits * 8.
        """
        expected_features: int = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")
        
        # ---------------- Stage 1: Fixed rotations (linear encoding) without offset ----------------
        for q in range(self.n_qubits):
            angle_rx1: float = 2 * np.pi * x[q]                             # R_x for feature x[q]
            angle_ry: float  = 2 * np.pi * x[q + self.n_qubits]                # R_y for feature x[q + n_qubits]
            angle_rz: float  = 2 * np.pi * x[q + 2 * self.n_qubits]            # R_z for feature x[q + 2*n_qubits]
            angle_rx2: float = 2 * np.pi * x[q + 3 * self.n_qubits]            # R_x for feature x[q + 3*n_qubits]
            
            qml.RX(phi=angle_rx1, wires=[q])
            qml.RY(phi=angle_ry, wires=[q])
            qml.RZ(phi=angle_rz, wires=[q])
            qml.RX(phi=angle_rx2, wires=[q])
        
        # Forward ladder entangler after Stage 1: CNOT chain connecting qubit 0 to qubit n_qubits-1
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        
        # ---------------- Stage 2: Rotations with qubit-dependent offset ----------------
        for q in range(self.n_qubits):
            # Determine offset based on qubit index: even-indexed gets offset_even, odd-indexed gets offset_odd
            offset: float = self.offset_even if (q % 2 == 0) else self.offset_odd
            
            angle_ry_stage2: float = 2 * np.pi * x[q + 4 * self.n_qubits] + offset  # R_y with offset
            angle_rx_stage2: float = 2 * np.pi * x[q + 5 * self.n_qubits] + offset  # R_x with offset
            angle_rz_stage2: float = 2 * np.pi * x[q + 6 * self.n_qubits] + offset  # R_z with offset
            angle_ry2_stage2: float = 2 * np.pi * x[q + 7 * self.n_qubits] + offset # R_y with offset
            
            qml.RY(phi=angle_ry_stage2, wires=[q])
            qml.RX(phi=angle_rx_stage2, wires=[q])
            qml.RZ(phi=angle_rz_stage2, wires=[q])
            qml.RY(phi=angle_ry2_stage2, wires=[q])
        
        # Forward ladder entangler after Stage 2: CNOT chain connecting qubit 0 to qubit n_qubits-1
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
