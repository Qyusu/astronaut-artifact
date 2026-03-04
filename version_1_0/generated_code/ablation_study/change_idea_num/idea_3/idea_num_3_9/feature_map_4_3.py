import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisReuploadingMapWithSimplifiedMediumRangeEntanglement(BaseFeatureMap):
    """Dual-Axis Reuploading Map with Simplified Medium-Range Entanglement.
    
    This feature map uses a dual-axis encoding strategy where an 80-dimensional normalized input
    is uniformly interleaved across 10 qubits. Each qubit receives 8 features from the indices
    {q, q+10, q+20, ..., q+70} (for qubit q with q = 0,...,9) and splits them into two groups:
      - The first 4 features are encoded via R_y rotations with angles computed as (π * x + π/6).
      - The latter 4 features are encoded via R_x rotations with the same scaling and offset.
    
    Following this dual-axis encoding, a two-tier entanglement stage is applied:
      1. A local entanglement layer using CNOT gates (offset = 1) couples adjacent qubits.
      2. A medium-range entanglement layer using CNOT gates (offset = 2) couples qubits two positions apart.
    
    Finally, the initial encoding is re-uploaded to reinforce the quantum representation of the data.
    
    Attributes:
        n_qubits (int): Number of qubits, default is 10.
        scaling_factor (float): Scaling factor for data encoding (multiplies the input feature), default is π.
        rotation_offset (float): Fixed offset added to each rotation angle, default is π/6.
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, rotation_offset: float = np.pi/6) -> None:
        """Initialize the Dual-Axis Reuploading Map with Simplified Medium-Range Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            scaling_factor (float, optional): Scaling factor for R_y and R_x rotations (multiplies the input feature). Defaults to π.
            rotation_offset (float, optional): Fixed offset to be added to the rotation angles. Defaults to π/6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.rotation_offset = rotation_offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Axis Reuploading Map with Simplified Medium-Range Entanglement.
        
        The feature vector x is expected to be an 80-dimensional numpy array (normalized to [0,1]).
        The encoding is applied in three stages:
          1. First Encoding Layer: 
             - For each qubit q (0 ≤ q < 10), for j = 0,…,3, an R_y rotation with angle = π·x + π/6 is applied.
             - For j = 4,…,7, an R_x rotation with the same angular scaling and offset is applied.
          2. Entanglement Stage:
             - A layer of CNOT gates with offset = 1 connects each qubit with its adjacent neighbor.
             - A layer of CNOT gates with offset = 2 connects each qubit with the qubit two positions away.
          3. Second Encoding Layer (Data Re-uploading): 
             - The same dual-axis encoding from Step 1 is re-applied to each qubit.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # First Encoding Layer
        for q in range(self.n_qubits):
            # Encode first group (indices j = 0 to 3) with R_y rotations
            for j in range(4):
                feature_index = q + self.n_qubits * j  # maps to indices: q, q+10, q+20, q+30
                angle = self.scaling_factor * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # Encode second group (indices j = 4 to 7) with R_x rotations
            for j in range(4, 8):
                feature_index = q + self.n_qubits * j  # maps to indices: q+40, q+50, q+60, q+70
                angle = self.scaling_factor * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
        
        # Entanglement Stage
        # Tier 1: Local entanglement using CNOT gates (offset = 1)
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 2: Medium-range entanglement using CNOT gates (offset = 2)
        for q in range(self.n_qubits):
            target = (q + 2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Second Encoding Layer (Data Re-uploading)
        for q in range(self.n_qubits):
            # Re-encode first group with R_y rotations
            for j in range(4):
                feature_index = q + self.n_qubits * j
                angle = self.scaling_factor * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # Re-encode second group with R_x rotations
            for j in range(4, 8):
                feature_index = q + self.n_qubits * j
                angle = self.scaling_factor * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
