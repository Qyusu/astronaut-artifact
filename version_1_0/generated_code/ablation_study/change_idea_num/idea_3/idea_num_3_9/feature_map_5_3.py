import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SymmetricDualAxisMapWithCPEnhancedGlobalEntanglement(BaseFeatureMap):
    """Symmetric Dual-Axis Map with CP-Enhanced Global Entanglement.
    
    This feature map encodes an 80-dimensional normalized input into a 10-qubit circuit by uniformly interleaving
    the input features across the qubits. Each qubit receives 8 features, which are split equally between two
    rotation gates: the first 4 features are encoded via R_y rotations and the remaining 4 via R_x rotations.
    Both types of rotations use a fixed offset of π/4, so that the rotation angle is computed as:
        angle = π * x + π/4
    This reliably captures the periodic structure of the normalized data.
    
    The entanglement stage consists of three tiers:
      1. A circular layer of CNOT gates with an offset of 1, coupling adjacent qubits.
      2. A CNOT layer with an offset of 2, coupling next-nearest neighbors to capture medium-range correlations.
      3. A controlled-phase (CP) entanglement layer (using ControlledPhaseShift) with an offset of 5 to
         harvest long-range global correlations.
    
    Finally, a second identical encoding pass (data re-uploading) is applied to reinforce the feature mapping,
    thereby strengthening the QSVM kernel.
    
    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        rotation_scaling (float): Scaling factor for rotations (default: π).
        rotation_offset (float): Fixed offset for rotations (default: π/4).
        ent_offset1 (int): Offset for the first (adjacent) CNOT entanglement layer (default: 1).
        ent_offset2 (int): Offset for the second (next-nearest neighbor) CNOT entanglement layer (default: 2).
        cp_offset (int): Offset for the CP entanglement layer (default: 5).
        cp_phase (float): Phase for the ControlledPhaseShift gate used in CP entanglement (default: π/4).
    """

    def __init__(self, n_qubits: int = 10,
                 rotation_scaling: float = np.pi, rotation_offset: float = np.pi/4,
                 ent_offset1: int = 1, ent_offset2: int = 2, cp_offset: int = 5,
                 cp_phase: float = np.pi/4) -> None:
        """Initialize the Symmetric Dual-Axis Map with CP-Enhanced Global Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for rotations. Defaults to π.
            rotation_offset (float, optional): Fixed offset for rotations. Defaults to π/4.
            ent_offset1 (int, optional): Offset for the first CNOT entanglement layer. Defaults to 1.
            ent_offset2 (int, optional): Offset for the second CNOT entanglement layer. Defaults to 2.
            cp_offset (int, optional): Offset for the CP entanglement layer. Defaults to 5.
            cp_phase (float, optional): Phase for the ControlledPhaseShift gate. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.rotation_offset = rotation_offset
        self.ent_offset1 = ent_offset1
        self.ent_offset2 = ent_offset2
        self.cp_offset = cp_offset
        self.cp_phase = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Symmetric Dual-Axis Map with CP-Enhanced Global Entanglement.
        
        The input x is an 80-dimensional numpy array (normalized to [0, 1]). The features are uniformly interleaved
        so that each qubit q (0 ≤ q < 10) is assigned 8 features from indices {q, q+10, q+20, ..., q+70}.
        
        First Encoding Layer:
          For each qubit q:
            - For j = 0, 1, 2, 3: apply R_y rotations with angle = π * x[q + 10*j] + π/4.
            - For j = 4, 5, 6, 7: apply R_x rotations with angle = π * x[q + 10*j] + π/4.
        
        Entanglement Stage:
          - Apply a circular layer of CNOT gates with offset = 1.
          - Apply a circular layer of CNOT gates with offset = 2.
          - Apply a CP entanglement layer (ControlledPhaseShift) with offset = 5 and phase = cp_phase.
        
        Second Encoding Layer (Data Re-uploading):
          Repeat the same encoding as in the first layer.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # First Encoding Layer
        for q in range(self.n_qubits):
            # R_y rotations for the first 4 features
            for j in range(4):
                feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # R_x rotations for the remaining 4 features
            for j in range(4, 8):
                feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
        
        # Entanglement Stage
        # Tier 1: CNOT gates with offset = 1 (adjacent qubits)
        for q in range(self.n_qubits):
            target = (q + self.ent_offset1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 2: CNOT gates with offset = 2 (next-nearest neighbors)
        for q in range(self.n_qubits):
            target = (q + self.ent_offset2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 3: CP entanglement using ControlledPhaseShift with offset = 5
        for q in range(self.n_qubits):
            target = (q + self.cp_offset) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
        
        # Second Encoding Layer (Data Re-uploading)
        for q in range(self.n_qubits):
            # R_y rotations for the first 4 features
            for j in range(4):
                feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # R_x rotations for the remaining 4 features
            for j in range(4, 8):
                feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
