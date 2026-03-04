import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SymmetricDualAxisMapWithVariableCPPhase(BaseFeatureMap):
    """Symmetric Dual-Axis Map with Variable CP Phase.
    
    This feature map encodes an 80-dimensional normalized input into a 10-qubit quantum circuit by uniformly
    interleaving the input features across the qubits. Each qubit is assigned 8 features (from indices
    {q, q+10, q+20, ..., q+70} for qubit q, where 0 ≤ q < 10). The features are symmetrically split: the first 4
    features are encoded using R_y rotations and the remaining 4 using R_x rotations. Both rotation sets use a
    fixed offset of π/6, so that the rotation angle is computed as:
        angle = π * x + π/6
    which preserves the periodic structure of the normalized data.
    
    The entanglement stage consists of three tiers:
      1. A circular layer of adjacent CNOT gates (offset = 1) to capture local correlations,
      2. A circular layer of next-nearest neighbor CNOT gates (offset = 2) to capture medium-range correlations,
      3. A CP entanglement layer using ControlledPhaseShift with a phase of π/2 and an offset of 5 to introduce
         additional global correlations.
    
    Finally, the encoding is re-uploaded (a second identical encoding pass) to reinforce the resultant Fourier
    spectrum of the quantum state, thereby enhancing the QSVM kernel performance.
    
    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        rotation_scaling (float): Scaling factor for rotations (default: π).
        rotation_offset (float): Fixed offset for both R_y and R_x rotations (default: π/6).
        ent_offset1 (int): Offset for the adjacent CNOT entanglement layer (default: 1).
        ent_offset2 (int): Offset for the next-nearest neighbor CNOT entanglement layer (default: 2).
        cp_offset (int): Offset for the CP entanglement layer (default: 5).
        cp_phase (float): Phase for the CP entanglement (default: π/2).
        weight_order (list or None): Optional custom ordering for feature indices. If None, the default mapping
                                     w(q, j) = q + n_qubits * j is used.
    """

    def __init__(self, n_qubits: int = 10,
                 rotation_scaling: float = np.pi,
                 rotation_offset: float = np.pi/6,
                 ent_offset1: int = 1,
                 ent_offset2: int = 2,
                 cp_offset: int = 5,
                 cp_phase: float = np.pi/2,
                 weight_order: list = None) -> None:
        """Initialize the Symmetric Dual-Axis Map with Variable CP Phase.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for rotations. Defaults to π.
            rotation_offset (float, optional): Fixed offset for rotations. Defaults to π/6.
            ent_offset1 (int, optional): Offset for adjacent CNOT entanglement. Defaults to 1.
            ent_offset2 (int, optional): Offset for next-nearest neighbor CNOT entanglement. Defaults to 2.
            cp_offset (int, optional): Offset for the CP entanglement layer. Defaults to 5.
            cp_phase (float, optional): Phase for the CP entanglement. Defaults to π/2.
            weight_order (list, optional): Custom ordering for feature indices. Defaults to None (uniform mapping).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.rotation_offset = rotation_offset
        self.ent_offset1 = ent_offset1
        self.ent_offset2 = ent_offset2
        self.cp_offset = cp_offset
        self.cp_phase = cp_phase
        self.weight_order = weight_order

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Symmetric Dual-Axis Map with Variable CP Phase.
        
        The input x is an 80-dimensional numpy array (normalized to [0, 1]). For each qubit q (0 ≤ q < n_qubits),
        the features are uniformly interleaved from indices {q, q+10, q+20, …, q+70}.
        
        First Encoding Layer:
          - For j = 0, 1, 2, 3: apply R_y rotations with angle = π * x[q+10*j] + π/6.
          - For j = 4, 5, 6, 7: apply R_x rotations with angle = π * x[q+10*j] + π/6.
        
        Entanglement Stage:
          - Apply a circular layer of CNOT gates with offset = 1 (adjacent qubits).
          - Apply a circular layer of CNOT gates with offset = 2 (next-nearest neighbors).
          - Apply a CP entanglement layer using ControlledPhaseShift with phase π/2 connecting qubits with offset = 5.
        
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
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # R_x rotations for the next 4 features
            for j in range(4, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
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
        
        # Tier 3: CP entanglement using ControlledPhaseShift with phase π/2 and offset = 5
        for q in range(self.n_qubits):
            target = (q + self.cp_offset) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
        
        # Second Encoding Layer (Data Re-uploading)
        for q in range(self.n_qubits):
            # R_y rotations for the first 4 features
            for j in range(4):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # R_x rotations for the next 4 features
            for j in range(4, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
