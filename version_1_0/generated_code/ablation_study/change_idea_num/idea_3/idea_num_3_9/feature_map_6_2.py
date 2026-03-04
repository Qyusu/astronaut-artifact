import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RyBiasedDualAxisMapWithFineTunedOffsets(BaseFeatureMap):
    """R_y-Biased Dual-Axis Map with Fine-Tuned Offsets.
    
    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit circuit by
    uniformly interleaving the input features. Each qubit is assigned 8 features drawn from indices:
      {q, q+10, q+20, …, q+70} for qubit q, where 0 ≤ q < 10.
    
    On each qubit, the 8 features are split into two groups:
      - The top 5 features (j = 0 to 4) are encoded using R_y rotations with angles computed as:
            angle = π * x + π/4
      - The remaining 3 features (j = 5 to 7) are encoded using R_x rotations with angles computed as:
            angle = π * x + π/8
    
    The entanglement stage is composed of three tiers:
      1. A circular layer of adjacent CNOT gates (offset = 1) establishes nearest-neighbor correlations.
      2. A secondary layer of CNOT gates (offset = 2) couples qubits two positions apart to capture medium-range interactions.
      3. A ControlledPhaseShift (CP) entanglement layer with a phase of π/2 connects qubits offset by 5 to introduce
         long-range global correlations.
    
    Finally, the encoding is re-uploaded (a second identical encoding layer) to reinforce the Fourier basis representation
    of the quantum state, thereby enhancing the QSVM kernel.
    
    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        rotation_scaling (float): Scaling factor for rotations (default: π).
        ry_offset (float): Fixed offset for R_y rotations (default: π/4).
        rx_offset (float): Fixed offset for R_x rotations (default: π/8).
        ent_offset1 (int): Offset for the adjacent CNOT entanglement (default: 1).
        ent_offset2 (int): Offset for the next-nearest neighbor CNOT entanglement (default: 2).
        cp_offset (int): Offset for the CP entanglement layer (default: 5).
        cp_phase (float): Phase for the ControlledPhaseShift gate (default: π/2).
        weight_order (list or None): Optional custom ordering for feature indices. If None, the default mapping
                                     w(q, j) = q + n_qubits * j is used.
    """

    def __init__(self, n_qubits: int = 10,
                 rotation_scaling: float = np.pi,
                 ry_offset: float = np.pi/4,
                 rx_offset: float = np.pi/8,
                 ent_offset1: int = 1,
                 ent_offset2: int = 2,
                 cp_offset: int = 5,
                 cp_phase: float = np.pi/2,
                 weight_order: list = None) -> None:
        """Initialize the R_y-Biased Dual-Axis Map with Fine-Tuned Offsets.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for the rotation angles (multiplies the input feature). Defaults to π.
            ry_offset (float, optional): Fixed offset for R_y rotations. Defaults to π/4.
            rx_offset (float, optional): Fixed offset for R_x rotations. Defaults to π/8.
            ent_offset1 (int, optional): Offset for the first (adjacent) CNOT entanglement layer. Defaults to 1.
            ent_offset2 (int, optional): Offset for the second (next-nearest neighbor) CNOT entanglement layer. Defaults to 2.
            cp_offset (int, optional): Offset for the CP entanglement layer. Defaults to 5.
            cp_phase (float, optional): Phase for the ControlledPhaseShift gate. Defaults to π/2.
            weight_order (list, optional): Custom ordering for feature indices. If None, defaults to uniform interleaving.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.ry_offset = ry_offset
        self.rx_offset = rx_offset
        self.ent_offset1 = ent_offset1
        self.ent_offset2 = ent_offset2
        self.cp_offset = cp_offset
        self.cp_phase = cp_phase
        self.weight_order = weight_order

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the R_y-Biased Dual-Axis Map with Fine-Tuned Offsets.
        
        The input x should be an 80-dimensional numpy array (normalized to [0, 1]). For each qubit q (0 ≤ q < n_qubits),
        the features are uniformly interleaved from the indices {q, q+10, q+20, …, q+70}.
        
        First Encoding Layer:
          - For j = 0,1,2,3,4: apply R_y rotations with angle = (π * x + π/4).
          - For j = 5,6,7: apply R_x rotations with angle = (π * x + π/8).
        
        Entanglement Stage:
          - Apply a circular layer of CNOT gates with offset = 1.
          - Apply a layer of CNOT gates with offset = 2.
          - Apply a CP entanglement layer using ControlledPhaseShift with phase π/2 and offset = 5.
        
        Second Encoding Layer (Data Re-uploading):
          Repeat the same encoding as in the first encoding layer.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # First Encoding Layer
        for q in range(self.n_qubits):
            # Encode first 5 features using R_y rotations
            for j in range(5):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.ry_offset
                qml.RY(phi=angle, wires=[q])
            # Encode remaining 3 features using R_x rotations
            for j in range(5, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rx_offset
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
            # Re-encode first 5 features using R_y rotations
            for j in range(5):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.ry_offset
                qml.RY(phi=angle, wires=[q])
            # Re-encode remaining 3 features using R_x rotations
            for j in range(5, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rx_offset
                qml.RX(phi=angle, wires=[q])
