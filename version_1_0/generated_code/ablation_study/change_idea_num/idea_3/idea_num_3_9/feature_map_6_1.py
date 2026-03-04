import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdjustedOffsetDualAxisMapWithCPPiOver2(BaseFeatureMap):
    """Adjusted Offset Dual-Axis Map with CP(π/2).

    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit circuit by uniformly
    interleaving the input features. Each qubit is assigned 8 features drawn from indices {q, q+10, q+20, ... }.

    On each qubit, the 8 features are split equally between two rotation gates:
      - The first 4 features are encoded with R_y rotations, with rotation angles computed as
              angle = π * x + π/6,
      - The remaining 4 features are encoded with R_x rotations, also with angles computed as
              angle = π * x + π/6.
    This fixed offset of π/6 ensures consistency with the normalized data's periodic structure.

    The entanglement stage consists of three parts:
      1. A circular layer of adjacent CNOT gates (offset = 1) to establish nearest-neighbor correlations.
      2. A layer of CNOT gates (offset = 2) linking qubits two positions apart to capture medium-range correlations.
      3. A controlled-phase (CP) entanglement layer using ControlledPhaseShift with a phase of π/2 and an offset of 5,
         which introduces long-range global correlations.

    Finally, the encoding sequence is re-uploaded (a second identical encoding layer) to reinforce the feature mapping,
    thereby enriching the Fourier spectrum of the quantum state for enhanced QSVM kernel performance.

    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        rotation_scaling (float): Scaling factor for rotations (default is π).
        rotation_offset (float): Fixed offset added to the rotation angles (default is π/6).
        ent_offset1 (int): Qubit offset for the first (adjacent) CNOT entanglement (default is 1).
        ent_offset2 (int): Qubit offset for the second (medium-range) CNOT entanglement (default is 2).
        cp_offset (int): Qubit offset for the CP entanglement layer (default is 5).
        cp_phase (float): Phase for the ControlledPhaseShift gate (default is π/2).
    """

    def __init__(self, n_qubits: int = 10, rotation_scaling: float = np.pi, rotation_offset: float = np.pi/6,
                 ent_offset1: int = 1, ent_offset2: int = 2, cp_offset: int = 5, cp_phase: float = np.pi/2) -> None:
        """Initialize the Adjusted Offset Dual-Axis Map with CP(π/2).
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for the rotation angles (multiplies the input feature). Defaults to π.
            rotation_offset (float, optional): Fixed offset added to the rotation angles. Defaults to π/6.
            ent_offset1 (int, optional): Offset for the adjacent CNOT entanglement layer. Defaults to 1.
            ent_offset2 (int, optional): Offset for the next-nearest neighbor CNOT entanglement layer. Defaults to 2.
            cp_offset (int, optional): Offset for the CP entanglement layer. Defaults to 5.
            cp_phase (float, optional): Phase for the ControlledPhaseShift gate used in CP entanglement. Defaults to π/2.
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
        """Construct the quantum circuit for the Adjusted Offset Dual-Axis Map with CP(π/2).
        
        The input x is expected to be an 80-dimensional numpy array. It is uniformly interleaved so that for each qubit q (0 ≤ q < 10),
        the features are taken from indices {q, q+10, q+20, ..., q+70}.
        
        First Encoding Layer:
          For each qubit q:
            - For j = 0, 1, 2, 3: apply R_y with angle = π * x[q + 10*j] + π/6.
            - For j = 4, 5, 6, 7: apply R_x with angle = π * x[q + 10*j] + π/6.
        
        Entanglement Stage:
          - Apply CNOT gates with an offset of 1 (adjacent qubits).
          - Apply CNOT gates with an offset of 2 (next-nearest neighbors).
          - Apply ControlledPhaseShift gates with phase π/2 connecting qubits offset by 5.
        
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
            # Apply R_y rotations for the first 4 features
            for j in range(4):
                feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # Apply R_x rotations for the next 4 features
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
        
        # Tier 3: ControlledPhaseShift (CP) entanglement with offset = 5
        for q in range(self.n_qubits):
            target = (q + self.cp_offset) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
        
        # Second Encoding Layer (Data Re-uploading)
        for q in range(self.n_qubits):
            # Re-apply R_y rotations for the first 4 features
            for j in range(4):
                feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # Re-apply R_x rotations for the next 4 features
            for j in range(4, 8):
                feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
