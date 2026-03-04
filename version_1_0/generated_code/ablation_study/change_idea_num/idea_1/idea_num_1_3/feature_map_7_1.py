import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicReuploadingWithAlternatingEntanglementAndRxAugmentationFeatureMap(BaseFeatureMap):
    """Cyclic Re-uploading with Alternating Entanglement and Rx Augmentation Feature Map.

    This feature map encodes 80 normalized PCA features into a 10-qubit circuit using a cyclic re-uploading scheme.
    Each qubit undergoes eight encoding blocks corresponding to its assigned features. For each feature, the following
    operations are performed in sequence:
      1. An RY rotation with angle π * x, encoding the feature value.
      2. An RX rotation with angle π * x, adding an additional fixed rotation.
      3. An RZ rotation with angle m_l * π * x, where m_l is a layer-specific multiplier that cycles as follows:
           m_l = 1.00   if layer mod 3 == 1
           m_l = 0.90   if layer mod 3 == 2
           m_l = 1.10   if layer mod 3 == 0

    After the data encoding for each layer, an alternating entanglement block is applied. The order of operations in the
    entanglement block alternates between layers:
      - For odd-numbered layers (1-indexed): first apply a ring entanglement (nearest-neighbor CNOTs), then a set of skip
        connections (CNOTs with an offset of 3 qubits).
      - For even-numbered layers: apply the skip connections first, then the ring entanglement.

    Overall, the unitary for the feature map is given by:
      U(x) =  Prod(l=1 to L) [ E^(l) · ( ⨂(i=1 to 10)  Prod(j=0 to 7) ( R_z(m_lπ x_{i+10j}) R_x(π x_{i+10j}) R_y(π x_{i+10j}) ) ) ],
    where E^(l) is defined as above.

    Note:
      The input x is expected to be a one-dimensional numpy array of shape (80,) with values in [0.0, 1.0].

    Attributes:
      n_qubits (int): Number of qubits in the circuit (default: 10).
      layers (int): Number of cyclic re-uploading layers (default: 2).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the quantum circuit. Defaults to 10.
            layers (int, optional): Number of cyclic re-uploading layers. Defaults to 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        For each layer l (1-indexed internally), the circuit applies a data encoding block followed by an entanglement
        block whose order alternates based on the layer number:
          1. Data Encoding:
             Each qubit i (0-indexed) is assigned 8 features in a cyclic fashion from the 80-dimensional input.
             For each feature, the following rotations are applied sequentially:
                - RY with angle = π * x_feature
                - RX with angle = π * x_feature
                - RZ with angle = m_l * π * x_feature
             where m_l is determined by the layer as:
                m_l = 1.00   if (l mod 3 == 1)
                m_l = 0.90   if (l mod 3 == 2)
                m_l = 1.10   if (l mod 3 == 0)

          2. Entanglement:
             The entanglement block consists of:
                - A ring entanglement: CNOT between each qubit and its immediate neighbor (cyclic).
                - A skip entanglement: CNOT between each qubit and the qubit 3 positions ahead (cyclic).
             The order of these two sub-blocks alternates:
                - For odd-numbered layers: ring entanglement first, then skip entanglement.
                - For even-numbered layers: skip entanglement first, then ring entanglement.

        Args:
            x (np.ndarray): 1D numpy array of shape (80,) with normalized feature values in [0.0, 1.0].
        """
        n_features: int = x.shape[0]
        rotations_per_qubit: int = n_features // self.n_qubits  # Expected to be 8 for 80 features and 10 qubits

        for layer in range(self.layers):
            # Determine the layer index as 1-indexed for multiplier computation
            layer_index: int = layer + 1
            if layer_index % 3 == 1:
                m_l: float = 1.0
            elif layer_index % 3 == 2:
                m_l: float = 0.90
            else:  # layer_index % 3 == 0
                m_l: float = 1.10
            
            # Data encoding: apply RY, RX, then RZ rotations for each qubit and each assigned feature
            for qubit in range(self.n_qubits):
                for j in range(rotations_per_qubit):
                    feature_index: int = qubit + self.n_qubits * j
                    feature_value: float = x[feature_index]
                    # Apply RY rotation with angle π * feature_value
                    angle_ry: float = np.pi * feature_value
                    qml.RY(phi=angle_ry, wires=[qubit])
                    
                    # Apply RX rotation with angle π * feature_value
                    angle_rx: float = np.pi * feature_value
                    qml.RX(phi=angle_rx, wires=[qubit])
                    
                    # Apply RZ rotation with angle m_l * π * feature_value
                    angle_rz: float = m_l * np.pi * feature_value
                    qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Alternating entanglement block
            # For odd-numbered layers (1-indexed): apply ring then skip connections
            if layer_index % 2 == 1:
                # Ring entanglement: Each qubit with its immediate neighbor (cyclic)
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])
                
                # Skip entanglement: Each qubit with the qubit 3 positions ahead (cyclic)
                for i in range(self.n_qubits):
                    skip_target: int = (i + 3) % self.n_qubits
                    qml.CNOT(wires=[i, skip_target])
            else:
                # Even-numbered layers: apply skip connections first, then ring entanglement
                for i in range(self.n_qubits):
                    skip_target: int = (i + 3) % self.n_qubits
                    qml.CNOT(wires=[i, skip_target])
                
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])
