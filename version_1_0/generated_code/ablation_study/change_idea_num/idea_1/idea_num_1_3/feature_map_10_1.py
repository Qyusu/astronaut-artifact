import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicReuploadingWithEnhancedPhaseAndAlternatingSkipEntanglementFeatureMap(BaseFeatureMap):
    """Cyclic Re-uploading with Enhanced Phase and Alternating Skip Entanglement Feature Map.

    This feature map encodes 80 PCA-reduced, normalized MNIST features into a quantum state on 10 qubits using a cyclic re-uploading scheme.
    Each qubit is assigned 8 features (cyclically) and, for each feature, an encoding block is applied that consists of:
      - An RY rotation with an angle equal to π multiplied by the feature value.
      - An RZ rotation with an angle equal to m_l * π multiplied by the feature value, where m_l is a layer-specific multiplier.

    The layer-specific multiplier m_l cycles as follows (with l being the 1-indexed layer number):
      m_l = 1.00   if l mod 3 = 1
      m_l = 0.80   if l mod 3 = 2
      m_l = 1.20   if l mod 3 = 0

    After the encoding block for each layer, an entanglement layer is applied with alternating skip connectivity:
      - For odd-numbered layers, the entanglement consists of a nearest-neighbor ring of CNOT gates followed by skip connections with an offset of 2 qubits.
      - For even-numbered layers, the entanglement consists of the same ring followed by skip connections with an offset of 3 qubits.

    The overall unitary acting on the initial state |0⟩ is given by:
        U(x) = ∏(l=1 to L) [ E_hybrid^(l) ⋅ ⨂(i=1 to 10) ∏(j=0 to 7) ( R_z(m_l π x_{i+10j}) R_y(π x_{i+10j}) ) ],
    where E_hybrid^(l) is defined by the described entanglement strategy.

    Note:
      - The input x is expected to be a 1D numpy array of shape (80,) with values normalized in [0.0, 1.0].
      - Although the design is independent of the number of qubits, it is executed on a 10-qubit simulator by default.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            layers (int, optional): Number of cyclic re-uploading layers. Defaults to 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        For each layer l (with l being 1-indexed internally):
          1. Data Encoding:
             For each qubit i (0-indexed) and for each assigned feature (using cyclic indexing of 80 features),
             apply an RY rotation with angle π * x followed by an RZ rotation with angle m_l * π * x, where
             m_l is determined by:
                m_l = 1.0   if l mod 3 == 1
                m_l = 0.80  if l mod 3 == 2
                m_l = 1.20  if l mod 3 == 0
          2. Entanglement:
             Always apply a nearest-neighbor ring of CNOT gates;
             then, if l is odd, apply skip connections with an offset of 2 qubits;
             if l is even, apply skip connections with an offset of 3 qubits.

        Args:
            x (np.ndarray): 1D numpy array of shape (80,) with normalized feature values in [0.0, 1.0].
        """
        n_features: int = x.shape[0]
        rotations_per_qubit: int = n_features // self.n_qubits  # Expected to be 8 for 80 features and 10 qubits

        for layer in range(self.layers):
            # Determine 1-indexed layer number
            layer_index: int = layer + 1
            # Set multiplier m_l based on the cyclic pattern
            if layer_index % 3 == 1:
                m_l: float = 1.0
            elif layer_index % 3 == 2:
                m_l: float = 0.80
            else:  # layer_index % 3 == 0
                m_l: float = 1.20

            # Data Encoding Block: apply RY and then RZ rotations for each qubit's assigned features
            for qubit in range(self.n_qubits):
                for j in range(rotations_per_qubit):
                    feature_index: int = qubit + self.n_qubits * j
                    feature_value: float = x[feature_index]
                    # Apply RY rotation
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    # Apply RZ rotation with layer-specific multiplier
                    qml.RZ(phi=m_l * np.pi * feature_value, wires=[qubit])

            # Entanglement Layer: standard ring entanglement
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])

            # Alternating Skip Entanglement: determine skip offset based on layer parity
            if layer_index % 2 == 1:
                skip_offset: int = 2
            else:
                skip_offset: int = 3
            for i in range(self.n_qubits):
                skip_target: int = (i + skip_offset) % self.n_qubits
                qml.CNOT(wires=[i, skip_target])
