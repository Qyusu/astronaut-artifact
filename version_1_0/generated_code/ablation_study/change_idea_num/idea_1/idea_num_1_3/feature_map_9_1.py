import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicReuploadingWithEnhancedPhaseAndOptimizedSkipOffsetFeatureMap(BaseFeatureMap):
    """Cyclic Re-uploading with Enhanced Phase and Optimized Skip Offset Feature Map.

    This feature map encodes 80 PCA-reduced, normalized features into a quantum state on 10 qubits using a cyclic re-uploading scheme.
    Each qubit is assigned 8 features (cyclically) and for each feature an encoding block is applied consisting of:
      - An RY rotation with an angle equal to π multiplied by the normalized feature value.
      - An RZ rotation with an angle equal to m_l * π multiplied by the feature value, where m_l is a layer-specific multiplier.
        The multiplier m_l follows a cyclic pattern based on the 1-indexed layer number l:
            m_l = 1.00   if l mod 3 = 1
            m_l = 0.85   if l mod 3 = 2
            m_l = 1.15   if l mod 3 = 0

    After the encoding block in each of the L cyclic layers, a fixed entanglement layer is applied consisting of two parts:
      1. A nearest-neighbor ring entanglement implemented by applying CNOT gates between each qubit and its immediate neighbor (cyclic).
      2. Additional skip connections implemented by applying CNOT gates between each qubit and the qubit with an offset of 2 (cyclic).

    The overall unitary applied to the initial state |0⟩ is:
      U(x) = ∏ₗ₌₁ᴸ [ E_fixed ⋅ ⨂₍ᵢ₌₁₀₎ ∏₍ⱼ₌₀₇₎ ( R_z(m_l π x_{i+10j}) R_y(π x_{i+10j}) ) ],
    where x is the 80-dimensional input vector of normalized features.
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

        Args:
            x (np.ndarray): A 1D numpy array of shape (80,) with normalized feature values in [0.0, 1.0].
        """
        n_features: int = x.shape[0]
        rotations_per_qubit: int = n_features // self.n_qubits  # Expected to be 8 for 80 features and 10 qubits

        for layer in range(self.layers):
            # Determine the layer-specific multiplier m_l based on 1-indexed layer number
            layer_index: int = layer + 1
            if layer_index % 3 == 1:
                m_l: float = 1.0
            elif layer_index % 3 == 2:
                m_l: float = 0.85
            else:  # layer_index % 3 == 0
                m_l: float = 1.15
            
            # Data Encoding Block: For each qubit, encode its assigned features using RY and RZ rotations
            for qubit in range(self.n_qubits):
                for j in range(rotations_per_qubit):
                    feature_index: int = qubit + self.n_qubits * j
                    feature_value: float = x[feature_index]
                    # Apply RY rotation: angle = π * feature_value
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    # Apply RZ rotation: angle = m_l * π * feature_value
                    qml.RZ(phi=m_l * np.pi * feature_value, wires=[qubit])
            
            # Entanglement Layer: Fixed and standardized
            # First: Nearest-neighbor ring entanglement
            for i in range(self.n_qubits):
                target: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
            
            # Second: Skip connections with a fixed offset of 2 qubits
            for i in range(self.n_qubits):
                skip_target: int = (i + 2) % self.n_qubits
                qml.CNOT(wires=[i, skip_target])
