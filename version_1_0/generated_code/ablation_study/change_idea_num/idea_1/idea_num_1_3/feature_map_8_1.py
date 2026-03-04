import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicReuploadingWithStandardizedTwoRotationEncodingFeatureMap(BaseFeatureMap):
    """Cyclic Re-uploading with Standardized Two-Rotation Encoding Feature Map.

    This feature map encodes 80 PCA-reduced, normalized features into a 10-qubit circuit using a cyclic re-uploading
    scheme. For each qubit, eight features are assigned in a cyclic manner. Each encoding block for a feature applies
    an RY rotation with angle π * feature_value, immediately followed by an RZ rotation with angle m_l * π * feature_value,
    where m_l is a layer-specific multiplier that cycles through the values:
        m_l = 1.00   if l mod 3 == 1,
        m_l = 0.90   if l mod 3 == 2,
        m_l = 1.10   if l mod 3 == 0,
    with l being the (1-indexed) layer number.

    After the two-rotation encoding block in each layer, a standardized entanglement layer is applied. This entanglement is
    fixed and consists of a nearest-neighbor ring of CNOT gates followed by skip connections with a fixed offset of 3 qubits.

    The overall unitary operation is given by:
        U(x) = ∏(l=1 to L) [ E_fixed ⋅ ⨂(i=1 to 10) ∏(j=0 to 7) ( R_z(m_l * π * x_{i+10j}) R_y(π * x_{i+10j}) ) ],
    where
        E_fixed = (∏(i=1 to 10) CNOT(q_i, q_{(i mod 10)+1})) ⋅ (∏(i=1 to 10) CNOT(q_i, q_{((i-1+3) mod 10)+1})).

    Note:
      - The input x is expected to be a one-dimensional numpy array of shape (80,) with values in [0.0, 1.0].
      - The circuit is constructed on a 10-qubit simulator by default, although the design is independent of the number of qubits.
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

        For each layer l (with 1-indexed value l = 1, 2, ..., L):
          1. Data Encoding Block:
             For each qubit i (0-indexed) and for each of its assigned features (using cyclic indexing over 80 features),
             an RY rotation with angle π * x is applied, followed immediately by an RZ rotation with angle m_l * π * x,
             where m_l is given by:
                m_l = 1.00   if l mod 3 == 1
                m_l = 0.90   if l mod 3 == 2
                m_l = 1.10   if l mod 3 == 0

          2. Entanglement Block:
             A fixed entanglement layer is applied by first executing a nearest-neighbor ring of CNOT gates
             (each qubit with its immediate neighbor, cyclically), followed by skip connections (each qubit with the
             qubit three positions ahead, cyclically).

        Args:
            x (np.ndarray): 1D numpy array of shape (80,) with values normalized to [0.0, 1.0].
        """
        n_features = x.shape[0]
        rotations_per_qubit = n_features // self.n_qubits  # Expected to be 8 for 80 features and 10 qubits

        # Loop over each cyclic re-uploading layer
        for layer in range(self.layers):
            # Determine the layer index as 1-indexed
            layer_index = layer + 1
            if layer_index % 3 == 1:
                m_l = 1.0
            elif layer_index % 3 == 2:
                m_l = 0.90
            else:  # layer_index % 3 == 0
                m_l = 1.10

            # Data Encoding: For each qubit, apply RY followed by RZ for its assigned features
            for qubit in range(self.n_qubits):
                for j in range(rotations_per_qubit):
                    feature_index = qubit + self.n_qubits * j
                    feature_value = x[feature_index]
                    # RY rotation with angle π * feature_value
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    # RZ rotation with angle m_l * π * feature_value
                    qml.RZ(phi=m_l * np.pi * feature_value, wires=[qubit])

            # Apply Fixed Entanglement Layer E_fixed
            # 1. Ring entanglement: each qubit with its immediate neighbor (cyclic)
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])

            # 2. Skip entanglement: each qubit with the qubit three positions ahead (cyclic)
            for i in range(self.n_qubits):
                skip_target = (i + 3) % self.n_qubits
                qml.CNOT(wires=[i, skip_target])
