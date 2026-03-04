import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicReuploadingWithLayerSpecificPhaseAndSimplifiedHybridEntanglementFeatureMap(BaseFeatureMap):
    """Cyclic Re-uploading with Layer-Specific Phase and Simplified Hybrid Entanglement Feature Map.

    This feature map embeds 80 normalized PCA features into a 10-qubit circuit using a cyclic re-uploading scheme.
    Each qubit undergoes eight RY rotations with angles set to π times the corresponding feature value, immediately
    followed by an RZ rotation with an angle given by m_l * π times the feature value. The layer-specific multiplier m_l
    follows a cyclic pattern:
       m_l = 1.0   if l mod 3 = 1
       m_l = 0.95  if l mod 3 = 2
       m_l = 1.05  if l mod 3 = 0
    where l = 1, 2, ..., L indicates the layer number.

    After the rotations, a simplified hybrid entanglement layer is applied, consisting of two parts:
      1. A standard ring entanglement achieved by applying CNOT gates between each qubit and its immediate neighbor.
      2. A set of skip connections at an offset of three qubits (i.e., each qubit is entangled with the qubit three positions ahead).

    The overall unitary is expressed as:
      U(x) = ∏(l=1 to L) [ E_hybrid ⋅ ⨂(i=1 to 10) ∏(j=0 to 7) ( R_z(m_l·π·x_{i+10j}) R_y(π·x_{i+10j}) ) ],
    where E_hybrid = (∏(i=1 to 10) CNOT(q_i, q_{(i mod 10)+1})) ⋅ (∏(i=1 to 10) CNOT(q_i, q_{((i-1+3) mod 10)+1})).

    Note:
      The input x must be a one-dimensional numpy array of shape (80,) with values normalized to the range [0.0, 1.0].

    Attributes:
      n_qubits (int): Number of qubits in the circuit (default: 10).
      layers (int): Number of cyclic re-uploading layers (default: 2).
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

        For each of the L layers, the circuit performs the following steps:
          1. Data Embedding:
             Each qubit i (0-indexed) is assigned 8 features cyclically from the 80-dimensional input.
             For each assigned feature, an RY rotation is applied with angle π*x followed by an RZ rotation with angle m_l*π*x,
             where m_l is the layer-specific multiplier determined by the cyclic pattern:
                 m_l = 1.0   if (l mod 3 == 1)
                 m_l = 0.95  if (l mod 3 == 2)
                 m_l = 1.05  if (l mod 3 == 0)
             (Note: layer count l is taken as 1-indexed for this calculation.)

          2. Entanglement:
             A simplified hybrid entanglement is applied by combining:
               - A ring entanglement: CNOT between each qubit and its immediate neighbor.
               - A skip connection: CNOT between each qubit and the qubit three positions ahead.

        Args:
            x (np.ndarray): 1D input array of shape (80,) with values in [0.0, 1.0].
        """
        n_features: int = x.shape[0]
        rotations_per_qubit: int = n_features // self.n_qubits  # Expected to be 8 for 80 features and 10 qubits

        # Loop over the cyclic re-uploading layers
        for layer in range(self.layers):
            # Determine layer-specific multiplier m_l based on (layer+1) mod 3
            layer_index = layer + 1  # Convert to 1-indexed layer number
            if layer_index % 3 == 1:
                m_l = 1.0
            elif layer_index % 3 == 2:
                m_l = 0.95
            else:  # layer_index % 3 == 0
                m_l = 1.05

            # Data encoding: apply RY then RZ rotations for each qubit
            for qubit in range(self.n_qubits):
                for j in range(rotations_per_qubit):
                    feature_index: int = qubit + self.n_qubits * j
                    # Apply RY rotation: angle = π * x[feature_index]
                    angle_ry: float = np.pi * x[feature_index]
                    qml.RY(phi=angle_ry, wires=[qubit])

                    # Apply RZ rotation: angle = m_l * π * x[feature_index]
                    angle_rz: float = m_l * np.pi * x[feature_index]
                    qml.RZ(phi=angle_rz, wires=[qubit])

            # Entanglement block: Simplified Hybrid Entanglement
            # First, apply ring entanglement: each qubit with its immediate neighbor (cyclically)
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])

            # Then, apply skip entanglement with an offset of three qubits
            for i in range(self.n_qubits):
                skip_target: int = (i + 3) % self.n_qubits
                qml.CNOT(wires=[i, skip_target])
