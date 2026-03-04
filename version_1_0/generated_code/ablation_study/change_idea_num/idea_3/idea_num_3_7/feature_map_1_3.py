import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationAndBasisChangeFeatureMap(BaseFeatureMap):
    """Permutation and Basis-Change Feature Map.

    This feature map assigns the 80 input features to an 8-layer structure on a 10-qubit system. In each layer, a cyclic permutation function
    is used to assign the features uniquely to each qubit. First, Hadamard gates are applied to all qubits to create a balanced superposition.
    Then, each qubit is rotated about the y-axis by an angle equal to π multiplied by the corresponding feature value.
    Finally, a ring of controlled-Z (CZ) gates is applied to entangle the qubits.

    The overall unitary for the feature map is:
      U(x) = ∏_{l=1}^{8} [ U_ent^(l) · (H^(⊗10) · (⊗_{i=1}^{10} R_y(π · x_{p(l,i)})) ) ],
    where the permutation function for assigning features is defined as
      p(l, i) = ((i + l - 2) mod 10) + 10*(l-1) + 1  (with 1-indexing).
    In this implementation we use 0-indexing so that for layer l (0 ≤ l ≤ 7) and qubit i (0 ≤ i ≤ 9):
      feature_index = ((i + l) % 10) + 10 * l
    and the entangler U_ent^(l) is implemented as a ring of CZ gates connecting qubit i to qubit (i+1) mod 10.

    Note:
      - The default number of qubits is 10 and the default number of layers is 8, implying 80 input features in total.
      - The rotations are fixed and non-trainable.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8) -> None:
        """Initialize the Permutation and Basis-Change Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits, corresponding to the number of features per layer. Default is 10.
            num_layers (int, optional): Number of layers in the circuit. Default is 8 (total features = 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        The input vector x (of shape (80,)) is divided into num_layers (default 8) layers. In each layer:
          1. A cyclic permutation assigns a unique feature to each qubit:
             feature_index = ((qubit + layer) % n_qubits) + n_qubits * layer
          2. Hadamard gates are applied on all qubits to create a balanced superposition.
          3. An R_y rotation is applied on each qubit with angle π times the corresponding feature value.
          4. A ring of CZ gates is applied to entangle the qubits.

        Args:
            x (np.ndarray): Input data array with shape (n_qubits * num_layers, i.e., 80 by default).
        """
        expected_features = self.num_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features (got {x.shape[0]})")

        # Loop over each layer
        for layer in range(self.num_layers):
            # Apply Hadamard gates on all qubits
            for qubit in range(self.n_qubits):
                qml.Hadamard(wires=[qubit])

            # Data encoding: apply R_y rotations with angle = π * feature value from permuted input
            for qubit in range(self.n_qubits):
                # Compute feature index using cyclic permutation: convert 1-indexed p(l,i) to 0-indexed
                feature_index = ((qubit + layer) % self.n_qubits) + self.n_qubits * layer
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])

            # Entanglement layer: apply a ring of controlled-Z (CZ) gates
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, target])
