import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if necessary can be placed here

class CyclicReuploadingRotationFeatureMap(BaseFeatureMap):
    """Cyclic Re-uploading Rotation Feature Map.

    This feature map distributes an 80-dimensional normalized MNIST input cyclically across the available qubits.
    For each qubit, a sequence of RY rotations is applied with angles given by π multiplied by the corresponding feature.
    After the rotations, a ring entanglement layer using nearest-neighbor CNOT gates is applied.
    The circuit is repeated for a number of layers (re-uploading blocks) specified by the hyperparameter 'layers'.

    The full unitary is given by:
    U(x) = \prod_{l=1}^{L} \Big[ E \Big( \bigotimes_{i=1}^{n_qubits} \prod_{j=0}^{m-1} R_y(π * x_{i+n_qubits*j}) \Big) \Big],
    where m is the number of rotations per qubit (for 80 features and 10 qubits, m = 8) and E is the ring entanglement layer:
    E = \prod_{i=0}^{n_qubits-1} CNOT(i, (i+1) mod n_qubits).

    Note: The implementation assumes the input x is a one-dimensional numpy array of shape (80,).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2) -> None:
        """Initialize the Cyclic Re-uploading Rotation Feature Map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit. Default is 10.
            layers (int): Number of re-uploading layers (L) in the circuit. Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit using cyclic re-uploading of the input data.

        The circuit consists of a series of layers. Each layer applies a set of RY rotations to every qubit using a cyclic distribution
        of the 80 input features, followed by a ring entangling layer via CNOT gates.

        Args:
            x (np.ndarray): 1D input array of features with shape (80,). Each value is normalized between 0.0 and 1.0.
        """
        n_features = x.shape[0]
        
        # Determine how many rotation operations to apply per qubit.
        # If the number of features is an exact multiple of the number of qubits, then each qubit gets n_features/n_qubits rotations.
        # Otherwise, we use a cyclic scheme by taking the ceiling and wrapping around using modulo arithmetic.
        if n_features % self.n_qubits == 0:
            rotations_per_qubit = n_features // self.n_qubits
        else:
            rotations_per_qubit = int(np.ceil(n_features / self.n_qubits))

        # Apply the cyclic re-uploading layers
        for layer in range(self.layers):
            # For each qubit, apply a series of RY rotations using its corresponding features
            for qubit in range(self.n_qubits):
                for j in range(rotations_per_qubit):
                    # Calculate the index in the feature vector cyclically
                    feature_index = qubit + self.n_qubits * j
                    feature_index = feature_index % n_features
                    angle = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[qubit])
            
            # Apply a ring entanglement layer using nearest-neighbor CNOT gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
