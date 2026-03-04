import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicReuploadingFullyConnectedFeatureMap(BaseFeatureMap):
    """Cyclic Re-uploading with Fully Connected Entanglement Feature Map.

    This feature map encodes 80-dimensional normalized MNIST data into a quantum state by cyclically distributing
    8 features per qubit onto 10 qubits. Each feature is encoded via an RY rotation with an angle given by 1.2π times
    the feature value. After the rotations, a fully connected entanglement layer is applied, in which every pair of qubits
    is connected via a CNOT gate.

    The overall unitary is given by:
        U(x) = ∏_{l=1}^{L} [ E_full ⋅ ⨂_{i=1}^{10} ( ∏_{j=0}^{7} R_y(1.2π * x_{i+10j}) ) ],
    where E_full = ∏_{i=1}^{9} ∏_{j=i+1}^{10} CNOT(q_i, q_j).

    Attributes:
        n_qubits (int): Number of qubits used in the circuit.
        layers (int): Number of cyclic re-uploading layers in the circuit.

    Note:
        This implementation assumes the input x is a one-dimensional numpy array with shape (80,), with each value normalized
        to the range [0.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2) -> None:
        """Initialize the Cyclic Re-uploading Fully Connected Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits in the quantum circuit. Defaults to 10.
            layers (int, optional): Number of re-uploading layers. Defaults to 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        The circuit is built in L layers. In each layer, the following operations are performed:
            1. Cyclic re-uploading of data: For each qubit, 8 RY rotations are applied sequentially. The rotation
               angle for each operation is defined as 1.2π multiplied by the corresponding feature value taken cyclically 
               from the 80-dimensional input vector.
            2. Fully connected entanglement: After the rotations, every pair of qubits is entangled via CNOT gates.

        Args:
            x (np.ndarray): 1D input array with shape (80,). Each value is normalized between 0.0 and 1.0.
        """
        n_features = x.shape[0]
        rotations_per_qubit = int(n_features / self.n_qubits)  # For 80 features and 10 qubits, this is 8

        # Iterate over the number of re-uploading layers
        for layer in range(self.layers):
            # Apply RY rotations for each qubit using cyclic assignment of features
            for qubit in range(self.n_qubits):
                for j in range(rotations_per_qubit):
                    feature_index = qubit + self.n_qubits * j
                    # Compute the rotation angle using the scaling factor 1.2π
                    angle = 1.2 * np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[qubit])

            # Fully connected entanglement layer: apply CNOT gate between every pair of distinct qubits
            for i in range(self.n_qubits - 1):
                for j in range(i + 1, self.n_qubits):
                    qml.CNOT(wires=[i, j])
