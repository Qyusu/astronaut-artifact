import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LayeredDataReuploadingFeatureMap(BaseFeatureMap):
    """Layered Data Reuploading Feature Map class.

    This feature map divides the 80-dimensional input into groups corresponding to each qubit,
    applies single-qubit rotations based on fixed linear functions of the input features (data embedding),
    and then entangles the qubits in a ring topology using CNOT gates.
    The operations are repeated for a specified number of layers, enabling data reuploading.

    Attributes:
        n_qubits (int): The number of qubits.
        layers (int): The number of layers in the feature map.
        weight_y (np.ndarray): Non-trainable weight coefficients for RY rotations per layer per qubit.
        weight_z (np.ndarray): Non-trainable weight coefficients for RZ rotations per layer per qubit.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2, weight_y: np.ndarray = None, weight_z: np.ndarray = None) -> None:
        """Initialize the Layered Data Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers in the feature map. Defaults to 2.
            weight_y (np.ndarray, optional): Weight coefficients for RY rotations. Should have shape (layers, n_qubits).
                                               Defaults to None, in which case a default array of ones is used.
            weight_z (np.ndarray, optional): Weight coefficients for RZ rotations. Should have shape (layers, n_qubits).
                                               Defaults to None, in which case a default array of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

        # Check that the input feature vector length (80) can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for correct grouping of features.")

        # Set default weight coefficients if none provided
        if weight_y is None:
            self.weight_y: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            self.weight_y = weight_y

        if weight_z is None:
            self.weight_z: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            self.weight_z = weight_z

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of Layered Data Reuploading Feature Map.

        The input data, an 80-dimensional vector, is divided into groups, each corresponding to one qubit.
        For each layer:
            - Each qubit undergoes an RY rotation followed by an RZ rotation with angles determined by a weighted sum of its assigned features.
            - A ring of CNOT gates is applied for entanglement among qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        group_size: int = 80 // self.n_qubits

        # Loop over each layer
        for layer in range(self.layers):
            # Data encoding: apply RY and RZ rotations on each qubit based on its assigned group of features
            for qubit in range(self.n_qubits):
                start_index: int = qubit * group_size
                end_index: int = (qubit + 1) * group_size
                group_sum: float = float(np.sum(x[start_index:end_index]))

                # Compute rotation angles using predetermined (non-trainable) weights
                angle_y: float = float(self.weight_y[layer, qubit] * group_sum)
                angle_z: float = float(self.weight_z[layer, qubit] * group_sum)

                qml.RY(phi=angle_y, wires=[qubit])
                qml.RZ(phi=angle_z, wires=[qubit])
            
            # Entanglement: apply CNOT gates in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # Note: Error mitigation strategies such as dynamical decoupling and measurement error mitigation
            # are conceptually beneficial on noisy hardware. Their implementation depends on hardware-specific
            # controls and is not explicitly represented using the available PennyLane operations.
