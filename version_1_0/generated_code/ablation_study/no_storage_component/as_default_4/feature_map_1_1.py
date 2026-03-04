import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added here if needed


class LayeredDataReuploadingFeatureMap(BaseFeatureMap):
    """
    Layered Data Re-uploading Feature Map

    This quantum feature map partitions an 80-dimensional input vector into eight groups (layers),
    each of which contains features for 10 qubits. In every layer, each qubit undergoes an R_y rotation
    where the rotation angle is given by (scaling constant) * (normalized feature value). Following the
    rotations, a circular entanglement layer is applied using CNOT gates. The order of entanglement alternates
    between forward and reverse cyclic sequences between layers.

    The resulting state is given by:
      Φ(x) = ∏_{ℓ=1}^{8} [ E^(ℓ) ( ⨂_{j=1}^{10} R_y(π * x_{10(ℓ-1)+j}) ) ] |0>^(⊗10)

    The hyperparameters `scaling` and `layers` are non-trainable and help tailor the encoding to the dataset properties.

    Note: This implementation assumes input vectors of length (n_qubits * layers) where by default n_qubits=10 and layers=8,
    resulting in an 80-dimensional input.
    """

    def __init__(self, n_qubits: int = 10, scaling: float = np.pi, layers: int = 8) -> None:
        """
        Initialize the Layered Data Re-uploading Feature Map.

        Args:
            n_qubits (int): Number of qubits to be used. Default is 10.
            scaling (float): Fixed non-trainable scaling constant for feature encoding. Default is π.
            layers (int): Number of layers (groups) to split the input data into. Default is 8 (for an 80-dimensional input).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.layers: int = layers

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit of the feature map based on the input vector x.

        The 80-dimensional input x is partitioned into 'layers' groups (each of size n_qubits).
        In each layer, each qubit is rotated about the Y-axis by an angle equal to scaling * x_i, and then
        a circular entanglement operation using CNOT gates is applied. The entanglement order alternates between
        forward and reverse cyclic sequences with each new layer.

        Args:
            x (np.ndarray): Input data array with shape (n_qubits * layers,) e.g. (80,).

        Raises:
            ValueError: If the input vector x does not have the expected length.
        """
        expected_length = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Loop over each layer
        for layer in range(self.layers):
            # Apply RY rotations for each qubit in this layer with data re-uploading
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                theta = self.scaling * float(x[feature_index])
                qml.RY(phi=theta, wires=[qubit])

            # Apply a circular entanglement layer using CNOT gates
            if layer % 2 == 0:
                # Forward cyclic entanglement: 0->1, 1->2, ..., (n_qubits-1) -> 0
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Reverse cyclic entanglement: (n_qubits-1)->(n_qubits-2), ..., 1->0, 0 -> (n_qubits-1)
                for qubit in range(self.n_qubits - 1, 0, -1):
                    qml.CNOT(wires=[qubit, qubit - 1])
                qml.CNOT(wires=[0, self.n_qubits - 1])
