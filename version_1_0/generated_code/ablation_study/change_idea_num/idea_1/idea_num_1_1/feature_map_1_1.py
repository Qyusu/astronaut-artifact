import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class LayeredRingEncodingFeatureMap(BaseFeatureMap):
    """Layered Ring Encoding Feature Map.

    This feature map divides an 80-dimensional input vector into 8 groups (layers) of 10 features each.
    For each layer, each feature is linearly mapped to a rotation angle (using a scaling factor) for a single-qubit RZ gate,
    followed by a ring entanglement pattern implemented with cyclic CNOT gates. The overall unitary transformation U(x)
    is constructed as the product of these layer operations:

        U(x) = ∏[layer=1 to 8] ( ⊗[qubit=1 to 10] RZ(2π * x[10*(layer-1) + qubit]) ) · (CNOT ring entanglement)

    The hyperparameters include the number of layers and the scaling factor (default is 2π).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, scaling_factor: float = 2 * np.pi) -> None:
        """Initialize the Layered Ring Encoding Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            n_layers (int, optional): Number of layers (each encoding 10 features). Default is 8.
            scaling_factor (float, optional): Factor to scale the input features when mapping to rotation angles. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scaling_factor: float = scaling_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the layered ring encoding feature map.

        The 80-dimensional input x is partitioned into 8 layers, each applying:
            1. A data encoding layer: each of the 10 features is mapped linearly to a rotation angle for a RZ gate
               on one qubit.
            2. A ring entanglement layer: a cyclic pattern of CNOT gates entangles the qubits.

        Args:
            x (np.ndarray): The input data array of shape (80,).
        """
        # Iterate over layers. Each layer uses 10 consecutive features from x.
        for layer in range(self.n_layers):
            # Data encoding: Apply RZ rotation for each qubit using the corresponding feature
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = self.scaling_factor * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])

            # Ring entanglement: Apply CNOT gates in a cyclic manner
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            # Complete the ring: connect last qubit back to the first
            qml.CNOT(wires=[self.n_qubits - 1, 0])
