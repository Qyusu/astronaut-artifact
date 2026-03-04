import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class AdaptiveLinearRotationalEmbedding(BaseFeatureMap):
    """Adaptive Linear Rotational Embedding feature map.

    This quantum feature map implements an 8-layer circuit which processes an 80-dimensional
    input vector. The input is partitioned into 8 groups (layers) of 10 features each.
    In every layer, each qubit undergoes a single-qubit RY rotation with an angle computed as
    2π multiplied by the corresponding feature value. After the rotations, a ring entanglement is
    established via nearest-neighbor Controlled-Z (CZ) gates arranged in a cyclic manner.

    This design leverages the PCA preprocessing of data, with features normalized in the range [0, 1],
    to align effectively with the 2π periodicity of the rotations. Although the design is conceptually
    independent of the number of qubits, it is configured here for a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Adaptive Linear Rotational Embedding feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            n_layers (int, optional): Number of layers (i.e., groups to process the input data).
                                      Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        # For an 80-dimensional input, we require that n_qubits * n_layers == 80
        self.total_features: int = self.n_qubits * self.n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Adaptive Linear Rotational Embedding feature map.

        The circuit is composed of n_layers layers. In each layer:
          - Each of the n_qubits undergoes a RY rotation with an angle of 2π multiplied by the corresponding feature value.
          - A ring entanglement is applied via CZ gates between neighboring qubits, including a connection
            from the last qubit back to the first.

        Args:
            x (np.ndarray): Input data, assumed to have shape (80,) where the 80 features are organized
                            as n_layers groups of n_qubits each.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")

        # Loop over each layer
        for layer in range(self.n_layers):
            # Apply RY rotations using the corresponding group of features
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                angle = 2.0 * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=q)
            
            # Establish ring entanglement with nearest-neighbor CZ gates
            for q in range(self.n_qubits - 1):
                qml.CZ(wires=[q, q + 1])
            # Complete the ring by connecting the last qubit with the first
            qml.CZ(wires=[self.n_qubits - 1, 0])