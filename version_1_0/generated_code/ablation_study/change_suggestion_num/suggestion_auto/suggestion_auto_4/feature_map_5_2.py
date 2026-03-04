import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AggregateReuploadingFinalFullConnectivityFeatureMap(BaseFeatureMap):
    """Aggregate Reuploading with Final Full-Connectivity Entanglement Feature Map.

    This feature map encodes 80 input features into a 10-qubit quantum circuit through 8 data reuploading layers.
    In each layer, each qubit undergoes an R_y rotation with an angle equal to π multiplied by the assigned feature value.
    The feature assignment is determined by a fixed permutation that is uniformly applied across all layers.
    After completing all data reuploading layers, a final full connectivity entanglement is executed by applying CZ gates
    between every pair of qubits. This strategy decouples the encoding and entanglement processes, preserving feature
    integrity while establishing global quantum correlations.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, permutation: list = None) -> None:
        """Initialize the Aggregate Reuploading with Final Full-Connectivity Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits, default is 10.
            n_layers (int): Number of reuploading layers, default is 8 (corresponding to 80 features).
            permutation (list): Fixed permutation for feature assignment. It maps qubit indices to feature indices
                                in each layer. Defaults to an example optimized permutation for 10 qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        # Set a default permutation if none is provided
        if permutation is None:
            # Example optimized permutation for 10 qubits
            self.permutation = [2, 5, 8, 1, 4, 7, 0, 3, 6, 9]
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Aggregate Reuploading with Final Full-Connectivity Entanglement Feature Map.

        The 80-dimensional input vector is divided into 8 reuploading layers. In each layer (l = 0, 1, ..., 7), for each qubit j (0-indexed),
        an R_y rotation is applied with angle π * x[p(j) + l*10], where p(j) is the fixed permutation mapping.
        No intermediate entanglement is applied between layers in order to preserve linear data encoding.
        After all reuploading layers are executed, a final entanglement stage is performed by applying CZ gates
        between every pair of qubits to establish full connectivity.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each value is assumed to be in the range [0, 1].
        """
        # Apply reuploading layers: each layer encodes data via single-qubit R_y rotations
        for layer in range(self.n_layers):
            for qubit in range(self.n_qubits):
                # Compute the global feature index using the fixed permutation
                feature_index = self.permutation[qubit] + layer * self.n_qubits
                feature_val = x[feature_index]
                qml.RY(phi=np.pi * feature_val, wires=[qubit])

        # Final entanglement: apply full connectivity CZ gates between every distinct pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
