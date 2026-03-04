import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below this line if needed


class FinalLayerCrossGroupRYFeatureMap(BaseFeatureMap):
    """
    Final Layer Cross-Group RY Feature Map.

    This feature map encodes an 80-dimensional normalized PCA feature vector onto a quantum circuit arranged in 8 layers.
    For each layer:
      1. Each of the 10 qubits is rotated by an RY gate with an angle equal to π times the corresponding feature value.
      2. Cyclic CZ (controlled-Z) gates are applied between adjacent qubits (in a ring topology) to capture local correlations.

    After processing all layers, a final global entanglement stage is applied where fixed CZ gates are executed between specific qubit pairs.
    The fixed pairing pattern connects qubits (1,6), (2,7), (3,8), (4,9), and (5,10) using 1-indexing. In zero-indexed form, these pairs are
    (0,5), (1,6), (2,7), (3,8), and (4,9).

    The overall unitary is given by:
      U(x) = [∏_{l=0}^{7} ( ⨂_{i=1}^{10} RY(π * x_{10l+i}) · (∏_{i=1}^{10} CZ_{i,i+1}) )] · (∏_{(j,k) ∈ S} CZ_{j,k})
    where S = {(1,6), (2,7), (3,8), (4,9), (5,10)} (using 1-indexing).

    Args:
        n_qubits (int): Number of qubits (expected to be 10 for the current simulator).
        reps (int, optional): Number of layers. Defaults to 8 (80 features in total).
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Final Layer Cross-Group RY Feature Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            reps (int, optional): Number of layers. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.total_dim: int = self.reps * self.n_qubits  # Total number of features (80 expected)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Final Layer Cross-Group RY Feature Map.

        The 80-dimensional input vector is divided into 8 layers of 10 features each. For each layer:
          1. Apply RY rotations on all qubits with an angle equal to π times the corresponding feature value.
          2. Apply cyclic CZ entanglement between neighboring qubits in a ring topology.
        After all layers have been processed, apply a final global entanglement stage using fixed qubit pairings.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_dim:
            raise ValueError(f"Expected input vector of length {self.total_dim}, but got {len(x)}")

        # Process each of the 8 layers
        for layer in range(self.reps):
            # Extract the 10 features for the current layer
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            layer_features = x[start_idx:end_idx]

            # 1. Apply RY rotations on each qubit in the layer
            for qubit in range(self.n_qubits):
                angle = np.pi * float(layer_features[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Apply cyclic entanglement: CZ gates between adjacent qubits in a ring
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

        # Final global entanglement stage
        # Apply fixed CZ gates between qubit pairs:
        # Given pairs (1,6), (2,7), (3,8), (4,9), (5,10) in 1-indexing translate to (0,5), (1,6), (2,7), (3,8), (4,9) in 0-indexing
        fixed_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        for pair in fixed_pairs:
            qml.CZ(wires=list(pair))
