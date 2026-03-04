import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below this line if needed


class SimplifiedFixedCrossGroupRYFeatureMap(BaseFeatureMap):
    """
    Simplified Fixed Cross-Group RY Feature Map.

    This feature map divides 80 normalized PCA features into 8 sequential layers, each on a 10-qubit circuit layer. 
    For each layer:
      1. Each qubit is rotated using an RY gate with an angle equal to π times the corresponding feature value.
      2. A cyclic entanglement is established by applying CZ gates between neighboring qubits in a ring topology.
      3. A fixed cross-group entanglement is applied by connecting qubit pairs: (1,6), (2,7), (3,8), (4,9) and (5,10).
         Note: Qubit indices are zero-indexed so that the pairs become (0,5), (1,6), (2,7), (3,8), (4,9).

    Formula:
      U(x) = ∏_{l=0}^{7} [ ⨂_{i=1}^{10} RY(π * x_{10l+i}) · (∏_{i=1}^{10} CZ_{i, i+1}) · (∏_{(j,k)∈S} CZ_{j,k}) ]
      where S = {(1,6), (2,7), (3,8), (4,9), (5,10)}.

    Args:
        n_qubits (int): Number of qubits (expected to be 10 for the simulator).
        reps (int, optional): Number of layers. Defaults to 8 (which corresponds to 80 features).
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Simplified Fixed Cross-Group RY Feature Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the current simulator).
            reps (int, optional): Number of layers. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.total_dim: int = self.reps * self.n_qubits  # Expecting 80 features

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Fixed Cross-Group RY Feature Map.

        The input 80-dimensional vector is divided into 8 layers. For each layer:
          1. Apply an RY rotation on each qubit with angle π * feature value.
          2. Apply cyclic CZ gates in a ring topology among neighboring qubits.
          3. Apply fixed cross-group CZ gates connecting qubits (0,5), (1,6), (2,7), (3,8), (4,9).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_dim:
            raise ValueError(f"Expected input vector of length {self.total_dim}, but got {len(x)}")

        # Process each layer sequentially
        for layer in range(self.reps):
            # Extract the 10 features corresponding to the current layer
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            layer_features = x[start_idx:end_idx]

            # 1. Apply RY rotations: angle = π * feature value for each qubit
            for qubit in range(self.n_qubits):
                angle = np.pi * float(layer_features[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Cyclic entanglement: apply CZ gates to form a ring
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 3. Fixed cross-group entanglement: apply CZ gates between fixed qubit pairs
            # Qubit pair mappings: (1,6) -> (0,5), (2,7) -> (1,6), (3,8) -> (2,7), (4,9) -> (3,8), (5,10) -> (4,9)
            fixed_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
            for pair in fixed_pairs:
                qml.CZ(wires=list(pair))
