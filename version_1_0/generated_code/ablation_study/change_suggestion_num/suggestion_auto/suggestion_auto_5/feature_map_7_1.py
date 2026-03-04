import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below this line if needed


class InterleavedSkipAlternatingCrossGroupRYFeatureMap(BaseFeatureMap):
    """
    Interleaved Skip & Alternating Cross-Group RY Feature Map.

    This feature map encodes 80 normalized PCA features onto a 10-qubit quantum circuit using 8 sequential layers.
    For each layer:
      1. Each qubit is rotated by an RY gate with an angle equal to π times its assigned PCA feature.
      2. A cyclic entanglement is established by applying CZ gates between adjacent qubits (i and i+1 modulo 10).
      3. Additional skip entanglement is applied via CZ gates between qubits separated by one qubit (i and i+2 modulo 10).
      4. An alternating cross-group entanglement stage is then applied: 
         - On even-indexed layers (l mod 2 == 0), a fixed pairing S₁ = {(1,6), (2,7), (3,8), (4,9), (5,10)} is used (0-indexed as (0,5), (1,6), (2,7), (3,8), (4,9)).
         - On odd-indexed layers (l mod 2 == 1), an alternative pairing S₂ = {(1,7), (2,8), (3,9), (4,10), (5,6)} is applied (0-indexed as (0,6), (1,7), (2,8), (3,9), (4,5)).

    The overall unitary for input x is given by:
      U(x) = ∏_{l=0}^{7} [ (⊗_{i=1}^{10} RY(π·x_{10l+i})) · (∏_{i=1}^{10} CZ_{i,i+1}) · (∏_{i=1}^{10} CZ_{i,i+2}) · (∏_{(j,k)∈S_l} CZ_{j,k}) ]
    where S_l = S₁ if l mod 2 = 0 and S_l = S₂ if l mod 2 = 1.

    Args:
        n_qubits (int): Number of qubits (expected to be 10 for the simulator).
        reps (int, optional): Number of layers. Defaults to 8 (80 features in total).
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Interleaved Skip & Alternating Cross-Group RY Feature Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            reps (int, optional): Number of layers. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.total_dim: int = self.reps * self.n_qubits  # Total number of features (80 expected)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Skip & Alternating Cross-Group RY Feature Map.

        The input vector x of 80 features is divided into 8 groups of 10 features each and encoded sequentially over 8 layers.
        Each layer applies the following operations on a 10-qubit circuit:
          1. RY rotations: Each qubit is rotated by RY(π * feature_value).
          2. Cyclic entanglement: CZ gates between qubits i and (i+1) mod 10.
          3. Skip entanglement: CZ gates between qubits i and (i+2) mod 10.
          4. Alternating cross-group entanglement:
             - For even-indexed layers (l mod 2 == 0): use S₁ = {(0,5), (1,6), (2,7), (3,8), (4,9)}.
             - For odd-indexed layers (l mod 2 == 1): use S₂ = {(0,6), (1,7), (2,8), (3,9), (4,5)}.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_dim:
            raise ValueError(f"Expected input vector of length {self.total_dim}, but got {len(x)}")

        # Process each of the 8 layers
        for layer in range(self.reps):
            # Determine the slice for the current layer
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            layer_features = x[start_idx:end_idx]

            # 1. Apply RY rotations on each qubit (each rotation angle is π times the corresponding feature)
            for qubit in range(self.n_qubits):
                angle = np.pi * float(layer_features[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Apply cyclic entanglement: CZ gates between adjacent qubits (forming a ring topology)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 3. Apply skip entanglement: CZ gates between qubits separated by one qubit (i and i+2 modulo n_qubits)
            for qubit in range(self.n_qubits):
                skip_qubit = (qubit + 2) % self.n_qubits
                qml.CZ(wires=[qubit, skip_qubit])

            # 4. Apply alternating cross-group entanglement based on the layer index
            if layer % 2 == 0:
                # For even-indexed layers, use S₁ = {(0,5), (1,6), (2,7), (3,8), (4,9)}
                cross_group_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
            else:
                # For odd-indexed layers, use S₂ = {(0,6), (1,7), (2,8), (3,9), (4,5)}
                cross_group_pairs = [(0, 6), (1, 7), (2, 8), (3, 9), (4, 5)]

            for pair in cross_group_pairs:
                qml.CZ(wires=list(pair))
