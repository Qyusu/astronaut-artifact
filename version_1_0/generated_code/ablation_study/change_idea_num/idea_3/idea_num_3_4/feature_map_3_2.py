import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedGlobalMixingWithFixedPermutationMap(BaseFeatureMap):
    """Interleaved Global Mixing with Fixed Permutation Map feature map.

    This feature map reorders the 80-dimensional PCA input using a fixed, pre-optimized permutation π and
    divides the permuted data into four non-overlapping layers of 20 features each.
    For each layer ℓ (ℓ = 0, 1, 2, 3) and each qubit i (i = 0, …, n_qubits-1), the following operations are applied:
      1. An R_y rotation with angle 2π · x_{π(20ℓ + 2i + 1)} (using 1-indexed notation), which corresponds to
         x_{π(20ℓ + 2i)} in 0-indexed Python arrays.
      2. Followed by an R_z rotation with angle 2π · x_{π(20ℓ + 2i + 2)} (or x_{π(20ℓ + 2i + 1)} in 0-indexing).
    Immediately after the rotations, a global Hadamard layer (H^(⊗ n_qubits)) is applied as an interleaved 
    global mixing operator. Finally, a nearest-neighbor entanglement is implemented via sequential CNOT gates
    acting between adjacent qubits.

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector must have a length of
                        2 * n_qubits * n_layers (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 2 * n_qubits * n_layers representing the fixed
                                       permutation of feature indices. If None, a fixed permutation is generated
                                       for reproducibility.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = 2 * self.n_qubits * self.n_layers  # Expected length is 80 for default settings

        # Initialize the fixed permutation π
        if base_permutation is None:
            np.random.seed(42)
            self.base_permutation: np.ndarray = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.base_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Global Mixing with Fixed Permutation Map.

        The input x must be a 1D numpy array of length 2 * n_qubits * n_layers (80 for 10 qubits and 4 layers),
        with each element normalized to the range [0, 1].

        For each layer ℓ, the following operations are performed:
          1. For each qubit i, apply an R_y rotation with angle 2π * x[π(20ℓ + 2i + 1)] and then an R_z rotation with
             angle 2π * x[π(20ℓ + 2i + 2)]. (Note: Array indices are converted to 0-indexed form.)
          2. Apply a global Hadamard transform on all qubits.
          3. Apply nearest-neighbor entanglement using sequential CNOT gates.

        Args:
            x (np.ndarray): Input feature vector of shape (total_features,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer
        for ell in range(self.n_layers):
            # Each layer uses 20 features (2 per qubit), starting at index 20*ell
            block_start = 20 * ell
            for i in range(self.n_qubits):
                # Compute indices for rotations (convert from 1-indexed to 0-indexed):
                # R_y uses feature at position: 20ℓ + 2i + 1 (1-indexed) -> 20ℓ + 2i (0-indexed)
                # R_z uses feature at position: 20ℓ + 2i + 2 (1-indexed) -> 20ℓ + 2i + 1 (0-indexed)
                index_ry = block_start + 2 * i
                index_rz = block_start + 2 * i + 1

                # Map indices through the fixed permutation π
                feature_idx_ry = int(self.base_permutation[index_ry])
                feature_idx_rz = int(self.base_permutation[index_rz])

                # Calculate rotation angles
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply the rotations on qubit i (R_y followed by R_z)
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Apply interleaved global mixing with a Hadamard layer on all qubits
            for wire in range(self.n_qubits):
                qml.Hadamard(wires=[wire])
            
            # Apply nearest-neighbor entanglement via sequential CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
