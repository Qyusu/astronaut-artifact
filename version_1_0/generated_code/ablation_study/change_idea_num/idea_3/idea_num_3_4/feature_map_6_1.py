import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SplitHadamardWithOverlappingSegmentationMap(BaseFeatureMap):
    """Split Hadamard with Overlapping Segmentation Map feature map.

    This feature map implements a quantum encoding where the 80 pre-normalized input features (e.g., PCA-reduced and scaled to [0,1])
    are first reordered using a fixed dual-objective permutation (π*) based on explained variance and inter-feature correlation.
    The permuted features are divided into four layers, but with an intentional overlap introduced via a constant offset (δ).
    For each layer ℓ (ℓ = 0, 1, 2, 3) and for each qubit i (i = 0, …, 9), the following operations are applied:
      - An R_y rotation with angle 2π · x[π*((20ℓ + 2i + 1 + δ) mod 80)],
      - Followed by an R_z rotation with angle 2π · x[π*((20ℓ + 2i + 2 + δ) mod 80)].
    After the rotations, a global Hadamard transform (H^(⊗10)) is applied to mix the state,
    then a nearest-neighbor entanglement block (using CNOT gates connecting qubits i to (i+1) mod 10) is executed,
    and finally a second global Hadamard transform is applied to reinforce both local and long-range correlations.

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4), so that the expected input feature vector length is 2 * n_qubits * n_layers (80 by default).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed dual-objective permutation (π*).
                                       If None, a fixed permutation is generated for reproducibility.
        offset (int): The constant offset δ added to the feature index assignment to create overlapping segmentation (default: 5).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, offset: int = 5) -> None:
        """Initialize the Split Hadamard with Overlapping Segmentation Map feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            n_layers (int): Number of layers (default: 4).
            base_permutation (np.ndarray): Optional 1D numpy array of length 80 representing the dual-objective permutation π*.
            offset (int): Constant offset δ to introduce overlap (default: 5).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.offset = offset
        self.total_features = 2 * self.n_qubits * self.n_layers  # Expected to be 80 for 10 qubits and 4 layers

        if base_permutation is None:
            # Generate a fixed dual-objective permutation for reproducibility
            np.random.seed(42)
            self.dual_permutation = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.dual_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Split Hadamard with Overlapping Segmentation Map feature map.

        The input x must be a 1D numpy array of length 2 * n_qubits * n_layers (80 for default settings), with values in [0,1].
        For each layer ℓ, and for each qubit i, the circuit applies:
          1. An R_y rotation with angle 2π * x[π*((20ℓ + 2i + 1 + offset) mod total_features)],
          2. Followed by an R_z rotation with angle 2π * x[π*((20ℓ + 2i + 2 + offset) mod total_features)].
          3. A global Hadamard transform (H^(⊗10)).
          4. Nearest-neighbor entanglement via CNOT gates (qubit i to qubit (i+1) mod n_qubits).
          5. A second global Hadamard transform to mix the entangled state.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Iterate over each layer
        for ell in range(self.n_layers):
            # For each qubit in the current layer, apply dual-axis rotations using overlapping segmentation
            for i in range(self.n_qubits):
                # Compute indices with offset:
                # Using the formula: index for R_y = (20ℓ + 2i + 1 + offset) mod total_features
                # and index for R_z = (20ℓ + 2i + 2 + offset) mod total_features.
                idx_ry = (20 * ell + 2 * i + 1 + self.offset) % self.total_features
                idx_rz = (20 * ell + 2 * i + 2 + self.offset) % self.total_features

                # Map through the dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])

                # Compute rotation angles
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply R_y rotation followed by R_z rotation on qubit i
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])

            # First global Hadamard transform
            for i in range(self.n_qubits):
                qml.Hadamard(wires=[i])

            # Nearest-neighbor entanglement (lean CNOT chain with wrap-around)
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])

            # Second global Hadamard transform
            for i in range(self.n_qubits):
                qml.Hadamard(wires=[i])
