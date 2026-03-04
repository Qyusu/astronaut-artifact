import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedPostEntanglementHadamardMap(BaseFeatureMap):
    """Simplified Post-Entanglement Hadamard Map feature map.

    This feature map orders the 80 PCA features using a fixed dual-objective permutation that takes into account
    both explained variance and pairwise correlation. The ordered features are segmented into four layers (each
    with 20 features) and mapped onto a 10-qubit circuit by assigning two features per qubit. For each layer ℓ
    (ℓ = 0, 1, 2, 3) and for each qubit i (i = 0, …, 9), an R_y rotation is applied with angle 2π · x_{π*(20ℓ + 2i + 1)}
    (with appropriate 0-index conversion), followed by an R_z rotation with angle 2π · x_{π*(20ℓ + 2i + 2)}.
    After the dual-axis rotations, a standard nearest-neighbor entanglement operator is applied using CNOT gates
    connecting qubits i to (i+1) mod 10. Finally, a global Hadamard transform (H^(⊗10)) is applied to mix the
    entangled state and reinforce long-range correlations. This design minimizes circuit depth while maximizing
    expressivity using only non-trainable, linear operations.

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector must have length 2 * n_qubits * n_layers
                        (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the dual-objective fixed permutation π*.
                                       If None, a fixed permutation is generated for reproducibility.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None) -> None:
        """Initialize the Simplified Post-Entanglement Hadamard Map feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            n_layers (int): Number of layers (default: 4).
            base_permutation (np.ndarray): Optional 1D numpy array of length 2 * n_qubits * n_layers (80 by default) representing the dual-objective permutation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = 2 * self.n_qubits * self.n_layers  # Should be 80 for 10 qubits and 4 layers

        if base_permutation is None:
            # Generate a fixed permutation for reproducibility using a fixed random seed
            np.random.seed(42)
            self.dual_permutation: np.ndarray = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.dual_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Post-Entanglement Hadamard Map.

        The input x is expected to be a 1D numpy array of length 2 * n_qubits * n_layers (80 for 10 qubits and 4 layers),
        with each element normalized to the [0, 1] range. For each layer ℓ, the following operations are performed:
          1. For each qubit i:
             - Apply an R_y rotation with angle 2π * x[π*(20ℓ + 2i + 1)] (0-indexed as 20ℓ + 2i).
             - Then apply an R_z rotation with angle 2π * x[π*(20ℓ + 2i + 2)] (0-indexed as 20ℓ + 2i + 1).
          2. Apply nearest-neighbor entanglement via CNOT gates connecting each qubit i to qubit (i+1) mod n_qubits.
          3. Apply a global Hadamard transform on all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer
        for ell in range(self.n_layers):
            block_start = 20 * ell  # Each layer uses 20 features
            for i in range(self.n_qubits):
                # Compute indices in the current layer for R_y and R_z rotations
                idx_ry = block_start + 2 * i
                idx_rz = block_start + 2 * i + 1

                # Map via the dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])

                # Compute rotation angles
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply the rotations on qubit i: R_y followed by R_z
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])

            # Apply nearest-neighbor entanglement (CNOT gates with modular wrapping)
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])

            # Apply a global Hadamard transform on all qubits
            for i in range(self.n_qubits):
                qml.Hadamard(wires=[i])
