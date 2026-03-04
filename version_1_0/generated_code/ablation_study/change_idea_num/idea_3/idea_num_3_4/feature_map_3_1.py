import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FixedPermutationGlobalMixingMap(BaseFeatureMap):
    """Fixed Permutation Global Mixing Map feature map.

    This feature map first reorders the 80 PCA features using a fixed, pre-optimized permutation π,
    which can be determined based on the features’ explained variance or other criteria. The permuted
    data is then partitioned into four consecutive segments of 20 features each.

    For each layer ℓ (ℓ = 0, 1, 2, 3) and for each qubit i (i = 0, …, n_qubits-1), the following operations are applied:
      1. An R_y rotation with angle 2π * x_{π(20ℓ + 2i + 1)}
      2. Followed by an R_z rotation with angle 2π * x_{π(20ℓ + 2i + 2)}

    After the rotation block, a nearest-neighbor entanglement is introduced via sequential CNOT gates
    applied between adjacent qubits. Finally, a global Hadamard layer (H^(⊗n_qubits)) is applied to mix
    the qubit states and promote long-range correlations.

    The overall circuit transformation is given by:

      |Φ(x)⟩ = ∏ₗ₌₀³ [ H^(⊗ n_qubits) · U_ent · ( ⨂₍i=0₎^(n_qubits-1) R_z(2π · x_{π(20ℓ + 2i + 2)}) R_y(2π · x_{π(20ℓ + 2i + 1)}) ) ] |0⟩^(⊗ n_qubits)

    Args:
        n_qubits (int): Number of qubits to be used in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector length must be 2 * n_qubits * n_layers (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length (2 * n_qubits * n_layers) representing the fixed permutation.
                                       If None, a fixed permutation is generated for reproducibility.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None) -> None:
        """Initialize the Fixed Permutation Global Mixing Map feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            n_layers (int): Number of layers (default: 4).
            base_permutation (np.ndarray): Optional fixed permutation array of length 2 * n_qubits * n_layers.
                                           If None, a fixed permutation is generated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = 2 * self.n_qubits * self.n_layers  # Expected to be 80 for 10 qubits and 4 layers

        # Initialize the fixed base permutation π
        if base_permutation is None:
            # Generate a reproducible fixed permutation
            np.random.seed(42)
            self.base_permutation: np.ndarray = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.base_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Fixed Permutation Global Mixing Map feature map.

        The input x is expected to be a 1D numpy array of length equal to 2 * n_qubits * n_layers (80 for 10 qubits and 4 layers),
        with each element normalized to the range [0, 1].

        For each layer ℓ, the feature vector is partitioned as follows:
          - For each qubit i (from 0 to n_qubits-1):
              · Apply an R_y rotation with angle 2π * x[ π(20ℓ + 2i + 1) ],
              · Followed by an R_z rotation with angle 2π * x[ π(20ℓ + 2i + 2) ].
          - Then, implement nearest-neighbor entanglement via sequential CNOT gates between adjacent qubits.
          - Finally, apply a global Hadamard layer across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (total_features,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer
        for ell in range(self.n_layers):
            # Calculate the starting index for the current layer in the permuted feature order
            block_start = 2 * self.n_qubits * ell  # Each layer uses 2 * n_qubits features
            
            # Apply rotations for each qubit
            for i in range(self.n_qubits):
                # Determine indices for the R_y and R_z rotations in the current layer
                index_ry = block_start + 2 * i       # Corresponds to π(20ℓ + 2i + 1) in 1-indexed notation
                index_rz = block_start + 2 * i + 1   # Corresponds to π(20ℓ + 2i + 2)

                # Map through the fixed permutation π
                feature_idx_ry = int(self.base_permutation[index_ry])
                feature_idx_rz = int(self.base_permutation[index_rz])

                # Compute rotation angles
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply R_y and then R_z rotations on qubit i
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])

            # Apply nearest-neighbor entanglement via sequential CNOT gates (from qubit i to qubit i+1)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

            # Apply a global Hadamard layer across all qubits
            for i in range(self.n_qubits):
                qml.Hadamard(wires=[i])
