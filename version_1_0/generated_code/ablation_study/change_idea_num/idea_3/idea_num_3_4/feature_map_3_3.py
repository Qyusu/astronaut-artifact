import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridHighLowVarianceFixedMixingMap(BaseFeatureMap):
    """Hybrid High-Low Variance Fixed Mixing Map feature map.

    This feature map assumes that the 80 PCA features have been ordered by explained variance
    using a fixed permutation π. This ordering splits the features into two groups:
      - The top 40 (high variance) used for R_y rotations
      - The bottom 40 (low variance) used for R_z rotations

    The circuit is structured into four layers. In each layer ℓ (ℓ = 0, 1, 2, 3) and for each qubit i
    (i = 0, …, n_qubits-1), the following operations are performed:
      1. The high-variance feature selected by π_high is used for an R_y rotation with angle 2π · x
      2. The low-variance feature selected by π_low is used for an R_z rotation with angle 2π · x
      3. A nearest-neighbor entangling block is applied using sequential CNOT gates
      4. A global Hadamard layer (acting on all qubits) mixes the qubit states

    Overall, the circuit implements the mapping:
      |Φ(x)⟩ = ∏ₗ₌₀³ [ H^(⊗ n_qubits) • U_ent • ( ⨂₍i=0₎^(n_qubits-1) R_z(2π · x_{π_low(10ℓ+i)}) R_y(2π · x_{π_high(10ℓ+i)}) ) ] |0⟩^(⊗ n_qubits)
    where the indices are interpreted in 0-indexed form.

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector must have length 2 * n_qubits * n_layers (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed permutation ordering of features by explained variance.
                                       The first 40 entries correspond to high-variance features and the last 40 to low-variance features.
                                       If None, a fixed permutation is generated for reproducibility.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None) -> None:
        """Initialize the Hybrid High-Low Variance Fixed Mixing Map feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            n_layers (int): Number of layers (default: 4).
            base_permutation (np.ndarray): Optional 1D numpy array of length 80 representing the fixed permutation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = 2 * self.n_qubits * self.n_layers  # Expected to be 80

        # Initialize the fixed permutation ordering
        if base_permutation is None:
            # For reproducibility, generate a fixed permutation of 0,...,79
            np.random.seed(42)
            perm = np.random.permutation(self.total_features)
        else:
            perm = np.array(base_permutation)
            if perm.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")

        # Split the permutation into high-variance and low-variance groups
        # The first 40 indices (in the permuted order) are considered high variance,
        # and the remaining 40 are low variance
        self.pi_high = perm[:self.total_features // 2]
        self.pi_low = perm[self.total_features // 2:]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid High-Low Variance Fixed Mixing Map.

        The input x must be a 1D numpy array of length 80 (for 10 qubits and 4 layers), with each element normalized
        to the range [0, 1].

        For each layer ℓ (0 to 3) and for each qubit i (0 to n_qubits-1), the circuit applies:
          - An R_y rotation with angle 2π * x[π_high(10ℓ + i)] (encoding high-variance information)
          - An R_z rotation with angle 2π * x[π_low(10ℓ + i)] (encoding low-variance information)
          - A nearest-neighbor entanglement block via sequential CNOT gates
          - A global Hadamard layer across all qubits

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer
        for ell in range(self.n_layers):
            # For each qubit in the layer
            for i in range(self.n_qubits):
                # Compute the index within the layer (0 to 9)
                index = 10 * ell + i

                # Retrieve the feature for R_y from the high-variance group and for R_z from the low-variance group
                angle_ry = 2 * np.pi * x[int(self.pi_high[index])]
                angle_rz = 2 * np.pi * x[int(self.pi_low[index])]

                # Apply the rotations: first R_y then R_z
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Apply nearest-neighbor entanglement using sequential CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Apply global Hadamard mixing across all qubits
            for wire in range(self.n_qubits):
                qml.Hadamard(wires=[wire])
