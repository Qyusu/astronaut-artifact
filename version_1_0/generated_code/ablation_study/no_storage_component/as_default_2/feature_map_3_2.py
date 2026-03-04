import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FullyGlobalPermutedDualAxisFeatureMap(BaseFeatureMap):
    """Fully-Global Permuted Dual-Axis Feature Map.
    
    This feature map partitions an 80-dimensional PCA-reduced input into 10 equal segments, with each qubit
    initially encoding 8 features. In each layer l, a predetermined permutation P_l redistributes the 80 features
    among the qubits, enabling dynamic feature assignment across layers. Depending on the layer index, dual-axis
    rotations are applied in different orders: for odd layers, an R_y rotation is followed by an R_z rotation; for even
    layers, the order is reversed. Both rotations use angles computed as 2π times the corresponding (permuted) feature
    value. After the rotations, a fully-connected entanglement layer is applied via controlled-Z (CZ) gates between
    every pair of qubits to capture comprehensive global correlations.
    
    Overall, the circuit is given by:
    
      Φ(x) = ∏ₗ₌₁ᴸ [ U_CZ^(global) · ⨂ⱼ₌₁¹⁰ ∏ᵣ₌₁⁸ ( χₗ(2π · x_{P_l(8(j-1)+r)}) ) ] |0⟩,
    
    where
      χₗ(x) = { R_y(x) R_z(x), if l is odd
                 R_z(x) R_y(x), if l is even }
      and
      U_CZ^(global) = ∏₁≤i<j≤10 CZ(i,j).
    
    Note: In this implementation, 0-indexing is used. The input x is assumed to be an 80-dimensional numpy array with
          values in [0, 1].
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Fully-Global Permuted Dual-Axis Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            reps (int, optional): Number of layers (repetitions) to apply. Default is 2.
            input_dim (int, optional): Dimensionality of the input data. Default is 80. Must be divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = input_dim

        if self.input_dim % self.n_qubits != 0:
            raise ValueError(f"input_dim ({self.input_dim}) must be divisible by n_qubits ({self.n_qubits}).")

        # Number of features assigned to each qubit
        self.group_size: int = self.input_dim // self.n_qubits

        # Generate a fixed permutation for each layer; each permutation reorders the indices [0, input_dim-1]
        rng = np.random.default_rng(seed=42)
        self.permutations = [rng.permutation(self.input_dim) for _ in range(self.reps)]

    def _apply_global_entanglement(self) -> None:
        """Apply a fully-connected global entanglement layer using CZ gates between every pair of qubits.
        """
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Fully-Global Permuted Dual-Axis Feature Map.
        
        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,). Values are assumed to be normalized in [0, 1].
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")

        for layer in range(self.reps):
            # Retrieve the fixed permutation for the current layer
            perm = self.permutations[layer]
            
            # Apply dual-axis rotations to each qubit based on its allocated (permuted) features
            for qubit in range(self.n_qubits):
                for r in range(self.group_size):
                    # Map the local feature index through the permutation
                    permuted_index = perm[qubit * self.group_size + r]
                    angle: float = 2 * np.pi * x[permuted_index]

                    # For odd layers (1-indexed), apply R_y followed by R_z; for even layers, reverse the order
                    if (layer + 1) % 2 == 1:
                        qml.RY(phi=angle, wires=[qubit])
                        qml.RZ(phi=angle, wires=[qubit])
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
                        qml.RY(phi=angle, wires=[qubit])
            
            # Apply the fully-connected global entanglement layer using CZ gates
            self._apply_global_entanglement()
