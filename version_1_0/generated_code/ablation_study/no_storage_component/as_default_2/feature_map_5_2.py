import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FixedPermutationConsistentDualAxisGlobalEntanglementMap(BaseFeatureMap):
    """Fixed Permutation Consistent Dual-Axis Global Entanglement Map.
    
    This feature map partitions an 80-dimensional PCA-reduced input into 10 qubits, with each qubit encoding 8 features.
    A single fixed permutation P, determined by classical feature analysis techniques (e.g., via mutual information),
    is applied to reorder the input features uniformly across all layers. This fixed mapping guarantees a consistent mixing of
    diverse features on every qubit. 
    
    After the permutation, each qubit encodes its 8 assigned features using a dual-axis rotation sequence: an R_y rotation
    immediately followed by an R_z rotation, with each rotation angle set to 2π times the corresponding (permuted) feature value.
    This dual-rotation strategy preserves both amplitude and phase information in a strictly linear manner.
    
    Following the local rotations, a fully-connected global entanglement layer is applied using controlled-Z (CZ) gates between
    every pair of qubits. The overall circuit is repeated for a specified number of layers (reps), deepening the quantum state
    encoding while ensuring robust global feature correlations.
    
    Mathematically, the feature map is described as:

      Φ(x) = ∏ₗ₌₁ᴸ \Bigg( \Big[\bigotimes_{j=1}^{10} \prod_{r=1}^{8} R_z(2π·x_{P(8(j-1)+r)}) R_y(2π·x_{P(8(j-1)+r)})\Big] · \prod_{1 ≤ i < j ≤ 10} CZ(i, j) \Bigg)|0⟩.

    Note: In this implementation, 0-indexing is used. The input x is assumed to be an 80-dimensional numpy array with values in [0, 1].
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Fixed Permutation Consistent Dual-Axis Global Entanglement Map.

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

        # Each qubit encodes an equal segment of the input
        self.group_size: int = self.input_dim // self.n_qubits

        # Generate a fixed permutation of the input features using a fixed seed for reproducibility.
        # This permutation P is applied uniformly across all layers.
        rng = np.random.default_rng(seed=42)
        self.fixed_permutation = rng.permutation(self.input_dim)

    def _apply_global_entanglement(self) -> None:
        """Apply a fully-connected global entanglement layer using CZ gates between every pair of qubits."""
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Fixed Permutation Consistent Dual-Axis Global Entanglement Map.
        
        The 80-dimensional input x is first reordered using a fixed permutation P. The permuted features are then
        partitioned among the qubits (8 features per qubit). For each qubit, a dual-axis rotation sequence is applied:
        an R_y rotation followed immediately by an R_z rotation, with rotation angles computed as 2π times the corresponding
        feature value. After the local rotations, a fully-connected entanglement layer is applied using CZ gates between every
        pair of qubits. This entire operation is repeated for the specified number of layers (reps).
        
        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,). Values must be normalized to [0, 1].
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")

        for layer in range(self.reps):
            # For each qubit, apply the dual-axis rotations with the fixed permutation
            for qubit in range(self.n_qubits):
                for r in range(self.group_size):
                    # Determine the permuted feature index
                    idx = self.fixed_permutation[qubit * self.group_size + r]
                    angle: float = 2 * np.pi * x[idx]
                    # Apply R_y followed by R_z rotations
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
            
            # Apply the fully-connected global entanglement layer
            self._apply_global_entanglement()
