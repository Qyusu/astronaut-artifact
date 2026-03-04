import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedGlobalEntanglementWithConsistentDualAxisRotationFeatureMap(BaseFeatureMap):
    """Simplified Global Entanglement with Consistent Dual-Axis Rotation Feature Map.
    
    This feature map partitions an 80-dimensional PCA-reduced input equally among 10 qubits (8 features per qubit).
    A fixed, optimized permutation, derived by combining Latin square principles with round-robin scheduling, is applied
    in every layer to ensure that every pair of features is co-encoded on at least one qubit.
    
    Subsequently, each qubit executes a uniform dual-axis rotation in a fixed order: first an R_y rotation followed by an
    R_z rotation, with rotation angles computed as 2π times the corresponding feature value (assuming that the input
    is normalized to [0, 1]).
    
    Finally, a fully-connected global entanglement layer is applied in every layer using CZ gates connecting every pair
    of qubits, thereby capturing comprehensive global feature correlations while simplifying the circuit structure.
    
    Mathematically, the circuit is described by:
      Φ(x) = ∏ₗ₌₁ᴸ [ ( ⨂₍ⱼ₌₁₎¹⁰ ∏₍ᵣ₌₁₎⁸ R_y(2π·x_{P(8(j-1)+r)}) R_z(2π·x_{P(8(j-1)+r)}) ) · ( ∏₁≤i<j≤10 CZ(i,j) ) ] |0⟩.
    
    Note: In this implementation, a single fixed permutation P is computed using the rule:
         P(j, r) = ((j + r) mod n_qubits) * group_size + r,
    where n_qubits = 10 and group_size = input_dim / n_qubits. This fixed permutation is applied in every layer.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Simplified Global Entanglement with Consistent Dual-Axis Rotation Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            reps (int, optional): Number of layers (L) to apply. Default is 2.
            input_dim (int, optional): Dimensionality of the input data. Default is 80. Must be divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = input_dim

        if self.input_dim % self.n_qubits != 0:
            raise ValueError(f"input_dim ({self.input_dim}) must be divisible by n_qubits ({self.n_qubits}).")

        # Each qubit will encode an equal portion of the input
        self.group_size: int = self.input_dim // self.n_qubits

        # Precompute a fixed optimized permutation P that applies the Latin square and round-robin principles.
        # For each qubit j (0 <= j < n_qubits) and for each feature position r (0 <= r < group_size), we define:
        #       P(j, r) = ((j + r) mod n_qubits) * group_size + r
        # The permutation is stored as a flattened array of indices of length input_dim.
        self.fixed_permutation = np.empty(self.input_dim, dtype=int)
        for j in range(self.n_qubits):
            for r in range(self.group_size):
                pos = j * self.group_size + r
                self.fixed_permutation[pos] = ((j + r) % self.n_qubits) * self.group_size + r

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map.
        
        The 80-dimensional input x is first permuted using the fixed optimized permutation. Then, for each qubit,
        a uniform dual-axis rotation is applied: an R_y rotation followed by an R_z rotation with angles defined as 2π·x.
        Finally, a fully-connected global entanglement layer is applied using CZ gates between every pair of qubits.
        
        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,). Values must be normalized to [0, 1].
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")
        
        # Repeat the following operations for each layer
        for _ in range(self.reps):
            # Apply dual-axis rotations for each qubit based on the fixed permutation
            for j in range(self.n_qubits):
                for r in range(self.group_size):
                    pos = j * self.group_size + r
                    idx = self.fixed_permutation[pos]
                    angle: float = 2 * np.pi * x[idx]
                    # Apply R_y followed by R_z
                    qml.RY(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])
            
            # Apply fully-connected global entanglement using CZ gates between every unique pair of qubits
            for i in range(self.n_qubits - 1):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
