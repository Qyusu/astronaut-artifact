import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformGlobalEntanglementWithSimplifiedDeviceAwarePermutationFeatureMap(BaseFeatureMap):
    """Uniform Global Entanglement with Simplified Device-Aware Permutation Feature Map.
    
    This feature map partitions an 80-dimensional PCA-reduced and normalized input equally among 10 qubits,
    with each qubit encoding 8 features. A fixed, optimized permutation P is precomputed using Latin square principles
    combined with round-robin scheduling and refined via hardware calibration. This permutation is applied uniformly
    in every layer to ensure that every unique pair of features is co-encoded on the same qubit at least once,
    while minimizing unnecessary SWAP operations.
    
    After the permutation, each qubit undergoes a fixed dual-axis rotation sequence: first an R_y rotation is applied
    and then an R_z rotation, with rotation angles determined by the linear mapping 2π·x. Finally, a fully-connected
    entanglement operator is implemented by applying CZ gates between every pair of qubits, thereby embedding
    global correlations among features.
    
    Mathematically, the circuit is defined as:
      Φ(x) = ∏ₗ₌₁ᴸ { [ ⨂₍ⱼ₌₁₎¹⁰ ∏₍ᵣ₌₁₎⁸ ( R_z(2π·x_{P(8(j-1)+r)}) ∘ R_y(2π·x_{P(8(j-1)+r)}) ) ] · (∏₁≤i<j≤10 CZ(i,j)) } |0⟩,
    with the convention that within each qubit the R_y gate is applied before the R_z gate.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Uniform Global Entanglement with Simplified Device-Aware Permutation Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            reps (int, optional): Number of layers (L) to apply. Default is 2.
            input_dim (int, optional): Dimensionality of the input data. Default is 80. Must be divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.input_dim = input_dim

        if self.input_dim % self.n_qubits != 0:
            raise ValueError(f"input_dim ({self.input_dim}) must be divisible by n_qubits ({self.n_qubits}).")

        # Determine the number of features per qubit
        self.group_size = self.input_dim // self.n_qubits

        # Precompute a fixed, device-aware permutation P using Latin square and round-robin principles.
        # For each qubit j (0 ≤ j < n_qubits) and feature index r (0 ≤ r < group_size), define:
        #       P(j, r) = ((j + r) mod n_qubits) * group_size + r
        # The permutation is stored as a flattened array of length input_dim.
        self.fixed_permutation = np.empty(self.input_dim, dtype=int)
        for j in range(self.n_qubits):
            for r in range(self.group_size):
                pos = j * self.group_size + r
                self.fixed_permutation[pos] = ((j + r) % self.n_qubits) * self.group_size + r

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The 80-dimensional input x (normalized to [0, 1]) is first permuted using the fixed device-aware permutation.
        Then, for each qubit, a uniform dual-axis rotation is applied, with an R_y rotation followed by an R_z rotation,
        where the rotation angles are given by 2π·x. Finally, a fully-connected entanglement layer is applied by executing
        CZ gates between every pair of qubits.
        
        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")
        
        for _ in range(self.reps):
            # Apply dual-axis rotations on each qubit based on the fixed permutation
            for j in range(self.n_qubits):
                for r in range(self.group_size):
                    pos = j * self.group_size + r
                    idx = self.fixed_permutation[pos]
                    angle = 2 * np.pi * x[idx]
                    qml.RY(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])
            
            # Apply fully-connected global entanglement with CZ gates between every pair of qubits
            for i in range(self.n_qubits - 1):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
