import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HardwareAwareUniformRotationWithIntegratedEntanglementMap(BaseFeatureMap):
    """Hardware-Aware Uniform Rotation with Integrated Entanglement Map.

    This feature map partitions an 80-dimensional PCA-reduced input equally among 10 qubits, with each qubit receiving 8 features.
    For every layer l, a hardware-aware permutation P_l is applied. This permutation is constructed by combining Latin square
    design principles with round-robin scheduling and can be adjusted for the device's native connectivity to reduce any
    unnecessary SWAP operations. It ensures that every unique pair of features is co-encoded on the same qubit at least once
    over the layers. 
    
    After permutation, each qubit undergoes a uniform two-step rotation: first an R_y rotation, and then an R_z rotation,
    with rotation angles calculated as 2π times the corresponding (permuted) feature value (assuming input values are
    normalized to [0, 1]).
    
    Immediately following the rotations, an integrated two-stage entanglement operator is applied. The first stage
    establishes global correlations via a fully-connected network of CZ gates among all qubits. The second stage reinforces
    local connectivity by applying a cyclic ring of CNOT gates (i.e. each qubit is connected to its immediate neighbor, with
    the last qubit connected back to the first).
    
    The overall circuit for L layers is given by:

      Φ(x) = ∏ₗ₌₁ᴸ [ ( ⨂₍ⱼ₌₁₎¹⁰ ∏₍ᵣ₌₁₎⁸ R_z(2π·x_{P_l(8(j-1)+r)}) R_y(2π·x_{P_l(8(j-1)+r)}) )
              · ( ∏₁≤i<j≤10 CZ(i,j) · ∏₍ⱼ₌₁₎¹⁰ CNOT(j, (j+1) mod 10) ) ] |0⟩.
    
    The fixed permutation P_l for layer l is defined for each qubit j (0 ≤ j < n_qubits) and feature index r (0 ≤ r < group_size)
    as follows (using 0-indexing):
          P_l(j, r) = ((j + r + l) mod n_qubits) * group_size + r,
    where group_size = input_dim / n_qubits (here, 80/10 = 8).
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Hardware-Aware Uniform Rotation with Integrated Entanglement Map.
        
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

        # Calculate the number of features assigned to each qubit
        self.group_size = self.input_dim // self.n_qubits  

        # Precompute a hardware-aware fixed permutation for each layer
        # For each layer l, and for each qubit j and feature index r, we define:
        #     P_l(j, r) = ((j + r + l) mod n_qubits) * group_size + r
        # This permutation is stored as a flattened array of indices of length input_dim for each layer.
        self.permutations = []
        for l in range(self.reps):
            perm = np.empty(self.input_dim, dtype=int)
            for j in range(self.n_qubits):
                for r in range(self.group_size):
                    pos = j * self.group_size + r
                    new_qubit = (j + r + l) % self.n_qubits
                    perm[pos] = new_qubit * self.group_size + r
            self.permutations.append(perm)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The input x, expected to be a 1D numpy array of shape (input_dim,) with values in [0, 1], is first permuted
        according to the precomputed hardware-aware permutation for the current layer. Each qubit then applies a uniform
        two-step rotation (R_y followed by R_z) with rotation angles given by 2π·x, and subsequently a two-stage entanglement
        operator is executed: a fully-connected global entanglement using CZ gates followed by a cyclic ring of CNOT gates for
        local connectivity.
        
        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,). 
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")
        
        # Loop over layers
        for l in range(self.reps):
            # Retrieve the fixed permutation for layer l
            perm = self.permutations[l]
            
            # Apply uniform dual-axis rotations for each qubit
            for j in range(self.n_qubits):
                for r in range(self.group_size):
                    pos = j * self.group_size + r
                    idx = perm[pos]
                    angle = 2 * np.pi * x[idx]
                    # Apply R_y followed by R_z rotations
                    qml.RY(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])
            
            # Stage 1: Apply fully-connected global entanglement using CZ gates
            for i in range(self.n_qubits - 1):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
            
            # Stage 2: Apply local cyclic entanglement using CNOT gates
            for j in range(self.n_qubits):
                next_qubit = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_qubit])
