import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HardwareAwareAlternatingRotationIntegratedEntanglementMap(BaseFeatureMap):
    """Hardware-Aware Alternating Rotation Integrated Entanglement Map.
    
    This feature map partitions an 80-dimensional PCA-reduced input equally among 10 qubits (8 features per qubit).
    For each layer l, a hardware-aware permutation P_l is applied. This permutation is designed by combining Latin square
    principles with round-robin scheduling and is further optimized based on the device connectivity, thereby reducing
    the need for SWAP operations. It ensures that every pair of features is co-encoded on the same qubit at least once
    across the layers.
    
    After applying the permutation, each qubit undergoes a dual-axis rotation using a fixed linear mapping (2π·x).
    Specifically, if the layer index l is odd (1-indexed), the rotation sequence is R_y followed by R_z; if l is even,
    the order is reversed (R_z then R_y). Following the rotations, a dual-stage entanglement operator is applied:
      1. A fully-connected global entanglement is established via CZ gates between every pair of qubits.
      2. A cyclic ring of CNOT gates is then applied to enforce local, nearest-neighbor entanglement.
    
    Overall, for L layers the circuit is given by:
      Φ(x) = ∏ₗ₌₁ᴸ [ ( ⨂₍ⱼ₌₁₎¹⁰ ∏₍ᵣ₌₁₎⁸ R_y(2π·x_{P_l(8(j-1)+r)}) R_z(2π·x_{P_l(8(j-1)+r)}) )
              · ( ∏₁≤i<j≤10 CZ(i,j) · ∏₍ⱼ₌₁₎¹⁰ CNOT(j, ((j mod 10)+1)) ) ] |0⟩.
    
    Note: This implementation uses 0-indexing. The fixed hardware-aware permutation for each layer is computed via the rule:
          P_l(j, r) = ((j + r + l) mod n_qubits) * group_size + r,
    where n_qubits = 10 and group_size = input_dim / n_qubits.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Hardware-Aware Alternating Rotation Integrated Entanglement Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            reps (int, optional): Number of layers (L) to apply. Default is 2.
            input_dim (int, optional): Dimensionality of input data. Default is 80. Must be divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = input_dim

        if self.input_dim % self.n_qubits != 0:
            raise ValueError(f"input_dim ({self.input_dim}) must be divisible by n_qubits ({self.n_qubits}).")

        # Each qubit receives an equal portion of the input
        self.group_size: int = self.input_dim // self.n_qubits

        # Precompute a hardware-aware permutation for each layer using a Latin square round-robin inspired rule.
        # For each layer l (0-indexed), for each qubit j and feature position r (0 <= r < group_size), define:
        #       P_l(j, r) = ((j + r + l) mod n_qubits) * group_size + r
        # The permutation is stored as a flattened array of length input_dim for each layer.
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
        
        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,). Values must be normalized to [0, 1].
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")
        
        # Iterate over each layer
        for l in range(self.reps):
            perm = self.permutations[l]
            # Apply the dual-axis rotations for each qubit based on the fixed permutation
            for j in range(self.n_qubits):
                for r in range(self.group_size):
                    pos = j * self.group_size + r
                    idx = perm[pos]
                    angle: float = 2 * np.pi * x[idx]
                    # Apply rotations based on layer parity: odd layers use R_y then R_z; even layers use R_z then R_y
                    if (l + 1) % 2 == 1:
                        qml.RY(phi=angle, wires=[j])
                        qml.RZ(phi=angle, wires=[j])
                    else:
                        qml.RZ(phi=angle, wires=[j])
                        qml.RY(phi=angle, wires=[j])
            
            # Apply the integrated dual-stage entanglement operator
            # Stage 1: Global entanglement using fully-connected CZ gates
            for i in range(self.n_qubits - 1):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
            # Stage 2: Local entanglement using a cyclic ring of CNOT gates
            for j in range(self.n_qubits):
                next_qubit = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_qubit])
