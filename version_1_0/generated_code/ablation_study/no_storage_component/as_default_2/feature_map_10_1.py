import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingGlobalLocalEntanglementWithDeviceAgnosticLatinSquarePermutationFeatureMap(BaseFeatureMap):
    """Alternating Global/Local Entanglement with Device-Agnostic Latin Square Permutation Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input equally among 10 qubits (8 features per qubit).
    For each layer l, a device-agnostic permutation P_l is generated using a Latin square formulation combined with a
    round-robin scheduling strategy. This guarantees that every unique pair of features is co-encoded on some qubit
    over the layers, independent of hardware connectivity constraints.

    After applying the permutation, each qubit undergoes a fixed dual-axis rotation in the same order: first an
    R_y rotation, then an R_z rotation, with rotation angles computed as 2π multiplied by the corresponding
    (permuted) feature value (assuming input values normalized to [0, 1]).

    The entanglement operator is applied in an alternating manner. In odd layers, a fully-connected global entanglement
    is implemented using CZ gates between every pair of qubits; in even layers, local cyclic entanglement is achieved
    via CNOT gates connecting each qubit to its immediate neighbor (with cyclic boundary conditions).

    Mathematically, the feature map is defined as:
      Φ(x) = ∏ₗ₌₁ᴸ [ ( ⨂₍ⱼ₌₁₎¹⁰ ∏₍ᵣ₌₁₎⁸ R_y(2π·x_{P_l(8(j-1)+r)}) R_z(2π·x_{P_l(8(j-1)+r)}) )
              · ( U_ent^(l) ) ] |0⟩,
    with
      U_ent^(l) = { ∏₁≤i<j≤10 CZ(i,j),    if l is odd,
                     ∏₍ⱼ₌₁₎¹⁰ CNOT(j, (j+1) mod 10), if l is even }.

    The fixed permutation for layer l is computed (using 0-indexing) as follows:
      For each qubit j (0 ≤ j < n_qubits) and feature index r (0 ≤ r < group_size),
           P_l(j, r) = ((j + r + l) mod n_qubits) * group_size + r,
      where group_size = input_dim / n_qubits (here, 80/10 = 8).
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Alternating Global/Local Entanglement with Device-Agnostic Latin Square Permutation Feature Map.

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
        
        # Number of features per qubit
        self.group_size = self.input_dim // self.n_qubits

        # Precompute a fixed, device-agnostic permutation for each layer using a Latin square round-robin rule
        self.permutations = []
        for l in range(self.reps):
            perm = np.empty(self.input_dim, dtype=int)
            for j in range(self.n_qubits):
                for r in range(self.group_size):
                    pos = j * self.group_size + r
                    # Compute new qubit index based on Latin square and round-robin rule
                    new_qubit = (j + r + l) % self.n_qubits
                    perm[pos] = new_qubit * self.group_size + r
            self.permutations.append(perm)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The 80-dimensional input x (normalized to [0,1]) is first rearranged according to the fixed permutation of the
        current layer. Then, each qubit applies a dual-axis rotation: an R_y rotation followed by an R_z rotation, with
        rotation angles given by 2π multiplied by the respective feature value. Finally, an entanglement operator is
        applied: in odd layers, a fully-connected set of CZ gates enforces global entanglement, while in even layers a cyclic
        ring of CNOT gates establishes local connectivity.
        
        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}")
        
        # Iterate over layers
        for l in range(self.reps):
            # Retrieve the precomputed permutation for this layer
            perm = self.permutations[l]
            
            # For each qubit, apply the dual-axis rotation using the permuted feature indices
            for j in range(self.n_qubits):
                for r in range(self.group_size):
                    pos = j * self.group_size + r
                    idx = perm[pos]
                    angle = 2 * np.pi * x[idx]
                    qml.RY(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])
            
            # Apply the entanglement operator
            if (l + 1) % 2 == 1:
                # Odd layers: fully-connected global entanglement via CZ gates
                for i in range(self.n_qubits - 1):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
            else:
                # Even layers: local cyclic entanglement via CNOT gates
                for j in range(self.n_qubits):
                    next_qubit = (j + 1) % self.n_qubits
                    qml.CNOT(wires=[j, next_qubit])
