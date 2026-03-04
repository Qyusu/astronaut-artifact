import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedRoundRobinPermutedAlternatingDualAxisWithStagedHybridEntanglementFeatureMap(BaseFeatureMap):
    """Optimized Round-Robin Permuted Alternating Dual-Axis with Staged Hybrid Entanglement Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input evenly among 10 qubits (8 features per qubit).
    For each layer l, an optimized round-robin permutation P_l is applied to systematically shuffle the feature assignments,
    ensuring that every pair of features co-occurs on the same qubit in at least one layer. 
    
    After permuting the input features, each qubit undergoes dual-axis rotations with angles defined as 2π·x:
      - In odd layers (i.e. when (l+1) is odd), the rotation sequence is R_y followed by R_z.
      - In even layers, the order is reversed: R_z followed by R_y.
    It is assumed that the input data is normalized to the [0, 1] interval so that 2π·x maps features to the [0, 2π) range.
    
    The entanglement operations differ by layer parity:
      - Odd layers implement full global entanglement using CZ gates between every pair of qubits.
      - Even layers use a staged hybrid entanglement scheme: first, a local ring of CNOT gates (linking adjacent qubits cyclically),
        and then long-range connectivity by linking a designated hub qubit (interpreted in 0-indexing as qubit 0, corresponding to
        qubit 1 in 1-indexed notation) to all other qubits.
    
    Overall, the circuit is given by:
      Φ(x) = ∏ₗ₌₁ᴸ [ (⊗₍ⱼ₌₁₎¹⁰ ∏₍ᵣ₌₁₎⁸ χₗ(2π·x_{Pₗ(8(j-1)+r)}) ) · U_ent^(l) ] |0⟩,
    where
      χₗ(x) = { R_y(x)R_z(x)  if l is odd,
                  R_z(x)R_y(x)  if l is even },
      U_ent^(l) = { ∏₁≤i<j≤10 CZ(i,j)  if l is odd,
                     [∏₍ⱼ₌₁₎¹⁰ CNOT(j, (j+1) mod 10)] · [∏₍ⱼ₌₂₎¹⁰ CNOT(1,j)]  if l is even }.

    Note: This implementation uses 0-indexing. For even layers, the hub qubit (originally qubit 1 in 1-indexed notation) is taken as qubit 0.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Optimized Round-Robin Permuted Alternating Dual-Axis with Staged Hybrid Entanglement Feature Map.
        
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

        # Each qubit gets an equal number of features.
        self.group_size: int = self.input_dim // self.n_qubits

        # Precompute optimized round-robin permutations for each layer.
        # We first reshape the indices into a (n_qubits x group_size) matrix and then perform a cyclic row shift
        # for each layer. For layer l, the permutation P_l is defined by:
        #     P_l(j, r) = ((j + l) mod n_qubits) * group_size + r,
        # which is then flattened row-wise.
        assignment = np.reshape(np.arange(self.input_dim), (self.n_qubits, self.group_size))
        self.permutations = []
        for l in range(self.reps):
            perm_matrix = np.roll(assignment, shift=-l, axis=0)
            self.permutations.append(perm_matrix.flatten())

    def _apply_global_entanglement(self) -> None:
        """Apply a fully-connected global entanglement layer using CZ gates between every pair of qubits (odd layers)."""
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def _apply_local_ring_entanglement(self) -> None:
        """Apply a local ring entanglement layer using CNOT gates in a cyclic pattern (first stage of even layers)."""
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

    def _apply_hub_entanglement(self) -> None:
        """Apply hub entanglement by connecting the designated hub qubit to all other qubits (second stage of even layers).
        In this 0-indexed implementation, the hub qubit (originally qubit 1 in 1-indexing) is taken as qubit 0.
        """
        hub = 0
        for j in range(1, self.n_qubits):
            qml.CNOT(wires=[hub, j])

    def _apply_staged_hybrid_entanglement(self) -> None:
        """Apply the complete staged hybrid entanglement for even layers: first a local ring, then hub connections."""
        self._apply_local_ring_entanglement()
        self._apply_hub_entanglement()

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Round-Robin Permuted Alternating Dual-Axis with Staged Hybrid Entanglement Feature Map.
        
        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,). Values must be normalized to [0, 1].
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")
        
        # Loop over each layer
        for l in range(self.reps):
            # Retrieve the layer-specific permutation
            perm = self.permutations[l]
            
            # Apply dual-axis rotations for each qubit based on the permuted feature indices
            for j in range(self.n_qubits):
                for r in range(self.group_size):
                    pos = j * self.group_size + r
                    feature_idx = perm[pos]
                    angle: float = 2 * np.pi * x[feature_idx]
                    
                    # For odd layers (1-indexed), apply R_y then R_z; for even layers, apply R_z then R_y
                    if (l + 1) % 2 == 1:
                        qml.RY(phi=angle, wires=[j])
                        qml.RZ(phi=angle, wires=[j])
                    else:
                        qml.RZ(phi=angle, wires=[j])
                        qml.RY(phi=angle, wires=[j])
            
            # Apply the entanglement layer based on layer parity
            if (l + 1) % 2 == 1:
                # Odd layers: full global entanglement via CZ gates
                self._apply_global_entanglement()
            else:
                # Even layers: staged hybrid entanglement (local ring then hub connections)
                self._apply_staged_hybrid_entanglement()
