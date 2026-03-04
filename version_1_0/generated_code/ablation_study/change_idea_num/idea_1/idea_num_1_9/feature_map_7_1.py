import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class HybridOrderingTunableScalingFeatureMap(BaseFeatureMap):
    """Hybrid Ordering with Tunable Scaling Feature Map.

    This feature map takes an 80-dimensional PCA-sorted input, applies a hybrid ordering strategy that
    integrates both sequential and round-robin orderings, and then partitions the reordered vector
    into eight disjoint blocks (layers) of 10 features each. A fixed scaling factor 's' (default 0.65) is
    used to compute rotation angles as s * 2π * x. In the quantum circuit, each block is encoded on a 10-qubit
    layer. For odd-numbered layers, each qubit is rotated by Rx followed by Rz and entangled in a ring
    pattern (CZ gates linking adjacent qubits). For even-numbered layers, the rotation order is reversed (Rz
    then Rx) and a star entanglement pattern is applied (entangling the central qubit with all others).
    A stitching operator (a CZ gate connecting the last qubit of one layer to the first qubit of the next)
    is applied between consecutive layers to fuse block representations.

    Overall circuit:
      |Φ(x)⟩ = U₈ S₇ U₇ ... S₁ U₁ |0⟩^(⊗10),
    where Uₗ encodes the lᵗʰ block of features as described above and Sₗ = CZ between qubit 9 and qubit 0.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, s: float = 0.65) -> None:
        """Initialize the Hybrid Ordering with Tunable Scaling Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            s (float): Fixed scaling factor for rotations. Rotation angles are computed as s * 2π * x.
                         Default is 0.65.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.s: float = s
        
        # For disjoint blocks, the expected input dimension is n_layers * n_qubits (80 for default parameters)
        self.expected_dim: int = self.n_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Ordering with Tunable Scaling Feature Map.

        The input vector x (of shape (80,)) is assumed to be PCA-sorted and normalized. It is first re-ordered
        using a hybrid strategy that combines sequential ordering and round-robin ordering. The hybrid
        ordering is obtained by computing the average rank of each feature according to its position in the
        sequential order and in the round-robin order. The resulting permutation is then used to reorder x
        into x'.

        The reordered vector x' is partitioned into eight disjoint blocks of 10 features each. For each layer l = 1,...,8:
          - If l is odd (1-indexed):
              * Each qubit undergoes Rx(s·2πx) followed by Rz(s·2πx) rotations.
              * A ring entanglement pattern is applied by executing CZ gates between adjacent qubits (cyclically).
          - If l is even:
              * The rotation order is reversed (Rz then Rx).
              * A star entanglement pattern is applied by entangling the central qubit (wire 0) with all others.

        After each layer except the final one, a stitching operator is applied via a CZ gate connecting the
        last qubit (wire n_qubits-1) of the current layer to the first qubit (wire 0) of the next layer.

        Args:
            x (np.ndarray): Input data array of shape (expected_dim,). For default parameters, x should have 80 entries.

        Raises:
            ValueError: If the input dimension does not match the expected dimension.
        """
        if x.shape[0] != self.expected_dim:
            raise ValueError(f"Input dimension mismatch: expected {self.expected_dim} features, but got {x.shape[0]}.")
        
        # Create sequential ordering (0, 1, 2, ..., 79)
        seq_order = np.arange(self.expected_dim)
        
        # Create round-robin ordering: concatenate blocks taken with stride equal to n_layers
        rr_order = np.concatenate([np.arange(i, self.expected_dim, self.n_layers) for i in range(self.n_layers)])
        
        # Compute ranks for round-robin ordering
        rr_rank = np.empty(self.expected_dim, dtype=int)
        for pos, idx in enumerate(rr_order):
            rr_rank[idx] = pos
        
        # Hybrid rank: average of sequential rank and round-robin rank
        hybrid_rank = (seq_order + rr_rank) / 2.0
        
        # Determine hybrid permutation: sort indices by hybrid rank
        hybrid_perm = np.argsort(hybrid_rank)
        
        # Reorder input vector using the hybrid permutation
        x_hybrid = x[hybrid_perm]
        
        # Partition the hybrid-ordered vector into n_layers blocks of n_qubits features each
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            # Process block of features corresponding to the current layer
            for qubit in range(self.n_qubits):
                feature_value = x_hybrid[start_idx + qubit]
                angle = self.s * 2 * np.pi * feature_value
                # For odd-numbered layers (1-indexed), apply Rx then Rz
                if (layer + 1) % 2 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    # For even-numbered layers, apply Rz then Rx
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])
            
            # Apply entanglement pattern based on layer parity
            if (layer + 1) % 2 == 1:
                # Odd layer: ring entanglement (cyclic CZ between adjacent qubits)
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
            else:
                # Even layer: star entanglement (entangle central qubit with all others)
                for qubit in range(1, self.n_qubits):
                    qml.CZ(wires=[0, qubit])
            
            # Apply stitching operator between layers (except after the final layer)
            if layer < self.n_layers - 1:
                # Stitching: CZ gate connecting the last qubit of the current layer with the first qubit of the next layer
                qml.CZ(wires=[self.n_qubits - 1, 0])
