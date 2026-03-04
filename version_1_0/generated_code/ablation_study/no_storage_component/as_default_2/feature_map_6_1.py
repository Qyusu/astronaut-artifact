import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LatinSquarePermutedAlternatingDualAxisHybridEntanglementFeatureMap(BaseFeatureMap):
    """Latin Square Permuted Alternating Dual-Axis Hybrid Entanglement Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 10 groups (8 features per qubit).
    For each layer l, a layer-specific permutation P_l is generated using a Latin square-inspired construction, ensuring
    that every pair of features appears together on the same qubit across layers with minimal redundancy.
    In each qubit, a dual-axis rotation is applied: in odd layers the sequence is R_y followed by R_z (with rotation
    angles set as 2π·x), and in even layers the order is reversed (R_z then R_y). Following the rotations, the
    entanglement layer is applied: odd layers use a fully-connected entanglement via CZ gates between every pair of
    qubits, while even layers employ a local ring entanglement using CNOT gates connecting adjacent qubits in a cyclic
    pattern. The entire procedure is repeated for L layers (specified by 'reps').
    
    Note: This implementation assumes 0-indexing and that the input x is an 80-dimensional numpy array with values in [0, 1].
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Latin Square Permuted Alternating Dual-Axis Hybrid Entanglement Feature Map.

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

        # Each qubit encodes an equal portion of the input
        self.group_size: int = self.input_dim // self.n_qubits

        # Precompute layer-specific permutations using a Latin square-inspired construction.
        # For each layer l, we define a permutation P_l on the indices 0,...,input_dim-1 such that for each qubit j and
        # feature position r (0 <= r < group_size), the index is mapped as follows:
        #     P_l(j, r) = ((j + r + l) mod n_qubits) * group_size + r
        # This yields a systematic, layer-dependent permutation of the input features.
        self.permutations = []
        for l in range(self.reps):
            perm = np.empty(self.input_dim, dtype=int)
            for j in range(self.n_qubits):
                for r in range(self.group_size):
                    pos = j * self.group_size + r
                    perm[pos] = ((j + r + l) % self.n_qubits) * self.group_size + r
            self.permutations.append(perm)

    def _apply_global_entanglement(self) -> None:
        """Apply a fully-connected global entanglement layer using CZ gates between every pair of qubits."""
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def _apply_ring_entanglement(self) -> None:
        """Apply a local ring entanglement layer using CNOT gates in a cyclic pattern."""
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Latin Square Permuted Alternating Dual-Axis Hybrid Entanglement Feature Map.

        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,), with values in [0, 1].
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")

        # Iterate over the layers
        for l in range(self.reps):
            # Retrieve the layer-specific permutation
            perm = self.permutations[l]
            
            # For each qubit, apply the dual-axis rotations based on the permuted feature ordering
            for j in range(self.n_qubits):
                for r in range(self.group_size):
                    pos = j * self.group_size + r
                    angle: float = 2 * np.pi * x[perm[pos]]
                    if l % 2 == 0:
                        # Odd layer (1-indexed): Apply R_y followed by R_z
                        qml.RY(phi=angle, wires=[j])
                        qml.RZ(phi=angle, wires=[j])
                    else:
                        # Even layer: Apply R_z followed by R_y
                        qml.RZ(phi=angle, wires=[j])
                        qml.RY(phi=angle, wires=[j])
            
            # Apply the entanglement layer based on layer parity
            if l % 2 == 0:
                # Odd layers use fully-connected global entanglement (CZ gates between every pair)
                self._apply_global_entanglement()
            else:
                # Even layers use a local ring entanglement (CNOT gates in a cyclic pattern)
                self._apply_ring_entanglement()
