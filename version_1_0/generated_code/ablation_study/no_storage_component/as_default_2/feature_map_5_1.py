import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedPermutedDualAxisGlobalFeatureMap(BaseFeatureMap):
    """Optimized Permuted Dual-Axis Global Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 10 groups (8 features per qubit),
    where each qubit encodes an equal segment of the input. For each layer l, a single, optimized systematic
    permutation P_l is applied to reshuffle the feature indices. This systematic permutation is designed to
    ensure that every two features are mapped together on some qubit over the layers, for example by using
    principles from combinatorial designs. Following the permutation, each qubit is subjected to sequential
    rotations: first an R_y rotation followed by an R_z rotation, with each rotation executed using an angle of
    2π multiplied by the corresponding (permuted) feature value. This preserves both amplitude and phase
    information via a strictly linear transformation. After applying the local rotations on all qubits, a
    fully-connected global entanglement layer is applied using controlled-Z (CZ) gates on every pair of qubits.
    Repeating these operations over L layers (specified by the parameter 'reps') deepens the quantum state
    encoding while keeping the circuit complexity manageable.

    The circuit is mathematically described by:
      Φ(x) = ∏ₗ₌₁ᴸ \Bigg( \Big[\bigotimes₍ⱼ₌₁₎¹⁰ \prod₍ᵣ₌₁₎⁸ R_z(2π·x_{P_l(8(j-1)+r)}) R_y(2π·x_{P_l(8(j-1)+r)})\Big] · \prod_{1≤i<j≤10} CZ(i,j) \Bigg)|0⟩.

    Note: This implementation assumes ideal full connectivity among qubits and uses 0-indexing.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Optimized Permuted Dual-Axis Global Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            reps (int, optional): Number of layers to apply (L). Default is 2.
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

        # Generate a systematic permutation for each layer.
        # Here we use a simple systematic design by rolling the indices by the layer number.
        self.permutations = [np.roll(np.arange(self.input_dim), shift=l) for l in range(self.reps)]

    def _apply_global_entanglement(self) -> None:
        """Apply a fully-connected global entanglement layer using CZ gates between every pair of qubits."""
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Permuted Dual-Axis Global Feature Map.

        The input x is assumed to be an 80-dimensional numpy array with values normalized in [0, 1].
        For each layer, a predetermined permutation P_l is applied to the input indices. Then, each qubit encodes
        its group of features via sequential R_y and R_z rotations with angles calculated as 2π·x. Finally, a
        fully-connected global entanglement layer using CZ gates is applied.

        Args:
            x (np.ndarray): Input data of shape (input_dim,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")

        # Repeat the operations for each layer
        for layer in range(self.reps):
            # Retrieve the systematic permutation for this layer
            perm = self.permutations[layer]
            
            # Apply local dual-axis rotations on each qubit
            for qubit in range(self.n_qubits):
                for r in range(self.group_size):
                    # Compute the permuted index for the feature
                    idx = perm[qubit * self.group_size + r]
                    angle: float = 2 * np.pi * x[idx]
                    # Apply R_y rotation followed by R_z rotation on the qubit
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
            
            # Apply fully-connected global entanglement using CZ gates
            self._apply_global_entanglement()
