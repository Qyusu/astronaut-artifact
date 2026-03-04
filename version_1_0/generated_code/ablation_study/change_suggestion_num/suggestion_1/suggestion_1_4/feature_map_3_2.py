import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map implementing the Uniform Reuploading Chain Feature Map with Cyclic Shift.

    This feature map divides an 80-dimensional input vector into 8 blocks of 10 features each.
    In the first layer, each qubit i (for i=0,...,9 corresponding to qubits 1,...,10) is rotated by an R_y gate
    with rotation angle π * x, where x is the corresponding feature from the first block:
        qubit 0 gets block[0], qubit 1 gets block[1], ..., qubit 9 gets block[9].
    For every subsequent layer, the assignment is cyclically shifted to the right by the layer index.
    For example, in the second layer (layer index 1), the feature block (features 11–20) is assigned such that:
        qubit 0 receives the last feature in the block (block[9]),
        qubit 1 receives the first feature (block[0]),
        qubit 2 receives the second feature (block[1]), and so on.
    After the R_y rotations in each layer, a fixed chain of CNOT gates is applied connecting qubits
    0 → 1, 1 → 2, …, 8 → 9 to generate entanglement. This layered structure is applied sequentially,
    resulting in the overall circuit

        |Φ(x)⟩ = (∏[l=0 to 7] { ∏[i=0 to 9] R_y(π · x[l*10 + ((i - l) mod 10)]) · ∏[i=0 to 8] CNOT(i, i+1) }) |0⟩^(⊗10).
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, rotation_scale: float = np.pi) -> None:
        """Initialize the Uniform Reuploading Chain Feature Map with Cyclic Shift.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            num_layers (int, optional): Number of sequential layers. Default is 8.
            rotation_scale (float, optional): Scaling factor for the R_y rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.rotation_scale: float = rotation_scale
        # Total expected features = num_layers * n_qubits (80 for 10 qubits and 8 layers)
        self.total_features: int = self.n_qubits * self.num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform Reuploading Chain Feature Map with Cyclic Shift.

        The circuit is built as follows:
          1. The 80-dimensional input vector x is divided into num_layers sequential blocks,
             each containing n_qubits features.
          2. For each layer l (0-indexed), the features in the corresponding block are cyclically shifted to the
             right by l positions. In other words, for qubit i (0-indexed), the assigned feature is:
                    feature = x[l*n_qubits + ((i - l) mod n_qubits)]
             and the rotation angle is set to rotation_scale * feature.
          3. After the local R_y rotations, a chain of CNOT gates is applied connecting
             qubit 0 → 1, 1 → 2, ..., n_qubits-2 → n_qubits-1.

        Args:
            x (np.ndarray): Input feature vector of shape (total_features,), where total_features = num_layers * n_qubits.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data length must be {self.total_features}, but got {len(x)}.")

        # Iterate over each layer
        for layer in range(self.num_layers):
            # Extract the block corresponding to the current layer
            block = x[layer * self.n_qubits : (layer + 1) * self.n_qubits]
            
            # Apply R_y rotations with cyclically shifted feature assignments
            for qubit in range(self.n_qubits):
                # Compute the effective index after cyclic shift: shift right by 'layer' positions
                effective_index = (qubit - layer) % self.n_qubits
                feature_value = block[effective_index]
                angle = self.rotation_scale * feature_value
                qml.RY(phi=angle, wires=qubit)
            
            # Apply a chain of CNOT gates: qubit 0->1, 1->2, ..., (n_qubits-2)->(n_qubits-1)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
