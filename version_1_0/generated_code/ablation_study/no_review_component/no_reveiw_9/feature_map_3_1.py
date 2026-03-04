import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Adaptive Dual-Scale Block Rotation with Ring and Swap Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning it evenly into blocks, one per qubit.
    In a 10-qubit system the input is split into 10 blocks of 8 features each. For every qubit, two sets of rotations
    are successively applied. The first rotation block uses a scaling constant c1 to encode fine, local details while the
    second block uses a higher scaling constant c2 to emphasize macro-level attributes. Specifically, for each qubit
    and each feature in its block, an RZ gate followed by an RY gate is applied with the angle given by the product of
    the feature value and the corresponding scaling constant. After these rotations, a ring entanglement layer is applied
    using CNOT gates to connect each qubit to its immediate neighbor in a cyclic manner. Finally, a swap entanglement layer
    applies SWAP gates between qubits separated by half the total number of qubits (e.g. qubit i with qubit i+5 in a 10-qubit
    system), promoting long-range feature interactions. These operations are repeated for L layers (reps), thereby enabling
    iterative feature reuploading and entanglement.
    """

    def __init__(self, n_qubits: int, reps: int = 2, c1: float = 0.5, c2: float = 1.0) -> None:
        """Initialize the Adaptive Dual-Scale Block Rotation with Ring and Swap Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. While the design is generic, the intended execution is on a 10-qubit simulator
                            for an 80-dimensional input.
            reps (int, optional): Number of layers (L) to repeat the rotation and entanglement sequence. Defaults to 2.
            c1 (float, optional): Scaling constant for the fine-detail rotation block. Defaults to 0.5.
            c2 (float, optional): Scaling constant for the macro-level rotation block. Must be greater than c1. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.c1: float = c1
        self.c2: float = c2

        if self.c2 <= self.c1:
            raise ValueError("c2 must be greater than c1 to ensure dual-scale effect.")

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the adaptive dual-scale block rotation feature map with ring and swap entanglement.

        The 80-dimensional input x is partitioned into n_qubits blocks, each of size (80/n_qubits).
        For every qubit, two sequential rotation blocks are applied over its assigned features. In the first rotation block,
        for each feature the circuit applies an RZ gate followed by an RY gate with rotation angle c1 * feature.
        In the second rotation block, the same is done with rotation angle c2 * feature. After processing all qubits,
        a ring entanglement layer connects each qubit with its immediate neighbor in a cyclic fashion using CNOT gates.
        Finally, a swap entanglement layer couples pairs of qubits separated by n_qubits/2 (e.g., qubit i with qubit i+5
        for a 10-qubit system) by applying SWAP gates. This full sequence is repeated for the specified number of layers (reps).

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input data must be 80-dimensional, but got {x.shape[0]}.")
        
        if 80 % self.n_qubits != 0:
            raise ValueError(f"The input dimension 80 cannot be evenly partitioned among {self.n_qubits} qubits.")

        block_size: int = 80 // self.n_qubits
        
        # Repeat the encoding and entanglement sequence for each layer
        for l in range(self.reps):
            # Apply dual-scale rotation blocks for each qubit
            for i in range(self.n_qubits):
                # Determine the block of features assigned to qubit i
                start_index: int = i * block_size
                end_index: int = (i + 1) * block_size
                x_block: np.ndarray = x[start_index:end_index]
                
                # First rotation block: Fine local details using scaling constant c1
                for feature in x_block:
                    qml.RZ(phi=self.c1 * feature, wires=[i])
                    qml.RY(phi=self.c1 * feature, wires=[i])
                
                # Second rotation block: Macro-level attributes using scaling constant c2
                for feature in x_block:
                    qml.RZ(phi=self.c2 * feature, wires=[i])
                    qml.RY(phi=self.c2 * feature, wires=[i])
            
            # Ring entanglement layer: Connect each qubit to its immediate neighbor in a cyclic manner
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            
            # Swap entanglement layer: Couple qubits separated by n_qubits/2 indices
            half: int = self.n_qubits // 2
            for i in range(half):
                swap_partner: int = (i + half) % self.n_qubits
                qml.SWAP(wires=[i, swap_partner])
