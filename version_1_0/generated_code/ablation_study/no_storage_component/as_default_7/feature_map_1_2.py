import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed


class DistributedParallelBasisFeatureMap(BaseFeatureMap):
    """Distributed Parallel Basis Feature Map.

    This feature map embeds an 80-dimensional input into a quantum state by distributing the
    encoding across multiple layers. In each layer, every qubit is assigned a distinct subset of
    features using predetermined linear combinations. For instance, with 10 qubits, each layer
    assigns 8 features per qubit. For subsequent layers the assignments are rotated to ensure that
    different subsets of features are encoded, thereby providing comprehensive coverage of the input
    space. Each qubit undergoes a single-qubit rotation (using fixed non-trainable coefficients) that
    maps the linear combination of its assigned input features to a rotation angle. An all-to-all
    entanglement step using controlled-Z gates then integrates these distributed encodings into a
    unified quantum state.

    The overall circuit is given by:
       |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_CZ^(l) ∏ᵢ₌₁ᴺ R(Σⱼ ∈ Sᵢ^(l) αᵢⱼ^(l) xⱼ) ] |0⟩,
    where N is the number of qubits (default 10) and Sᵢ^(l) is the subset of features assigned to qubit i in
    layer l. The rotation gate R is implemented as RX for even layers and RZ for odd layers.

    Args:
        n_qubits (int): Number of qubits (default is 10). The input dimension 80 must be divisible by n_qubits.
        num_layers (int): Number of layers of encoding and entanglement (default is 2).
        scale (float): Scaling factor applied to the computed weighted sum to obtain the rotation angle (default is pi).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi) -> None:
        """Initialize the Distributed Parallel Basis Feature Map parameters.

        Args:
            n_qubits (int): Number of qubits used in the circuit. Must evenly divide 80.
            num_layers (int): Number of encoding layers to be applied.
            scale (float): Scaling factor for mapping the weighted sum of features to a rotation angle.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Ensure that the 80-dimensional input can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For DistributedParallelBasisFeatureMap, the input dimension of 80 must be divisible by the number of qubits.")
        self.group_size: int = 80 // self.n_qubits

        self.num_layers: int = num_layers
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Distributed Parallel Basis Feature Map.

        The 80-dimensional input vector is divided into n_qubits groups of equal size (group_size).
        In each layer, every qubit i encodes a block of features chosen by a cyclic rotation: the block
        for qubit i in layer l is given by the indices [block_index * group_size, (block_index + 1) * group_size),
        where block_index = (i + l) mod n_qubits. A fixed linear combination (using coefficients 1/group_size)
        of the selected features is computed and then scaled to form the rotation angle. For even layers,
        the RX gate is applied; for odd layers, the RZ gate is applied. Following the local rotations,
        an all-to-all entanglement is introduced via controlled-Z gates acting on every unique pair of qubits.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Loop over the defined number of layers
        for layer in range(self.num_layers):
            # For each qubit, determine its assigned subset of features for this layer and apply a rotation gate
            for qubit in range(self.n_qubits):
                # Determine the block index by cyclically rotating the assignment across layers
                block_index: int = (qubit + layer) % self.n_qubits
                start_idx: int = block_index * self.group_size
                end_idx: int = start_idx + self.group_size

                # Extract the subset of features for the current qubit in this layer
                feature_subset: np.ndarray = x[start_idx:end_idx]
                
                # Compute the weighted sum using fixed coefficients (here, simply using the average)
                weighted_sum: float = np.sum(feature_subset) / self.group_size
                
                # Calculate the rotation angle
                angle: float = self.scale * weighted_sum

                # Apply a rotation gate; use RX in even layers and RZ in odd layers for variety
                if layer % 2 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])
            
            # All-to-all entanglement: apply controlled-Z gates between every unique pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
