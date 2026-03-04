import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if necessary can be placed here


class SeedFeatureMap(BaseFeatureMap):
    """Overlapping Block Rotation Map with Alternating Entanglement.

    This feature map partitions the 80-dimensional input (already reduced via PCA)
    into overlapping blocks using a sliding window. Each block (of size 10 with a stride of 5)
    applies rotations on 10 qubits and an entanglement layer that alternates between a CNOT ladder
    (for even-indexed blocks) and a ring topology (for odd-indexed blocks).

    The rotation applied on each qubit is an RY gate with an angle given by 2π times the feature value.
    
    The overall unitary is given by a product of these block unitaries.

    Note: This implementation is designed to work on a 10-qubit device.
    
    Formula:
        Φ(x) = ∏ₖ E^(k) ( ⨂₍ⱼ₌₁₎^(10) RY(2π * x[(k-1)*stride + j]) ) |0⟩^(⊗10)
    
    Args:
        BaseFeatureMap: The base feature map class.
    """

    def __init__(self, n_qubits: int, block_size: int = 10, stride: int = 5, scaling: float = 2 * np.pi) -> None:
        """Initialize the Overlapping Block Rotation Map with Alternating Entanglement.

        Args:
            n_qubits (int): Number of qubits (should be 10 for this implementation).
            block_size (int, optional): Size of each block. Defaults to 10.
            stride (int, optional): Stride for the sliding window over the input vector. Defaults to 5.
            scaling (float, optional): Linear scaling factor for the rotation angles. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.stride: int = stride
        self.scaling: float = scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map using the overlapping block method.

        This method partitions the input data into overlapping blocks and for each block applies
        an RY rotation layer on each qubit based on the block's features followed by an entanglement
        layer. The entanglement layer alternates: even-indexed blocks use a linear CNOT chain while
        odd-indexed blocks use a ring topology (i.e., a CNOT ladder with an extra connection from the last
        qubit back to the first).

        Args:
            x (np.ndarray): Input data with shape (80,), where each value is in [0.0, 1.0].
        """
        # Calculate the number of overlapping blocks
        n_features = x.shape[0]
        n_blocks = (n_features - self.block_size) // self.stride + 1

        # Loop over each block and apply the corresponding operations
        for block_index in range(n_blocks):
            start = block_index * self.stride
            # Extract the block of features (block_size elements)
            block_data = x[start : start + self.block_size]

            # Rotation Layer: Apply RY rotations on each qubit based on the block's features
            for qubit in range(self.block_size):
                # Compute rotation angle: scaling * feature value (feature is already in [0,1])
                theta = self.scaling * block_data[qubit]
                qml.RY(phi=theta, wires=[qubit])

            # Entanglement Layer: Alternate between a CNOT ladder and a ring topology
            if block_index % 2 == 0:
                # Even-indexed block (0-based): use a linear CNOT ladder
                for qubit in range(self.block_size - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
            else:
                # Odd-indexed block: use a ring topology
                for qubit in range(self.block_size - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
                # Close the ring by connecting the last qubit back to the first
                qml.CNOT(wires=[self.block_size - 1, 0])

        # End of feature_map. The overall circuit is the sequential application
        # of all the overlapping block operations.