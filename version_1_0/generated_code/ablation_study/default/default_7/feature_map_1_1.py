import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class BlockRotationEntanglementLadderFeatureMap(BaseFeatureMap):
    """
    Block Rotation with Entanglement Ladder feature map.

    This feature map partitions the 80-dimensional PCA-reduced MNIST data into a number
    of blocks (default 8) with each block containing a number of features equal to the
    number of qubits (default 10). For each block, the corresponding features are linearly
    scaled (by a factor, typically 2π) and used as rotation angles for single-qubit RY
    operations. After applying the rotation layer, an entanglement layer is applied via a
    ladder of CNOT gates (with a configurable depth). This design embeds local and non-local
    correlations in the encoded quantum state.

    The circuit implemented is equivalent to:
    
    Φ(x) = ∏_{l=1}^{num_blocks} [ E_CNOT^(l) ∘ (⊗_{j=1}^{n_qubits} RY(rotation_scaling * x[l*n_qubits + j]) ) ] |0⟩^(⊗ n_qubits)

    Note:
      - The input x must be an 80-dimensional vector.
      - The product n_qubits * num_blocks must equal 80.
    """

    def __init__(self, n_qubits: int = 10, entanglement_depth: int = 1, num_blocks: int = 8, rotation_scaling: float = 2*np.pi) -> None:
        """
        Initialize the Block Rotation with Entanglement Ladder feature map.

        Args:
            n_qubits (int, optional): Number of qubits used in the circuit. Default is 10.
            entanglement_depth (int, optional): Number of repeated CNOT ladder layers after each block rotation. Default is 1.
            num_blocks (int, optional): Number of blocks into which the input is partitioned. Default is 8.
            rotation_scaling (float, optional): Scaling factor for converting feature values to rotation angles. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.entanglement_depth: int = entanglement_depth
        self.num_blocks: int = num_blocks
        self.rotation_scaling: float = rotation_scaling

        # Ensure that the total features encoded matches the required 80 dimensions.
        if self.n_qubits * self.num_blocks != 80:
            raise ValueError(f"Invalid configuration: n_qubits * num_blocks must equal 80. Received {self.n_qubits} * {self.num_blocks} != 80.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Block Rotation with Entanglement Ladder feature map.

        The circuit applies, for each block, a layer of RY rotations followed by an entanglement
        layer implemented as a CNOT gate ladder.

        Args:
            x (np.ndarray): Input data (80-dimensional PCA-reduced MNIST data), where each
                            feature is normalized in the range [0.0, 1.0].
        """
        # Process each block separately
        for block in range(self.num_blocks):
            # Apply single-qubit Ry rotations for each qubit in this block
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                # Scale the feature and apply the Ry rotation
                theta: float = self.rotation_scaling * x[feature_index]
                qml.RY(phi=theta, wires=[qubit])
            
            # Apply the entanglement layer as a ladder of CNOT gates
            for depth in range(self.entanglement_depth):
                # Create a chain of CNOT gates connecting adjacent qubits
                for wire in range(self.n_qubits - 1):
                    qml.CNOT(wires=[wire, wire + 1])
                # Optionally, to form a ring entanglement, connect the last qubit back to the first.
                # Uncomment the line below if ring entanglement is desired.
                # qml.CNOT(wires=[self.n_qubits - 1, 0])
