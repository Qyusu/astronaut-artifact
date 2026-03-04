import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Non-Overlapping Block Rotation Map with Global CZ Enrichment.

    This feature map encodes an 80-dimensional classical input vector in a two-step procedure:
    1. The input vector is divided into non-overlapping blocks of size equal to the number of qubits.
       For a 10-qubit simulator, the 80-dimensional input is split into 8 blocks of 10 features each.
       Within each block, every feature is scaled by a fixed factor (default: 2π) and encoded onto a qubit
       using an RY rotation. After the rotation layer in each block, an intra-block entanglement is created
       using a CNOT ladder applied sequentially over the qubits.
    2. After processing all blocks, a global entanglement layer is appended. This layer applies a CZ network
       arranged in a ring topology across all qubits, thereby integrating inter-block correlations.

    The overall transformation is given by:
        Φ(x) = E_{CZ}^{global} ∏_{k=1}^{num_blocks} [ E_{CNOT}^{(k)} ⋅ ⨂_{j=1}^{n_qubits} R_y(2π x_{k*n_qubits+j}) ] |0⟩^{⊗n_qubits}

    Note: The input vector should be an 80-dimensional numpy array with values normalized in [0, 1].
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi) -> None:
        """Initialize the Non-Overlapping Block Rotation Map with Global CZ Enrichment.

        Args:
            n_qubits (int): Number of qubits. For the canonical implementation, this is 10.
            scaling (float, optional): Scaling factor applied to each feature value. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The procedure follows these steps:
          1. Divide the 80-dimensional input vector into non-overlapping blocks of size n_qubits.
          2. For each block:
             - Apply an RY rotation to each qubit with an angle given by scaling * x_value.
             - Apply an intra-block entanglement using a CNOT ladder among the qubits.
          3. Append a global entanglement layer using CZ gates in a ring topology across the qubits.

        Args:
            x (np.ndarray): Input data of shape (80,), with each element normalized to the range [0, 1].
        """
        total_features: int = x.shape[0]  # Expected to be 80
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} is not divisible by n_qubits {self.n_qubits}.")

        num_blocks: int = total_features // self.n_qubits

        # Process each non-overlapping block
        for block in range(num_blocks):
            # Encode features of the current block using RY rotations
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                angle: float = self.scaling * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply intra-block entanglement: a CNOT ladder across the qubits in the block
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement layer: apply a CZ ring across all qubits
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
