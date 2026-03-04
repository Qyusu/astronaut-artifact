import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Dual-Axis Parallel Encoding with Global CZ Feature Map.

    This feature map encodes an 80-dimensional classical input vector into a quantum circuit on a 10-qubit device.
    The encoding involves the following steps:

    1. The input vector (of length 80) is divided into 8 non-overlapping blocks of 10 features each.

    2. For each block:
       - Each feature in the block is encoded on its corresponding qubit by applying a dual-axis rotation:
         * An RY rotation with an angle equal to 2π multiplied by the feature value.
         * An RZ rotation with a fixed phase offset (default π/4).
       - After encoding the features, an intra-block entanglement is introduced via a CNOT ladder
         connecting the qubits sequentially (from qubit 0 to qubit 9 within the block).

    3. After processing all blocks, a global entanglement layer is applied using a ring of CZ gates
       across all qubits to integrate correlations from the different blocks.

    The overall circuit implements the transformation:
    
      Φ(x) = E_{CZ}^{global} ∏_{k=1}^{8} [ E_{CNOT}^{(k)} ⋅ ⨂_{j=1}^{10} ( R_z(π/4) · R_y(2π·x_{10(k-1)+j}) ) ] |0⟩^{⊗10}

    Note: The input vector x must be an 80-dimensional NumPy array with values normalized within [0, 1].
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi, phase_offset: float = np.pi / 4) -> None:
        """Initialize the Dual-Axis Parallel Encoding with Global CZ feature map.

        Args:
            n_qubits (int): Number of qubits available (for this implementation, 10 qubits are expected).
            scaling (float, optional): Scaling factor for the RY rotation. Defaults to 2π.
            phase_offset (float, optional): Fixed rotation angle for the RZ rotation. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.phase_offset: float = phase_offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        Steps:
          1. Divide the 80-dimensional input vector into non-overlapping blocks of size n_qubits.
          2. For each block, for each of the n_qubits (10):
             - Apply an RY rotation with angle = scaling * x_value.
             - Apply an RZ rotation with a constant phase (phase_offset).
          3. Apply intra-block entanglement by executing a CNOT ladder on the qubits of the block.
          4. Finally, add a global entanglement layer using a ring topology of CZ gates across all qubits.

        Args:
            x (np.ndarray): Input data of shape (80,), with values normalized in [0, 1].
        """
        total_features: int = x.shape[0]  # Should be 80
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} is not divisible by n_qubits {self.n_qubits}.")

        num_blocks: int = total_features // self.n_qubits

        # Process each block sequentially
        for block in range(num_blocks):
            # Dual-axis encoding for each qubit in the block
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                # Compute rotation angle for RY: scaled feature value
                angle_ry: float = self.scaling * x[feature_index]
                qml.RY(phi=angle_ry, wires=[qubit])
                # Apply fixed RZ rotation with a preset phase offset
                qml.RZ(phi=self.phase_offset, wires=[qubit])
            
            # Apply intra-block entanglement: CNOT ladder across qubits within the block
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement layer: CZ gates arranged in a ring topology across all qubits
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
