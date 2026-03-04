import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class UCRFMFeatureMap(BaseFeatureMap):
    """Uniform Cyclic Ring Feature Map (UCRFM).

    In the UCRFM design, the 80-dimensional input is divided into a number of blocks (default 10),
    with each block containing 8 features assigned to a dedicated qubit. Each qubit applies a fixed cyclic
    sequence of rotation gates in the order RY, RX, RZ repeated as necessary. The rotation angles for each
    gate are computed as 2π times the corresponding normalized feature value.

    An entanglement layer is then applied as a closed ring of controlled-RZ (CRZ) gates. For each qubit j,
    the phase parameter for its CRZ gate is computed as 2π times the uniform average of its associated block
    of features, i.e., (2π/8) times the sum of the 8 features. The CRZ gate connects qubit j to qubit ((j + 1) mod N).
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """Initialize the UCRFM feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10. Must evenly divide 80.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"Number of qubits ({self.n_qubits}) must evenly divide 80.")
        self.block_size: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the UCRFM feature map.
        
        The circuit partitions the 80-dimensional input into blocks. On each qubit, a fixed cyclic sequence
        of rotations is applied according to the order: [RY, RX, RZ, RY, RX, RZ, RY, RX]. Each rotation's angle
        is given by 2π multiplied by the corresponding feature value. Then, an entanglement layer is applied
        using CRZ gates arranged in a ring, where the phase for the entangling gate on each qubit is computed
        as (2π/8) times the sum of the features in that block.
        
        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError(f"Input vector must be of length 80, got {x.shape[0]}.")
        
        # Define the fixed cyclic rotation sequence for each qubit
        rotation_sequence = [qml.RY, qml.RX, qml.RZ, qml.RY, qml.RX, qml.RZ, qml.RY, qml.RX]

        # Local rotation layer: apply rotations for each qubit
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = x[start_idx:end_idx]
            
            # Apply the fixed cyclic rotations using the predetermined sequence
            for idx, feature in enumerate(block):
                angle = 2 * np.pi * feature
                rotation_gate = rotation_sequence[idx % len(rotation_sequence)]
                rotation_gate(phi=angle, wires=qubit)
        
        # Entanglement layer: apply a ring of CRZ gates connecting adjacent qubits
        for qubit in range(self.n_qubits):
            # Compute the phase as 2π times the uniform average of the block's features
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = x[start_idx:end_idx]
            # The uniform average is sum(block)/block_size, so phase = 2π * (sum/block_size) = (2π/block_size) * sum(block)
            phase = (2 * np.pi / self.block_size) * np.sum(block)
            
            # Determine the adjacent qubit in a cyclic ring (with periodic boundary conditions)
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CRZ(phi=phase, wires=[qubit, next_qubit])
