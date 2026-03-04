import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockEncodedRingMap(BaseFeatureMap):
    """Block-Encoded Ring Map feature map.

    This feature map partitions the 80-dimensional PCA-reduced MNIST data into equal segments, each allocated to one qubit. 
    For each qubit, the encoding is performed in two successive blocks:
      1. A block of RY rotations with angles equal to π multiplied by the feature value (amplitude encoding).
      2. A block of RZ rotations with angles equal to (π/2) multiplied by the feature value (phase encoding).
    Finally, a ring entanglement layer is applied using controlled-Z (CZ) gates between each qubit and its immediate neighbor 
    with periodic boundary conditions.

    The overall circuit is described by:
        Φ(x) = U_ent [ ⨂_(j=1)^(n_qubits) ( ∏_(k=1)^(group_size) RY(π*x_{8(j-1)+k}) )( ∏_(k=1)^(group_size) RZ((π/2)*x_{8(j-1)+k}) ) ] |0>^(⊗ n_qubits),
    where the entanglement layer
        U_ent = ∏_(j=1)^(n_qubits) CZ(j, (j mod n_qubits)+1)
    creates a ring topology among the qubits.
    """

    def __init__(self, n_qubits: int, local_y_scale: float = np.pi, local_z_scale: float = np.pi/2) -> None:
        """Initialize the Block-Encoded Ring Map feature map.

        Args:
            n_qubits (int): Number of qubits. The 80-dimensional input is evenly divided among these qubits.
            local_y_scale (float, optional): Scaling factor for the RY rotations (default is π).
            local_z_scale (float, optional): Scaling factor for the RZ rotations (default is π/2).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_y_scale: float = local_y_scale
        self.local_z_scale: float = local_z_scale

        # Ensure the 80-dimensional input can be evenly divided among qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the Block-Encoded Ring Map quantum circuit.

        The input data is divided into segments, each of which is encoded on a dedicated qubit.
        For each qubit:
          - Block 1: Apply a series of RY rotations with angle = π * feature_value for each feature in the segment.
          - Block 2: Apply a series of RZ rotations with angle = (π/2) * feature_value for each feature in the segment.
        After the local encodings, a ring entanglement layer is applied where controlled-Z (CZ) gates entangle adjacent qubits
        in a cyclic manner.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Local block encoding for each qubit
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            # First block: Apply RY rotations (amplitude encoding)
            for idx in range(start_idx, end_idx):
                angle = self.local_y_scale * x[idx]
                qml.RY(phi=angle, wires=j)
            # Second block: Apply RZ rotations (phase encoding)
            for idx in range(start_idx, end_idx):
                angle = self.local_z_scale * x[idx]
                qml.RZ(phi=angle, wires=j)

        # Ring entanglement layer: apply CZ gates between each qubit and its neighbor (with periodic boundary conditions)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])
