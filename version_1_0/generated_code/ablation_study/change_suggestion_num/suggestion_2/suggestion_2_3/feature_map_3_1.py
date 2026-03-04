import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedRingEntangledRotationMap(BaseFeatureMap):
    """Simplified Ring-Entangled Rotation Map feature map.

    In this feature map, the 80-dimensional PCA-reduced MNIST data is divided into equal segments, each of which is
    encoded on one qubit. For a given qubit, for each of its local 8 features, an RY rotation with an angle computed as
    π times the feature value is applied, immediately followed by an RZ rotation with an angle computed as (π/2) times
    the feature value. After the local encoding, a ring entanglement layer is applied using controlled-Z (CZ) gates
    between each qubit and its immediate neighbor with periodic boundary conditions.

    The overall circuit is given by:
        Φ(x) = U_ent [ ⨂_(j=1)^(n_qubits) (∏_(k=1)^(group_size) (RZ(π/2 * x_{8(j-1)+k}) RY(π * x_{8(j-1)+k}))) ] |0>^{⊗ n_qubits},
    where the entanglement layer
        U_ent = ∏_(j=1)^(n_qubits) CZ(j, (j mod n_qubits) + 1)
    creates a ring topology among the qubits.
    """

    def __init__(self, n_qubits: int, local_y_scale: float = np.pi, local_z_scale: float = np.pi / 2) -> None:
        """Initialize the Simplified Ring-Entangled Rotation Map feature map.

        Args:
            n_qubits (int): Number of qubits. The 80-dimensional input will be evenly divided among these qubits.
            local_y_scale (float, optional): Scaling factor for local RY rotations (default is π).
            local_z_scale (float, optional): Scaling factor for local RZ rotations (default is π/2).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_y_scale: float = local_y_scale
        self.local_z_scale: float = local_z_scale

        # Ensure that the 80-dimensional input can be evenly divided among qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Simplified Ring-Entangled Rotation Map.

        The 80-dimensional input is divided into segments, each of which is encoded on a dedicated qubit. For each qubit:
          - For every feature in its segment, apply an RY rotation with angle = π * feature value,
            followed by an RZ rotation with angle = (π/2) * feature value.
          - Apply a ring entanglement layer using CZ gates between each qubit and its immediate neighbor (with periodic
            boundary conditions).

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Local feature encoding
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RY rotation: angle = π * x[idx]
                qml.RY(phi=self.local_y_scale * x[idx], wires=j)
                # Apply RZ rotation: angle = (π/2) * x[idx]
                qml.RZ(phi=self.local_z_scale * x[idx], wires=j)

        # Ring entanglement layer with periodic boundary conditions
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])
