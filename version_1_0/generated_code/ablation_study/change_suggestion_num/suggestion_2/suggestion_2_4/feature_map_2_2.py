import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Partitioned Dual-Stage Alternating Rotation Feature Map.

    This feature map embeds 80 input features into a quantum state by partitioning the features into 10 groups of 8,
    where each group is encoded on a dedicated qubit. The encoding is performed in two successive stages per qubit:

      Stage 1 Encoding (first 4 features of the partition):
          - Apply RY rotation with angle = π * feature_value,
          - Then RZ rotation with angle = 2π * feature_value,
          - Followed by another RY and RZ (using the 3rd and 4th features, respectively).

      Stage 2 Encoding (last 4 features of the partition):
          - Apply RZ rotation with angle = 2π * feature_value,
          - Then RY rotation with angle = π * feature_value,
          - Followed by another RZ and RY (using the 7th and 8th features, respectively).

    After the encoding stages, a chain entanglement layer is applied by forming a ring of CZ gates connecting
    each qubit to its neighbor (using periodic boundary conditions). Finally, a global all-to-all entanglement
    layer is applied by entangling every unique pair of qubits with a CZ gate, thereby capturing long-range
    feature interactions.

    The overall operation is given by:
      |Φ(x)⟩ = U_all2all · U_chain · (∏[U_enc2^(i)]) · (∏[U_enc1^(i)]) |0⟩^(⊗10),
    where U_enc1^(i) and U_enc2^(i) are the encoding operations for qubit i.
    """
    
    def __init__(self, n_qubits: int, ry_scale: float = np.pi, rz_scale: float = 2 * np.pi) -> None:
        """Initialize the Seed (Partitioned Dual-Stage Alternating Rotation) feature map class.

        Args:
            n_qubits (int): Number of qubits. For this feature map, it should be set to 10.
            ry_scale (float, optional): Scaling factor for RY rotations. Default is π.
            rz_scale (float, optional): Scaling factor for RZ rotations. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.ry_scale: float = ry_scale
        self.rz_scale: float = rz_scale
        
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Partitioned Dual-Stage Alternating Rotation Feature Map.

        This method partitions the 80-dimensional input vector into 10 groups of 8 features each. For each qubit,
        the first 4 features are encoded via an alternating sequence of RY and RZ rotations, and the remaining 4
        features are encoded using a reversed rotation order (RZ followed by RY).

        After the encoding, a chain entanglement layer (ring of CZ gates) is applied, followed by a global
        all-to-all CZ entanglement layer to capture both local and long-range correlations.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 elements.")
        
        # Partition the 80 features into 10 groups of 8 features each
        for qubit in range(self.n_qubits):
            part_start = qubit * 8
            
            # Stage 1 Encoding: Process the first 4 features for this qubit
            # Apply RY rotation with angle = π * x
            qml.RY(phi=self.ry_scale * x[part_start + 0], wires=[qubit])
            # Apply RZ rotation with angle = 2π * x
            qml.RZ(phi=self.rz_scale * x[part_start + 1], wires=[qubit])
            # Apply another RY rotation with angle = π * x
            qml.RY(phi=self.ry_scale * x[part_start + 2], wires=[qubit])
            # Apply another RZ rotation with angle = 2π * x
            qml.RZ(phi=self.rz_scale * x[part_start + 3], wires=[qubit])
            
            # Stage 2 Encoding: Process the remaining 4 features with reversed rotation order
            # Apply RZ rotation with angle = 2π * x
            qml.RZ(phi=self.rz_scale * x[part_start + 4], wires=[qubit])
            # Apply RY rotation with angle = π * x
            qml.RY(phi=self.ry_scale * x[part_start + 5], wires=[qubit])
            # Apply another RZ rotation with angle = 2π * x
            qml.RZ(phi=self.rz_scale * x[part_start + 6], wires=[qubit])
            # Apply another RY rotation with angle = π * x
            qml.RY(phi=self.ry_scale * x[part_start + 7], wires=[qubit])
        
        # Chain Entanglement Layer: Create a ring of CZ gates connecting each qubit with its neighbor
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # Global All-to-All Entanglement Layer: Apply CZ gates between every unique pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
