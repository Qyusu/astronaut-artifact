import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# The following implementation is based on the idea of "Cyclic Interleaved Encoding with Extended Global Entanglement Layers".
# In this design, the 80 input features are split into 4 subsets of 20 features each.
# For each subset, we interleave the encoding across all qubits in a round-robin fashion: 
# each feature in the subset is applied as a rotation gate on the qubit (index mod n_qubits).
# The rotation axis is chosen cyclically in the order: RX, RY, RZ based on the index of the feature within the subset (j mod 3).
# The rotation angle for each gate is π multiplied by the corresponding feature value.
# After all encoding rotations are applied (for all 4 subsets, total 80 rotations), we add a local entanglement layer 
# which is implemented as a ring of CNOT gates connecting adjacent qubits (with a wrap-around from the last qubit to the first).
# Finally, two full rounds of global entanglement are applied using a complete graph of CZ gates (every pair of qubits gets entangled).


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map implementing the Cyclic Interleaved Encoding with Extended Global Entanglement Layers.

    This feature map encodes an 80-dimensional input vector by splitting it into 4 subsets of 20 features each.
    Each subset is interleaved and encoded across all qubits using a cyclic rotation (Rx, Ry, Rz),
    where the rotation angle is given by π times the feature value.
    After encoding, a local entanglement layer (ring of CNOT gates) is applied, followed by
    two rounds of global entanglement using a complete graph of CZ gates.
    """
    
    def __init__(self, n_qubits: int, global_rounds: int = 2) -> None:
        """Initialize the Seed feature map.

        Args:
            n_qubits (int): number of qubits
            global_rounds (int, optional): number of rounds of global entanglement. Defaults to 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.global_rounds: int = global_rounds
        
        # Fixed hyperparameters for this feature map design
        self.n_subsets: int = 4         # number of subsets to split 80 features into
        self.subset_size: int = 20      # each subset has 20 features
        self.total_features: int = 80   

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is assumed to be an 80-dimensional array.

        Args:
            x (np.ndarray): input data with shape (80,)
        """
        # Check that input has the expected dimension
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, got {x.shape[0]}")
        
        # Encoding Stage: For each of the 4 subsets, apply rotation gates using the features.
        # Each subset of 20 features is interleaved across the qubits in a round-robin manner.
        # The rotation axis is chosen cyclically: if (feature index mod 3 == 0) use RX, == 1 use RY, else use RZ.
        for subset in range(self.n_subsets):
            base_idx = subset * self.subset_size
            for j in range(self.subset_size):
                # Determine the target qubit in a round-robin manner
                wire = j % self.n_qubits
                # Determine the rotation angle: π multiplied by the feature value
                rotation_angle = np.pi * x[base_idx + j]
                
                # Choose the rotation axis cyclically based on the index within the subset
                if j % 3 == 0:
                    qml.RX(phi=rotation_angle, wires=[wire])
                elif j % 3 == 1:
                    qml.RY(phi=rotation_angle, wires=[wire])
                else:
                    qml.RZ(phi=rotation_angle, wires=[wire])

        # Local Entanglement Layer: Apply a ring of CNOT gates connecting adjacent qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        # Connect the last qubit back to the first to complete the ring
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Extended Global Entanglement Layers: Two rounds of full entanglement using a complete graph of CZ gates
        for _ in range(self.global_rounds):
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
