import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Multi-Layer Global Entangled Cyclic Feature Map.

    This feature map partitions the 80-dimensional input features into several segments (by default, 4 segments of 20 features each).
    In each segment, the features are encoded by applying single-qubit rotation gates with angles computed as π*x, where x is the input feature value.
    The assignment to qubits is done via a modulo operation and the rotation axis is chosen cyclically:
        - if (global feature index mod 3 == 0): apply RZ
        - if (global feature index mod 3 == 1): apply RX
        - if (global feature index mod 3 == 2): apply RY
    After encoding each segment, a global entanglement layer is applied using a ring of CNOT gates that connects each qubit
    to its nearest neighbor in a closed loop. This layered approach deepens local and global correlations between features.
    """

    def __init__(self, n_qubits: int, n_segments: int = 4) -> None:
        """Initialize the Multi-Layer Global Entangled Cyclic Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (e.g., 10 for a 10-qubit simulator).
            n_segments (int, optional): Number of segments to partition the 80 input features. Default is 4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_segments: int = n_segments
        
        # Check that the 80 features can be evenly divided into the number of segments
        if 80 % self.n_segments != 0:
            raise ValueError(f"Number of segments {self.n_segments} does not evenly divide 80 features.")
        self.seg_size: int = 80 // self.n_segments

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Multi-Layer Global Entangled Cyclic Feature Map.

        The circuit is built as follows:
          1. Divide the 80 input features into segments (default 4 segments of 20 features each).
          2. For each feature in a segment (with global feature index i = seg * seg_size + local_index + 1):
             - Determine the assigned qubit using: qubit = (i mod n_qubits).
             - Compute the rotation angle: angle = π * x[i-1] (x is 0-indexed).
             - Apply a rotation gate on the assigned qubit using a cyclic rule:
                   if (i mod 3 == 0): use RZ
                   if (i mod 3 == 1): use RX
                   if (i mod 3 == 2): use RY
          3. After encoding the segment, apply a global entanglement layer using a closed ring of CNOT gates:
             - For each qubit q, apply a CNOT with control q and target ((q + 1) mod n_qubits).
          4. Repeat for all segments sequentially.

        Args:
            x (np.ndarray): Input data of shape (80,), where each feature is normalized to [0.0, 1.0].
        """
        # Process each segment sequentially
        for seg in range(self.n_segments):
            # Compute the start and end indices for the current segment
            start_index: int = seg * self.seg_size
            end_index: int = start_index + self.seg_size
            
            # Encode features in the current segment
            for local_idx in range(self.seg_size):
                # Global feature index (1-indexed)
                global_feature_index: int = start_index + local_idx + 1
                # Corresponding index for the input array (0-indexed)
                x_index: int = start_index + local_idx
                
                # Determine the qubit assignment using modulo n_qubits
                qubit: int = global_feature_index % self.n_qubits
                
                # Compute rotation angle
                angle: float = np.pi * x[x_index]
                
                # Determine the rotation axis in a cyclic manner based on (global feature index mod 3)
                remainder: int = global_feature_index % 3
                if remainder == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif remainder == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif remainder == 2:
                    qml.RY(phi=angle, wires=[qubit])
            
            # Apply a global entanglement layer with a ring of CNOT gates
            for q in range(self.n_qubits):
                target: int = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
        
        # End of feature map circuit
        return
