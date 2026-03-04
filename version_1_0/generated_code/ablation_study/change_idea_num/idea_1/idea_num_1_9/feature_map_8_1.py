import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class PureRoundRobinOptimizedScalingFeatureMap(BaseFeatureMap):
    """Pure Round-Robin with Optimized Scaling Feature Map.

    This feature map first sorts the input vector using PCA and then reorders it using a pure round-robin
    approach, ensuring that local feature clusters are evenly distributed. The reordered 80-dimensional vector is
    partitioned into eight disjoint blocks, each containing 10 features. In each block, odd layers apply an
    Rx(0.6·2πx) rotation followed by an Rz(0.6·2πx) rotation with a ring entanglement pattern (CZ gates between
    neighboring qubits). In even layers, the rotation order is reversed (Rz then Rx) with a star entanglement
    pattern (entangling the central qubit with all others). A stitching operator, implemented as a CZ gate connecting
    the last qubit of one layer to the first qubit of the next, fuses the block representations.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, scaling: float = 0.6) -> None:
        """Initialize the Pure Round-Robin with Optimized Scaling Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            scaling (float): Fixed scaling factor for the rotation angles. The rotation angles are computed as
                             scaling * 2π * x, where x is the corresponding feature value. Default is 0.6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scaling: float = scaling
        
        # The expected dimension of the input vector (80 for default parameters)
        self.expected_dim: int = self.n_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Pure Round-Robin with Optimized Scaling Feature Map.

        The input vector x (of shape (80,)) is assumed to be PCA-sorted. It is then reordered via a pure round-robin
        scheme to produce x'', and partitioned into eight disjoint blocks (layers) of 10 features each.

        For each layer l = 1,...,8:
          - If l is odd:
              * Each qubit undergoes an Rx(0.6·2πx) rotation followed by an Rz(0.6·2πx) rotation.
              * A ring entanglement pattern is applied by executing CZ gates between adjacent qubits in a cyclic manner.
          - If l is even:
              * The rotation order is reversed (Rz then Rx).
              * A star entanglement pattern is applied by entangling the central qubit (wire 0) with all other qubits.

        After each layer (except the final one), a stitching operator is applied in the form of a CZ gate
        connecting the last qubit (wire n_qubits-1) of the current layer to the first qubit (wire 0) of the next layer.

        Args:
            x (np.ndarray): Input data array of shape (expected_dim,). For default parameters, x should have 80 entries.

        Raises:
            ValueError: If the input dimension does not match the expected dimension.
        """
        if x.shape[0] != self.expected_dim:
            raise ValueError(f"Input dimension mismatch: expected {self.expected_dim} features, but got {x.shape[0]}.")

        # Reorder the input vector using a pure round-robin approach
        # This distributes the features evenly into 8 blocks. For example, block 0 takes x[0], x[8], ..., x[72];
        # block 1 takes x[1], x[9], ..., x[73]; and so on.
        x_rr = np.concatenate([x[i:self.expected_dim:self.n_layers] for i in range(self.n_layers)])

        # Process each layer (block)
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            
            # For each qubit in the current layer, apply rotations based on the corresponding feature
            for qubit in range(self.n_qubits):
                angle = self.scaling * 2 * np.pi * x_rr[start_idx + qubit]
                if (layer + 1) % 2 == 1:
                    # Odd layer: Apply Rx then Rz
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    # Even layer: Apply Rz then Rx
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])
            
            # Apply entanglement pattern based on layer parity
            if (layer + 1) % 2 == 1:
                # Odd layer: Ring entanglement - connect each qubit to its neighbor cyclically
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
            else:
                # Even layer: Star entanglement - connect central qubit (wire 0) to all other qubits
                for qubit in range(1, self.n_qubits):
                    qml.CZ(wires=[0, qubit])
            
            # Apply the stitching operator between consecutive layers (except after the final layer)
            if layer < self.n_layers - 1:
                # Stitching operator: CZ gate connecting the last qubit of the current layer (wire n_qubits-1)
                # to the first qubit of the next layer (wire 0)
                qml.CZ(wires=[self.n_qubits - 1, 0])
