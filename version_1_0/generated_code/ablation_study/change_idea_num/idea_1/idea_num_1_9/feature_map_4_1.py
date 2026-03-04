import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class StitchedAlternatingBlockFeatureMap(BaseFeatureMap):
    """Stitched Alternating Block Feature Map.

    This feature map partitions an 80-dimensional input into eight disjoint blocks, with each block containing 10 features.
    Each block is encoded in a dedicated layer on a 10-qubit circuit. In odd layers (1, 3, 5, 7), each qubit undergoes
    an Rx(2πx) rotation followed by an Rz(2πx) rotation and a ring entanglement is applied using CZ gates between adjacent
    qubits. In even layers (2, 4, 6, 8), the rotations are applied in reverse order (Rz then Rx) and a star entanglement
    pattern is used, where a central qubit is coupled with all others via CZ gates. In addition, after each layer (except
    the final one), a stitching operation is performed by applying a CZ gate between the last qubit of the current layer
    and the first qubit of the next layer to integrate inter-block correlations.

    Overall circuit:
        |Φ(x)⟩ = U_8 S_7 U_7 ... S_1 U_1 |0⟩^(⊗10),
    where U_l is defined as above and S_l = CZ between the last and the first qubit.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, scale: float = 2 * np.pi) -> None:
        """Initialize the Stitched Alternating Block Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers/blocks. Default is 8 (to accommodate an 80-dimensional input).
            scale (float): Scaling factor for rotation angles (applied as 2π * feature). Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale
        
        # Calculate expected dimension of the input. For disjoint blocks, expected_dim = n_layers * n_qubits
        self.expected_dim: int = self.n_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the stitched alternating block feature map.

        The input vector x is partitioned into n_layers disjoint blocks of n_qubits features each.
        For odd layers (1-indexed odd layers):
          - Each qubit undergoes an Rx rotation followed by an Rz rotation with angles calculated as scale * feature.
          - A ring entanglement is applied by executing CZ gates between adjacent qubits (in a cyclic pattern).
        For even layers (1-indexed even layers):
          - Each qubit undergoes an Rz rotation followed by an Rx rotation.
          - A star entanglement is applied by entangling a central qubit (wire 0) with all others via CZ gates.
        After each layer (except the last one), a stitching operation is applied by executing a CZ gate between the
        last qubit (wire n_qubits - 1) of the current layer and the first qubit (wire 0) of the next layer.

        Args:
            x (np.ndarray): Input data array of shape (expected_dim,). For default parameters, x should have 80 entries.
        
        Raises:
            ValueError: If the input dimension does not match the expected dimension.
        """
        if x.shape[0] != self.expected_dim:
            raise ValueError(f"Input dimension mismatch: expected {self.expected_dim} features, but got {x.shape[0]}.")
        
        # Process each layer
        for layer in range(self.n_layers):
            # Determine the starting index for the current block
            start_idx = layer * self.n_qubits
            
            # If layer is odd in 1-indexing (i.e., layer 0, 2, 4, 6 in 0-indexing), use Rx then Rz and ring entanglement
            if (layer + 1) % 2 == 1:
                # Apply rotations for each qubit in the block
                for qubit in range(self.n_qubits):
                    feature_value = x[start_idx + qubit]
                    angle = self.scale * feature_value
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                
                # Ring entanglement: apply CZ between each qubit and its neighbor in a cyclic manner
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
            else:
                # Even layer: Use Rz then Rx and star entanglement
                for qubit in range(self.n_qubits):
                    feature_value = x[start_idx + qubit]
                    angle = self.scale * feature_value
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])
                
                # Star entanglement: entangle the central qubit (wire 0) with every other qubit
                for qubit in range(1, self.n_qubits):
                    qml.CZ(wires=[0, qubit])
            
            # Apply the stitching operator after each layer except the last one
            if layer < self.n_layers - 1:
                # Stitching operator: CZ gate between the last qubit (wire n_qubits - 1) and the first qubit (wire 0)
                qml.CZ(wires=[self.n_qubits - 1, 0])
