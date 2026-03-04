import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class BalancedPCARoundRobinStitchingFeatureMap(BaseFeatureMap):
    """Balanced PCA Round-Robin Stitching Feature Map.

    This feature map first normalizes and sorts the 80-dimensional PCA-reduced MNIST data according
    to PCA-explained variance. Instead of clustering the highest-variance features, a balanced round-robin
    allocation distributes them evenly into eight disjoint blocks, each containing 10 features.

    A fixed scaling factor, s (default s = 0.6), is applied such that the rotation angles are given by 2π * s * x'.
    Each block is encoded on a dedicated 10-qubit layer:
      - For odd-numbered layers (1, 3, 5, 7): each qubit undergoes an Rx rotation followed by an Rz rotation and
        a ring entanglement is applied via CZ gates connecting adjacent qubits in a cyclic pattern.
      - For even-numbered layers (2, 4, 6, 8): the rotation order is reversed (Rz then Rx) and a star entanglement
        pattern is applied, where a central qubit (wire 0) is entangled with all other qubits.

    Between consecutive layers (layers 1 to 7), a stitching operator is applied in the form of a CZ gate
    connecting the last qubit (wire 9) of the current layer to the first qubit (wire 0) of the next layer.

    Overall, the feature map implements the unitary
      |Φ(x)⟩ = U₈ S₇ U₇ ... S₁ U₁ |0⟩^(⊗10),
    where Uₗ is defined as above and Sₗ = CZ_{10,1} (in 0-indexing: CZ between wire 9 and wire 0).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, s: float = 0.6) -> None:
        """Initialize the Balanced PCA Round-Robin Stitching Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of disjoint blocks (layers). For an 80-dimensional input, default is 8.
            s (float): Fixed scaling factor for the rotation angles. The rotation angles are computed as 2π * s * feature.
                       Default is 0.6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.s: float = s

        # For disjoint blocks, the expected input dimension is n_layers * n_qubits (80 for default parameters)
        self.expected_dim: int = self.n_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Balanced PCA Round-Robin Stitching Feature Map.

        The 80-dimensional input vector x is assumed to be normalized and sorted by PCA-explained variance.
        It is then re-ordered via a balanced round-robin scheme so that the features are evenly allocated
        into 8 blocks (layers) of 10 features each. 

        For each layer l (1-indexed):
          - If l is odd:
              * Each qubit undergoes an Rx(2π s x) rotation followed by an Rz(2π s x) rotation.
              * A ring entanglement pattern is applied via CZ gates between adjacent qubits (cyclically).
          - If l is even:
              * The rotation order is reversed (Rz then Rx).
              * A star entanglement pattern is applied, entangling the central qubit (wire 0) with all others.

        After each layer (except the last one), a stitching operator is applied:
          * A CZ gate connecting the last qubit (wire 9) of the current layer to the first qubit (wire 0) of the next layer.

        Args:
            x (np.ndarray): Input data array of shape (80,).

        Raises:
            ValueError: If the input dimension does not match the expected dimension.
        """
        if x.shape[0] != self.expected_dim:
            raise ValueError(f"Input dimension mismatch: expected {self.expected_dim} features, but got {x.shape[0]}.")

        # Reorder the input using a balanced round-robin allocation.
        # Given x is sorted, we allocate features in a round-robin fashion across 8 blocks.
        # For example, block 0 takes x[0], x[8], x[16], ...; block 1 takes x[1], x[9], x[17], ... etc.
        x_reordered = np.concatenate([x[i:self.expected_dim:self.n_layers] for i in range(self.n_layers)])

        # Process each layer 
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            
            # Determine the rotation order and entanglement pattern based on layer parity (1-indexed)
            if (layer + 1) % 2 == 1:
                # Odd-numbered layer: rotation order Rx then Rz, with ring entanglement
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * self.s * x_reordered[start_idx + qubit]
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                
                # Ring entanglement: CZ gate between each qubit and its neighbor (cyclically)
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
            else:
                # Even-numbered layer: rotation order Rz then Rx, with star entanglement
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * self.s * x_reordered[start_idx + qubit]
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])
                
                # Star entanglement: entangle the central qubit (wire 0) with all other qubits
                for qubit in range(1, self.n_qubits):
                    qml.CZ(wires=[0, qubit])
            
            # Apply the stitching operator after each layer except the final one
            if layer < self.n_layers - 1:
                # Stitching operator: CZ gate between the last qubit (wire n_qubits-1) of the current layer and the first qubit (wire 0) of the next layer
                qml.CZ(wires=[self.n_qubits - 1, 0])
