import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class OverlappingReuploadingGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Overlapping Reuploading with Global Entanglement Feature Map.

    This feature map embeds an 80-dimensional PCA-reduced MNIST data vector into a 10-qubit circuit using
    overlapping block partitioning and a global entanglement layer.

    The input vector is segmented into overlapping blocks using a sliding window of fixed length equal to the
    number of qubits (default 10) and a stride (default 5), resulting in 15 blocks (layers).
    For each block (layer):
      - If the layer is odd (1-indexed odd, corresponding to 0-index even layers):
            * Each qubit is rotated with Rx(2πx) followed by Rz(2πx) using the corresponding feature value
              from the block.
            * A ring entanglement pattern is applied, by sequentially applying CZ gates between adjacent qubits
              in a cyclic pattern.
      - If the layer is even (1-indexed even, corresponding to 0-index odd layers):
            * Each qubit is rotated with Rz(2πx) followed by Rx(2πx) using the corresponding feature value.
            * A star entanglement pattern is applied, where a designated central qubit (wire 0) is entangled with all
              other qubits via CZ gates.

    After processing all layers, a global entanglement layer is applied, where a CZ gate is applied between every
    distinct pair of qubits, thus fusing inter-block correlations.

    The overall circuit is given by:
      |Φ(x)⟩ = U_global [∏_(l=1)^(15) U_l] |0⟩^(⊗10),
    where U_l is defined as above and U_global applies CZ gates between every pair of qubits.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 15, stride: int = 5, scale: float = 2 * np.pi, window_length: int = None) -> None:
        """Initialize the Overlapping Reuploading with Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of overlapping layers (blocks). Default is 15.
            stride (int): Stride for the sliding window to form overlapping blocks. Default is 5.
            scale (float): Scaling factor for the rotation angles. Rotation angles are computed as scale * feature.
                           Default is 2π.
            window_length (int): Length of each sliding window (block). If None, it is set to n_qubits. 
                                 Default is None, which implies window_length = n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.stride: int = stride
        self.scale: float = scale
        self.window_length: int = window_length if window_length is not None else n_qubits

        # Expected input dimension based on sliding window partitioning:
        # expected_dim = stride * (n_layers - 1) + window_length
        self.expected_dim: int = self.stride * (self.n_layers - 1) + self.window_length

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the overlapping reuploading with global entanglement feature map.

        The input vector x is expected to have a length equal to stride*(n_layers-1) + window_length.
        For default parameters (n_qubits=10, n_layers=15, stride=5, window_length=10), the expected input dimension
        is 5*(15-1) + 10 = 80.

        For each overlapping block (layer):
          - Determine the block of 10 features using a sliding window with the specified stride.
          - For odd layers (1-indexed odd, i.e. when (layer_index+1) is odd), apply Rx then Rz rotations on each qubit,
            followed by a ring entanglement pattern (CZ between qubit i and (i+1) mod n_qubits).
          - For even layers, apply Rz then Rx rotations on each qubit, followed by a star entanglement pattern (CZ between
            qubit 0 and every other qubit).

        After all layers, a global entanglement layer is applied by performing CZ gates between every pair of qubits.

        Args:
            x (np.ndarray): Input data array of shape (expected_dim,). 

        Raises:
            ValueError: If the dimension of x does not match the expected input dimension.
        """
        if x.shape[0] != self.expected_dim:
            raise ValueError(f"Input dimension mismatch: expected {self.expected_dim} features, but got {x.shape[0]}.")

        # Process each overlapping block (layer)
        for layer in range(self.n_layers):
            # Compute the starting index for the current block using a sliding window
            start_idx = self.stride * layer

            # For each qubit in the block, extract the corresponding feature and compute the rotation angle
            # Note: The block consists of self.window_length features (expected to be equal to n_qubits)
            if (layer + 1) % 2 == 1:
                # Odd layer (1-indexed): Use rotation order Rx then Rz
                for qubit in range(self.n_qubits):
                    angle = self.scale * x[start_idx + qubit]
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                
                # Apply ring entanglement: CZ gates between adjacent qubits (cyclic)
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
            else:
                # Even layer: Use rotation order Rz then Rx
                for qubit in range(self.n_qubits):
                    angle = self.scale * x[start_idx + qubit]
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])
                
                # Apply star entanglement: Central qubit (wire 0) entangled with all other qubits
                for qubit in range(1, self.n_qubits):
                    qml.CZ(wires=[0, qubit])

        # After processing all overlapping blocks, apply the global entanglement
        # Global entanglement: CZ gate between every distinct pair of qubits
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
