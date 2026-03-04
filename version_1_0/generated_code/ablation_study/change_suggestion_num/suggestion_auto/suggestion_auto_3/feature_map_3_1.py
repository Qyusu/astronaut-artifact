import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hierarchical Interleaved Covariance-Weighted Map Feature Map.

    This feature map first applies a fixed Hadamard transformation on all qubits to prepare a
    uniform global state. The circuit is organized in L layers (default L=3). In each layer,
    each qubit encodes a subset of the 80-dimensional PCA-reduced input using a rotation block.
    The rotation block applies rotations in an alternating order: for even-numbered layers the order
    is {RX, RY, RZ} and for odd-numbered layers it is {RZ, RY, RX}. The rotation angles are linearly
    scaled by the input features using predetermined factors (pi/4 for RX, pi for RY, and pi/2 for RZ).
    Overlapping feature windows are chosen in a hierarchical manner, with a slight shift in odd layers to
    mimic covariance-weighted grouping. After the local rotations, a partial entanglement layer is applied
    via CZ gates connecting nearest-neighbor qubits and an extra tie between the first and last qubits.
    This architecture blends local and global correlations while maintaining a shallow circuit depth for NISQ devices.
    """

    def __init__(self, n_qubits: int, reps: int = 3, window_size: int = 16) -> None:
        """Initialize the Hierarchical Interleaved Covariance-Weighted Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            reps (int, optional): Number of layers in the circuit. Default is 3.
            window_size (int, optional): The number of features each qubit uses in its rotation block. Default is 16.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size

        # The input data is assumed to be 80-dimensional (PCA-reduced)
        self.feature_dim: int = 80

        # Calculate a base stride for feature window assignment.
        if self.n_qubits > 1:
            self.stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            self.stride = 0

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Hierarchical Interleaved Covariance-Weighted Map feature map.

        The encoding begins with a fixed Hadamard transformation on every qubit. Then, for each of L layers, each qubit
        applies a rotation block on an overlapping window of input features. The order of rotations alternates between
        layers: even layers use the order {RX, RY, RZ} and odd layers use {RZ, RY, RX}. The rotation angles are scaled
        by fixed factors: RX by (pi/4)*x, RY by pi*x, and RZ by (pi/2)*x. After the rotations, a partial entanglement
        layer is applied using CZ gates between nearest-neighbor qubits and an extra CZ connecting the first and last qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Fixed scaling factors for the rotations
        factor_rx = np.pi / 4
        factor_ry = np.pi
        factor_rz = np.pi / 2

        # Pre-transformation: apply a Hadamard gate on all qubits
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Apply L layers of rotation blocks and partial entanglement
        for layer in range(self.reps):
            # Determine rotation order based on layer parity
            if layer % 2 == 0:
                rotation_order = ['rx', 'ry', 'rz']
            else:
                rotation_order = ['rz', 'ry', 'rx']

            # For each qubit, determine its overlapping feature window for this layer
            for qubit in range(self.n_qubits):
                # Compute window indices; alternate window positions across layers to mimic covariance weighting
                if layer % 2 == 0:
                    start = qubit * self.stride
                else:
                    # Shift the window by half the window_size if possible, using min to avoid overflow
                    start = min(qubit * self.stride + self.window_size // 2, self.feature_dim - self.window_size)
                end = start + self.window_size
                
                # Apply the rotation block for this qubit using features from index start to end
                for idx in range(start, min(end, self.feature_dim)):
                    angle = x[idx]
                    # Execute rotations in the specified order
                    if rotation_order == ['rx', 'ry', 'rz']:
                        qml.RX(phi=factor_rx * angle, wires=[qubit])
                        qml.RY(phi=factor_ry * angle, wires=[qubit])
                        qml.RZ(phi=factor_rz * angle, wires=[qubit])
                    else:  # rotation_order == ['rz', 'ry', 'rx']
                        qml.RZ(phi=factor_rz * angle, wires=[qubit])
                        qml.RY(phi=factor_ry * angle, wires=[qubit])
                        qml.RX(phi=factor_rx * angle, wires=[qubit])

            # Partial entanglement layer: connect nearest-neighbor qubits
            for i in range(self.n_qubits - 1):
                qml.CZ(wires=[i, i + 1])
            
            # Additional entanglement: connect the first and last qubits to introduce a global link
            if self.n_qubits > 2:
                qml.CZ(wires=[0, self.n_qubits - 1])
