import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CascadingOverlapWithBlockAndBridgeEntanglementFeatureMap(BaseFeatureMap):
    """Cascading Overlap with Block-and-Bridge Entanglement Feature Map class.

    This feature map first divides an 80-dimensional input into overlapping groups using a sliding window
    approach. Each group is normalized by its size and then encoded on a qubit via a fixed sequence of three
    rotation gates (RX, RY, RZ), with rotation angles computed as predetermined linear functions of the
    normalized group features.

    In each layer, the entanglement is applied in two cascaded stages:
      1. Block entanglement: Qubits are partitioned into two blocks (e.g., qubits [0-4] and [5-9]). Within each block,
         all-to-all CNOT gates are applied to capture strong local interactions.
      2. Bridge entanglement: Representative qubits (one per block) are connected in a ring topology using CNOT gates
         to consolidate global correlations.

    The rotation angle for qubit q in layer l along axis α ∈ {x, y, z} is computed as:
        θ^(l)_(q,α) = b^(l)_(q,α) · (1/|G̃_q|) · Σ_(i ∈ G̃_q) x_i,
    where G̃_q denotes the overlapping feature group for qubit q. The default overlapping configuration uses a window
    size (k) with a stride of k/2 (i.e. 8 and 4 by default), though these parameters can be adjusted.

    Attributes:
        n_qubits (int): Number of qubits; default is 10.
        layers (int): Number of layers in the feature map.
        window_size (int): Number of features per overlapping group; default is 8.
        stride (int): Stride for the sliding window; default is window_size//2 (i.e. 4 for window_size=8).
        weight_x (np.ndarray): Fixed coefficients for RX rotations with shape (layers, n_qubits).
        weight_y (np.ndarray): Fixed coefficients for RY rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for RZ rotations with shape (layers, n_qubits).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2, window_size: int = 8, stride: int = None,
                 weight_x: np.ndarray = None, weight_y: np.ndarray = None, weight_z: np.ndarray = None) -> None:
        """Initialize the Cascading Overlap with Block-and-Bridge Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers in the feature map. Defaults to 2.
            window_size (int, optional): Number of features in each overlapping group. Defaults to 8.
            stride (int, optional): Stride for the sliding window. Defaults to window_size//2 if not provided.
            weight_x (np.ndarray, optional): Coefficients for RX rotations. Must have shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_y (np.ndarray, optional): Coefficients for RY rotations. Must have shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Coefficients for RZ rotations. Must have shape (layers, n_qubits).
                                             Defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.window_size: int = window_size

        # Set stride: default to window_size//2 if not provided
        if stride is None:
            self.stride: int = window_size // 2
        else:
            self.stride = stride

        # Verify that the sliding window fits within the 80-dimensional input for the highest-indexed qubit.
        # For qubit q, the window spans indices [q * stride, q * stride + window_size).
        if (self.n_qubits - 1) * self.stride + self.window_size > 80:
            raise ValueError("The combination of n_qubits, window_size, and stride does not fit within 80 input features.")

        # Set default rotation coefficients if not provided
        if weight_x is None:
            self.weight_x: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            if weight_x.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_x must have shape (layers, n_qubits)")
            self.weight_x = weight_x

        if weight_y is None:
            self.weight_y: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            if weight_y.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_y must have shape (layers, n_qubits)")
            self.weight_y = weight_y

        if weight_z is None:
            self.weight_z: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            if weight_z.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_z must have shape (layers, n_qubits)")
            self.weight_z = weight_z

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Cascading Overlap with Block-and-Bridge Entanglement Feature Map.
        
        The circuit is constructed layer by layer. In each layer:
          1. For each qubit, an overlapping group of features is extracted using a sliding window with the specified
             window_size and stride. The aggregated sum of the group is normalized by dividing by window_size.
          2. Three rotations (RX, RY, RZ) are applied on each qubit with angles computed as:
                 θ^(l)_(q,α) = weight_α[l, q] * (1/window_size) * Σ_(i ∈ group) x_i,   α ∈ {x, y, z}.
          3. Block entanglement is applied within two blocks (first 5 qubits and last 5 qubits) using an all-to-all
             CNOT configuration.
          4. Bridge entanglement is then applied between representative qubits of each block (first qubit of each block)
             using a ring-based CNOT connection.
        
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        # Normalization factor to stabilize rotation angles
        norm_factor: float = 1.0 / self.window_size

        for layer in range(self.layers):
            # Local encoding: apply RX, RY, and RZ rotations on each qubit based on its overlapping feature group
            for qubit in range(self.n_qubits):
                start_index: int = qubit * self.stride
                end_index: int = start_index + self.window_size
                group = x[start_index:end_index]
                group_sum: float = float(np.sum(group))
                avg_sum: float = group_sum * norm_factor

                # Compute rotation angles for each axis using fixed coefficients
                theta_x: float = float(self.weight_x[layer, qubit] * avg_sum)
                theta_y: float = float(self.weight_y[layer, qubit] * avg_sum)
                theta_z: float = float(self.weight_z[layer, qubit] * avg_sum)

                # Apply rotations: order RX, then RY, then RZ
                qml.RX(phi=theta_x, wires=[qubit])
                qml.RY(phi=theta_y, wires=[qubit])
                qml.RZ(phi=theta_z, wires=[qubit])

            # Entanglement stage 1: Block entanglement within blocks via all-to-all CNOTs
            # Define two blocks: first block (qubits 0 to (n_qubits//2 - 1)) and second block (qubits n_qubits//2 to n_qubits-1)
            block_size: int = self.n_qubits // 2
            block1 = list(range(0, block_size))
            block2 = list(range(block_size, self.n_qubits))
            for block in [block1, block2]:
                for i in range(len(block)):
                    for j in range(i + 1, len(block)):
                        qml.CNOT(wires=[block[i], block[j]])

            # Entanglement stage 2: Bridge entanglement between blocks using ring-based connectivity
            # Select representative qubits from each block (here, the first qubit of each block)
            representatives = [block1[0], block2[0]]
            for idx in range(len(representatives)):
                next_idx = (idx + 1) % len(representatives)
                qml.CNOT(wires=[representatives[idx], representatives[next_idx]])

            # End of layer; data is reuploaded in the next layer if any

        # Note: Hardware-aware optimizations such as optimized CNOT scheduling can be incorporated based on the
        # specifics of the target quantum device, but are not explicitly implemented here.
