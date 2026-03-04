import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FixedSizeBlockWithGlobalStarEntanglement(BaseFeatureMap):
    """
    Fixed-Size Block with Global Star Entanglement Feature Map.

    This feature map divides an 80-dimensional input vector into 8 fixed blocks, each containing 10 features.
    Within each block, every feature is encoded onto a qubit via an R_y rotation with an angle scaled by 2π,
    ensuring a strictly linear, non-trainable encoding. Following the individual encodings, a local ring entanglement
    is applied using nearest-neighbor controlled-Z (CZ) gates in a cyclic pattern to mix intra-block feature information.
    For global connectivity, a simple star entanglement layer is executed. In this layer, a predetermined representative
    qubit from each block is connected to a central hub qubit via CZ gates. In this implementation, the representative
    qubit for block b is chosen as (b mod n_qubits), which for a 10-qubit register yields distinct representatives
    for the first 8 blocks. The overall circuit is given by:

        |Φ(x)⟩ = U_star [ ⨂_{b=1}^{8} ( U_ring^(b) [ ⨂_{j=1}^{10} R_y(2π·x_{(b-1)*10+j}) ] ) ] |0⟩

    Note:
      - Although the design is independent of the number of qubits, this implementation is configured for a 10-qubit
        simulator by default.
      - The input vector is assumed to be 80-dimensional (8 blocks of 10 features each).
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10) -> None:
        """Initialize the Fixed-Size Block with Global Star Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the register. Default is 10.
            n_blocks (int, optional): Number of fixed blocks to partition the input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10.
                                          (n_blocks * block_size must equal the total number of input features, e.g., 80.)
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.total_features = self.n_blocks * self.block_size
        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must be 80, but got {self.total_features}.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Fixed-Size Block with Global Star Entanglement feature map.
        
        The input vector x is expected to have 80 features. It is partitioned into 8 blocks of 10 features each.
        For each block:
          1. Each feature is embedded via an R_y rotation with angle = 2π * x_{(b*10+j)} on a corresponding qubit.
          2. Local ring entanglement is applied on the 10 qubits using nearest-neighbor CZ gates, with a closing gate
             connecting the last qubit back to the first.
        After all blocks are processed, a global star entanglement layer connects the representative qubits from each block.
        Here, the representative for block b is selected as (b mod n_qubits), and the central hub is taken to be the
        representative from the first block.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to store the representative qubit (wire index) for each block
        representatives = []
        
        # Process each block sequentially
        for b in range(self.n_blocks):
            # Embed features of block b using R_y rotations on each qubit (wires 0 to 9)
            for j in range(self.block_size):
                feature_index = b * self.block_size + j
                angle = 2.0 * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=j)
            
            # Apply local ring entanglement within the block
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select a representative qubit for this block.
            # Here we choose the representative as (b mod n_qubits) to distribute selections across the 10 qubits.
            rep = b % self.n_qubits
            representatives.append(rep)
        
        # Apply global star entanglement by connecting the representative qubits in a star configuration.
        # Use the representative from the first block as the central hub.
        central_hub = representatives[0]
        for rep in representatives[1:]:
            qml.CZ(wires=[central_hub, rep])
