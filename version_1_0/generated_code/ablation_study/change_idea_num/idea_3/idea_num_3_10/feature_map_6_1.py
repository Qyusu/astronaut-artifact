import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UnifiedGlobalRingEntanglementWithFixedRepresentatives(BaseFeatureMap):
    """
    Unified Global Ring Entanglement with Fixed Representatives Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 equal blocks of 10 features each.
    Within each block, every feature is encoded via an R_y rotation with an angle of 2π times the normalized
    input value, ensuring a strictly linear, non-trainable encoding. After the rotations, a local entanglement
    circuit is applied using nearest-neighbor CZ gates arranged in a ring topology to mix intra-block correlations.

    To capture long-range (inter-block) dependencies, a fixed global entanglement layer connects the representatives
    from each block. In an ideal setting with dedicated registers, the representative would be the first qubit in
    each block. To simulate this on a 10-qubit device, we map the representative for block b to wire (b mod n_qubits),
    thereby ensuring that the representatives from blocks 0 to 7 reside on distinct wires when possible.

    The overall unitary is given by:

      |Φ(x)⟩ = U_ring^global [ ⨂_{b=0}^{7} ( U_ring^(b) ⨂_{j=1}^{10} R_y(2π·x_{10b+j}) ) ] |0⟩

    Note:
      - This implementation assumes the input vector has 80 features (8 blocks of 10 features each) and is
        executed on a 10-qubit simulator by default.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10, alpha: float = 2 * np.pi) -> None:
        """Initialize the Unified Global Ring Entanglement with Fixed Representatives feature map.

        Args:
            n_qubits (int, optional): Number of qubits available in the register. Default is 10.
            n_blocks (int, optional): Number of fixed blocks to partition the input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10. (n_blocks * block_size must equal 80.)
            alpha (float, optional): Scaling factor for the R_y rotation angles. Nominally 2π. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.total_features = self.n_blocks * self.block_size
        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must be 80, but got {self.total_features}.")
        self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Unified Global Ring Entanglement with Fixed Representatives feature map.
        
        The input vector x is assumed to have 80 features. It is partitioned into 8 blocks of 10 features each.
        For each block b:
          - Every feature is encoded by applying an R_y rotation with angle = alpha * x_{10b+j} on qubits j = 0,...,9.
          - A local ring entanglement is applied using CZ gates between neighboring qubits (with a closing gate to complete the ring).
        After processing each block, a fixed representative is selected for each block. Here, the representative for block b
        is mapped to wire (b mod n_qubits). A global ring entanglement is then applied connecting these representatives in a closed loop.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to hold representatives from each block
        representatives = []
        
        # Process each block sequentially
        for b in range(self.n_blocks):
            # For block b, embed its 10 features on wires 0 to block_size-1
            for j in range(self.block_size):
                feature_index = b * self.block_size + j
                angle = self.alpha * x[feature_index]
                qml.RY(phi=angle, wires=j)
            
            # Apply local ring entanglement within the block
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select fixed representative for block b
            # Ideally, this is the first qubit of the block, but to ensure distinct representatives on a 10-qubit
            # simulator, we map it to wire (b mod n_qubits).
            rep = b % self.n_qubits
            representatives.append(rep)
        
        # Apply global ring entanglement on the representatives
        num_reps = len(representatives)
        for i in range(num_reps - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
