import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UnifiedGlobalStarEntanglementWithFixedRepresentatives(BaseFeatureMap):
    """
    Unified Global Star Entanglement with Fixed Representatives Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 equal blocks (each of 10 features).
    Within each block, every feature is encoded via an R_y rotation with an angle scaled by 2π, ensuring
    a strictly linear, non-trainable encoding. After encoding, a local ring entanglement is applied via
    nearest-neighbor CZ gates arranged in a cyclic pattern to effectively mix intra-block correlations.

    For inter-block connectivity, a single global star entanglement layer is used. A fixed representative
    is selected from each block – ideally, the first qubit of the block. To simulate this on a 10-qubit
    simulator where registers are shared, we map the representative of block b to wire (b mod n_qubits).
    These representative qubits are then connected in a star configuration by designating the representative
    from the first block as the central hub and entangling it with all other representatives using CZ gates.

    The overall unitary is given by:

      |Φ(x)⟩ = U_{star}^{global} [ ⨂_{b=0}^{7} ( U_{ring}^{(b)} ⨂_{j=1}^{10} R_y(2π · x_{10b+j}) ) ] |0⟩

    where R_y(2π · x) encodes the feature data, U_{ring}^{(b)} implements local ring entanglement
    within each block, and U_{star}^{global} connects the fixed representatives in a star topology.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10, alpha: float = 2 * np.pi) -> None:
        """Initialize the Unified Global Star Entanglement with Fixed Representatives feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            n_blocks (int, optional): Number of blocks to partition the 80-dimensional input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10 (n_blocks * block_size must equal 80).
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
        """Construct the quantum circuit for the Unified Global Star Entanglement with Fixed Representatives feature map.
        
        The input vector x is assumed to have 80 features, partitioned into 8 blocks of 10 features each.
        For each block b:
          - Each feature is embedded onto a qubit via an R_y rotation with angle = alpha * x_{10b+j} (for j=0,...,9).
          - A local ring entanglement is applied using CZ gates connecting qubits 0→1, 1→2, …, 8→9, and with the last
            qubit connected back to the first (0).
        After processing all blocks, a fixed representative is selected from each block. Here, the representative
        for block b is mapped to wire (b mod n_qubits), which simulates choosing the first qubit of each block
        in a multiplexed 10-qubit device. A global star entanglement layer is then applied by choosing the
        representative from the first block as the central hub, and entangling it with all other representatives via CZ gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to collect the representative (fixed) for each block
        representatives = []
        
        # Process each block sequentially
        for b in range(self.n_blocks):
            # Embed features for block b on wires 0 to (block_size - 1)
            for j in range(self.block_size):
                feature_index = b * self.block_size + j
                angle = self.alpha * x[feature_index]
                qml.RY(phi=angle, wires=j)
            
            # Apply local ring entanglement within the block
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Fixed representative for block b: ideally the first qubit; here we map it to wire (b mod n_qubits)
            rep = b % self.n_qubits
            representatives.append(rep)
        
        # Global star entanglement: use the representative from the first block as the central hub
        central_hub = representatives[0]
        for rep in representatives[1:]:
            qml.CZ(wires=[central_hub, rep])
