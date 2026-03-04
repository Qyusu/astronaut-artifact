import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicGlobalRepresentativesWithUnifiedGlobalRingEntanglement(BaseFeatureMap):
    """
    Cyclic Global Representatives with Unified Global Ring Entanglement Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 equal blocks (each with 10 features).
    Within each block, every feature is embedded via an R_y rotation with an angle of 2π times the normalized
    input value, ensuring a strictly linear, non-trainable encoding. Local mixing within each block is achieved
    via a ring entanglement implemented using nearest-neighbor CZ gates.

    To capture long-range correlations between the blocks, a cyclic representative selection strategy is used:
      for each block b, the representative qubit is defined as ((b mod n_qubits) + 1). For 8 blocks on a 10-qubit
      simulator, this yields representatives corresponding to wires 1, 2, ..., 8.

    These representative qubits are then connected in a unified global ring entanglement layer, implemented by
    applying CZ gates between consecutive representative qubits and finally closing the loop.

    Overall, the unitary implemented is:
      |Φ(x)⟩ = U_ring^global [ ⨂_{b=0}^{7} ( U_ring^(b) ⨂_{j=1}^{10} R_y(2π·x_{10b+j}) ) ]_{cyclic} |0⟩
    where the cyclic selection of representatives is given by rep(b) = ((b mod n_qubits) + 1).

    Note:
      - This implementation is configured for a 10-qubit simulator.
      - The input vector is assumed to have 80 features, organized as 8 blocks of 10 features each.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10, alpha: float = 2 * np.pi) -> None:
        """Initialize the Cyclic Global Representatives with Unified Global Ring Entanglement feature map.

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
        self.total_features = n_blocks * block_size
        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must be 80, but got {self.total_features}.")
        self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Global Representatives with Unified Global Ring Entanglement feature map.
        
        The 80-dimensional input vector x is partitioned into 8 blocks of 10 features each. For each block b:
          - Each feature is embedded by applying an R_y rotation with angle = alpha * x_{10b+j} on qubit j (j = 0,...,9).
          - A local ring entanglement is applied within the block using CZ gates connecting qubits 0 to 9 in a cyclic manner.
        After processing all blocks, a representative qubit is selected from each block using the cyclic rule:
          rep(b) = ((b mod n_qubits) + 1).
        Finally, a global ring entanglement is applied on the set of representative qubits by connecting them in a closed loop.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to collect representatives from each block
        representatives = []
        
        # Process each block
        for b in range(self.n_blocks):
            # Embed the features of block b on wires 0 to (block_size - 1)
            for j in range(self.block_size):
                idx = b * self.block_size + j
                angle = self.alpha * x[idx]
                qml.RY(phi=angle, wires=j)
            
            # Apply local ring entanglement within the block
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Cyclic representative selection: rep(b) = ((b mod n_qubits) + 1)
            rep = ((b % self.n_qubits) + 1)
            representatives.append(rep)
        
        # Apply unified global ring entanglement on the representatives
        num_reps = len(representatives)
        for i in range(num_reps - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
