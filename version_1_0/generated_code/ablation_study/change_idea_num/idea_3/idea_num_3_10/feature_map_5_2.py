import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FixedBlocksWithGlobalStarAndSupplementalRingEntanglement(BaseFeatureMap):
    """
    Fixed Blocks with Global Star and Supplemental Ring Entanglement Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 fixed blocks, each containing 10 features.
    Within each block, data is encoded via R_y rotations with angles set to α * x, where the scaling factor α is
    nominally 2π but can be adaptively tuned based on hardware pre-characterization. A local ring entanglement layer
    (using nearest-neighbor CZ gates in a cyclic pattern) mixes the features within each block.

    For capturing inter-block correlations, a fixed representative is chosen from each block. While the design
    conceptually selects the fifth qubit in each block, to obtain distinct representatives when using a 10-qubit
    simulator, the representative for block b is defined as (4 + b) mod n_qubits. These 8 representatives are then
    connected in two stages: 
      (1) A global star entanglement layer, where the representative from the first block is taken as the central
          hub and entangled with all other representatives via CZ gates.
      (2) A supplemental global ring entanglement layer among the representatives is applied, with configurable
          phase correction (via PhaseShift gates) to counter systematic phase errors.

    The overall unitary is given by:
      |Φ(x)⟩ = U_{ring}^{suppl}(Φ_corr) · U_{star}^{global} · ⨂_{b=0}^{7} [ U_{ring}^{(b)} · ⨂_{j=1}^{10} R_y(α · x_{10b+j}) ] |0⟩,
    where α ≈ 2π (adaptively tuned) and Φ_corr is the phase correction parameter.

    Note:
      - This implementation is configured for a 10-qubit simulator by default.
      - The input vector is assumed to be 80-dimensional (8 blocks of 10 features each).
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10, alpha: float = 2 * np.pi, phi_corr: float = 0.0) -> None:
        """Initialize the Fixed Blocks with Global Star and Supplemental Ring Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the register. Default is 10.
            n_blocks (int, optional): Number of fixed blocks to partition the input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10. (n_blocks * block_size must equal 80.)
            alpha (float, optional): Scaling factor for the R_y rotation angles. Nominally 2π. Default is 2π.
            phi_corr (float, optional): Phase correction parameter for the supplemental global ring entanglement stage.
                                          Default is 0.0 (no phase correction).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.total_features = self.n_blocks * self.block_size
        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must be 80, but got {self.total_features}.")
        self.alpha = alpha
        self.phi_corr = phi_corr

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Fixed Blocks with Global Star and Supplemental Ring Entanglement feature map.
        
        The 80-dimensional input vector x is partitioned into 8 blocks of 10 features each. For each block b:
          1. Each feature is embedded via an R_y rotation with angle = alpha * x_{10b+j} on the corresponding qubit (wires 0 to 9).
          2. A local ring entanglement is applied on the 10 qubits via CZ gates connecting qubit j to j+1, with a closing CZ
             between qubit 9 and qubit 0.
        After processing all blocks, global inter-block entanglement is applied in two stages:
          - Global Star Entanglement: The representatives from each block are selected. To obtain distinct representatives,
            the representative for block b is chosen as (4 + b) mod n_qubits. The representative from the first block is taken
            as the central hub and connected via CZ gates to all other representatives.
          - Supplemental Global Ring Entanglement: The representatives are then connected in a ring. Before each CZ gate in
            this ring, a PhaseShift gate with angle phi_corr is applied for phase correction.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to store the representative qubit for each block
        representatives = []
        
        # Process each of the 8 blocks sequentially (layers)
        for b in range(self.n_blocks):
            # For block b, embed its 10 features on wires 0 to (block_size-1)
            for j in range(self.block_size):
                feature_index = b * self.block_size + j
                angle = self.alpha * x[feature_index]
                qml.RY(phi=angle, wires=j)
            
            # Apply local ring entanglement within the block
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            # Close the ring by connecting the last qubit back to the first
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select the representative for block b.
            # For distinct representatives on a 10-qubit simulator, choose (4 + b) mod n_qubits.
            rep = (4 + b) % self.n_qubits
            representatives.append(rep)
        
        # Global Star Entanglement: Connect all representatives to a central hub (using the first block's representative)
        central_hub = representatives[0]
        for rep in representatives[1:]:
            qml.CZ(wires=[central_hub, rep])
        
        # Supplemental Global Ring Entanglement with phase correction:
        num_reps = len(representatives)
        for i in range(num_reps - 1):
            qml.PhaseShift(phi=self.phi_corr, wires=representatives[i + 1])
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        # Close the global ring
        qml.PhaseShift(phi=self.phi_corr, wires=representatives[0])
        qml.CZ(wires=[representatives[-1], representatives[0]])
