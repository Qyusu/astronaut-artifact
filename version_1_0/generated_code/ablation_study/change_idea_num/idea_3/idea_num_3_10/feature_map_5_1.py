import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FixedBlocksWithDualGlobalRingEntanglement(BaseFeatureMap):
    """
    Fixed Blocks with Dual Global Ring Entanglement Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 fixed blocks of 10 features each.
    Within each block, every feature is embedded onto a qubit via an R_y rotation with an angle
    given by α·x, where α is nominally 2π but can be adaptively tuned based on pre-characterization
    of the quantum hardware. After encoding, a local ring entanglement layer is applied using nearest-
    neighbor CZ gates to mix intra-block correlations in a strictly linear, non-trainable fashion.

    For global connectivity, a fixed representative is selected for each block. In a physical device with
    separate registers, this would correspond to the first qubit in each block; here, since the circuit is
    executed on a 10-qubit simulator, we map the representative of block b to wire (b mod n_qubits).
    These 8 representative qubits form an effective 8-qubit subsystem that is processed through two sequential
    stages of global ring entanglement:
      1. The first global ring entanglement stage establishes primary inter-block correlations by
         connecting the representative qubits in a ring.
      2. The second stage applies additional CZ gates augmented with configurable phase correction gates
         (via PhaseShift operations) to counteract systematic phase errors and reinforce long-range integration.

    The overall unitary is given by:

      |Φ(x)⟩ = U_{ring}^{global,2}(Φ_corr) · U_{ring}^{global,1} · ⨂_{b=0}^{7} [ U_{ring}^{(b)} · ⨂_{j=1}^{10} R_y(α·x_{10b+j}) ] |0⟩,

    where α ≈ 2π (adaptively tuned) and U_{ring}^{global,2}(Φ_corr) incorporates the phase
    correction via configurable phase correction gates.

    Note:
      - Although the design is independent of the number of qubits, this implementation is configured
        for a 10-qubit simulator by default.
      - The input vector is assumed to be 80-dimensional (8 blocks of 10 features each).
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10, alpha: float = 2 * np.pi, phi_corr: float = 0.0) -> None:
        """Initialize the Fixed Blocks with Dual Global Ring Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the register. Default is 10.
            n_blocks (int, optional): Number of fixed blocks to partition the input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10.
                                          (n_blocks * block_size must equal the total number of input features, e.g., 80.)
            alpha (float, optional): Scaling factor for the R_y rotation angles. Nominally 2π. Default is 2π.
            phi_corr (float, optional): Configurable phase correction parameter for the second global ring entanglement stage.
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
        """Construct the quantum circuit for the Fixed Blocks with Dual Global Ring Entanglement feature map.
        
        The 80-dimensional input vector x is partitioned into 8 blocks of 10 features each. For each block b:
          1. Each feature is embedded via an R_y rotation with angle = α·x_{10b+j} on the corresponding qubit.
          2. A local ring entanglement is applied on the 10 qubits using nearest-neighbor CZ gates,
             with a closing gate connecting the last qubit back to the first.
        After all blocks are processed, a global subsystem is formed by selecting a fixed representative for each block,
        mapped as (b mod n_qubits). Two sequential global ring entanglement stages are then applied:
          - Stage 1: A standard global ring entanglement connecting the representatives in a ring.
          - Stage 2: A second global ring entanglement where, before each CZ gate, a PhaseShift gate with angle phi_corr
                     is applied for phase correction.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")

        # List to store the representative qubit (wire index) for each block
        representatives = []

        # Process each fixed block sequentially
        for b in range(self.n_blocks):
            # For current block b, embed its 10 features using R_y rotations
            for j in range(self.block_size):
                feature_index = b * self.block_size + j
                angle = self.alpha * x[feature_index]
                qml.RY(phi=angle, wires=j)

            # Apply local ring entanglement within the block
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            # Close the ring by connecting the last qubit back to the first
            qml.CZ(wires=[self.block_size - 1, 0])

            # Select a fixed representative for this block.
            # Ideally, this would be the first qubit of the block, but to map into the 10-qubit register,
            # we choose representative = (b mod n_qubits).
            rep = b % self.n_qubits
            representatives.append(rep)

        # Global Ring Entanglement Stage 1: Standard global ring entanglement on the representatives
        num_reps = len(representatives)
        for i in range(num_reps - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        # Close the global ring by connecting the last representative back to the first
        qml.CZ(wires=[representatives[-1], representatives[0]])

        # Global Ring Entanglement Stage 2: Enhanced with configurable phase correction gates
        for i in range(num_reps - 1):
            # Apply phase correction on the second qubit of the pair
            qml.PhaseShift(phi=self.phi_corr, wires=representatives[i + 1])
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        # Close the second global ring with phase correction
        qml.PhaseShift(phi=self.phi_corr, wires=representatives[0])
        qml.CZ(wires=[representatives[-1], representatives[0]])
