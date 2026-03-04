import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedGlobalEntanglementWithDualAxisEncoding(BaseFeatureMap):
    """
    Interleaved Global Entanglement with Dual-Axis Encoding Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 disjoint blocks, each containing 10 features.
    In each block, every feature is encoded onto a qubit via a sequential application of gates:
      1. An R_y rotation with angle = α * x, where α is a tunable scaling factor determined via classical calibration.
      2. An R_z rotation with angle = β * x, where β is another fixed scaling factor.
      3. A fixed diagonal phase gate D(φ) (implemented as a PhaseShift gate with angle φ) is applied to enrich the encoding.
    These operations constitute a dual-axis encoding that preserves linearity in the feature map.

    Following encoding, local ring entanglement is applied within each block using nearest-neighbor CZ gates in a cyclic
    topology (i.e. connecting qubits 0 → 1, 1 → 2, …, 8 → 9, and finally qubit 9 → 0), which mixes intra-block
    correlations effectively.

    For global connectivity, a two-step interleaved strategy is employed:
      - A star entanglement layer aggregates the block-level information by connecting the fixed representative qubit
        from each block to a central hub (the representative of block 0).
      - A ring entanglement layer sequentially connects these representative qubits in a closed loop, further
        reinforcing inter-block interactions.

    The representative qubit for each block is selected by mapping the block index b to wire (b mod n_qubits),
    which for a 10-qubit simulator yields distinct representatives for blocks 0 through 7.

    Overall, the implemented unitary is:
      |Φ(x)⟩ = U_ring^(global) · U_star^(global) · [ ⨂₍b=0₎⁷ ( U_ring^(b) · ⨂₍j=0₎⁹ ( D(φ) R_z(β·x₍₁₀b₊ⱼ₎) R_y(α·x₍₁₀b₊ⱼ₎) ) ) ] |0⟩
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10,
                 alpha: float = 2 * np.pi, beta: float = np.pi / 2, phi: float = np.pi / 4) -> None:
        """Initialize the Interleaved Global Entanglement with Dual-Axis Encoding feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            n_blocks (int, optional): Number of disjoint blocks. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10 (n_blocks * block_size must equal 80).
            alpha (float, optional): Scaling factor for the R_y rotations. Typically set to 2π. Default is 2π.
            beta (float, optional): Scaling factor for the R_z rotations. Default is π/2.
            phi (float, optional): Phase shift angle for the diagonal phase gate D(φ). Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.total_features = n_blocks * block_size
        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must equal 80, but got {self.total_features}.")
        self.alpha = alpha
        self.beta = beta
        self.phi = phi

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Global Entanglement with Dual-Axis Encoding feature map.

        The input vector x is assumed to have 80 features, partitioned into 8 disjoint blocks of 10 features each.
        For each block b (with 0 ≤ b ≤ 7):
          - For each feature j (0 ≤ j ≤ 9) in the block, the following operations are applied on qubit j:
              R_y(α * x[10b + j]) → R_z(β * x[10b + j]) → PhaseShift(φ).
          - A local ring entanglement is effected by applying CZ gates between adjacent qubits (from wire 0 to 9, with the
            last qubit connected back to the first).
          - A fixed representative is selected for block b, defined as: rep = (b mod n_qubits).
        After processing all blocks, global inter-block entanglement is applied:
          1. Star Entanglement: The representative from block 0 is designated as the central hub and is entangled via CZ
             gates with the representatives of blocks 1 through 7.
          2. Ring Entanglement: The representative qubits are then connected sequentially in a closed loop using CZ gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        representatives = []
        
        # Process each block independently
        for b in range(self.n_blocks):
            start_idx = b * self.block_size
            # Encode block b on wires 0, ..., block_size-1
            for j in range(self.block_size):
                idx = start_idx + j
                qml.RY(phi=self.alpha * x[idx], wires=j)
                qml.RZ(phi=self.beta * x[idx], wires=j)
                qml.PhaseShift(phi=self.phi, wires=j)
            
            # Local ring entanglement for block b
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select fixed representative for block b
            rep = b % self.n_qubits
            representatives.append(rep)
        
        # Global Star Entanglement: Use the representative from block 0 as the central hub
        central_hub = representatives[0]
        for rep in representatives[1:]:
            qml.CZ(wires=[central_hub, rep])
        
        # Global Ring Entanglement: Connect the representatives in a closed loop
        for i in range(len(representatives) - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
