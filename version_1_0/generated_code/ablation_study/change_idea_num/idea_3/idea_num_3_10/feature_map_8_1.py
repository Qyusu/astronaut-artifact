import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridGlobalRingStarWithTunablePhaseSensitivity(BaseFeatureMap):
    """
    Hybrid Global Ring-Star with Tunable Phase Sensitivity Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 fixed blocks (each with 10 features).
    Within each block, every feature is encoded onto a qubit via an R_y rotation with angle given by α * x,
    where α is a tunable, non-trainable scaling parameter (nominally 2π). Immediately following the rotation,
    a fixed, non-trainable diagonal phase gate D(φ) is applied (implemented as a PhaseShift gate with parameter φ,
    e.g. φ = π/4) to enrich the state with controlled phase modifications.

    After encoding, local ring entanglement is executed within each block using nearest-neighbor CZ gates in a cyclic
    topology to mix intra-block correlations. Global inter-block dependencies are captured via a two-step global
    entanglement process. First, a star configuration connects fixed representative qubits from each block to a
    common central hub (here, we map the representative of block b to wire (b mod n_qubits), which effectively
    assigns distinct representatives for blocks 0 through 7). Next, a global ring entanglement sequentially
    entangles these representatives in a closed loop. Finally, a lightweight post-global phase modulation layer
    (U_phase^post) is applied to fine-tune the overall phase landscape of the quantum state.

    The overall unitary is given by:
      |Φ(x)⟩ = U_phase^(post) · U_ring^(global) · U_star^(global) · [⊗_(b=0)^(7){ U_ring^(b) [ ⊗_(j=1)^(10) D(φ) R_y(α · x_(10b+j)) ] } ] |0⟩

    Args:
      n_qubits (int): Number of qubits in the simulator. Default is 10.
      n_blocks (int): Number of blocks to partition the 80-dimensional input. Default is 8.
      block_size (int): Number of features per block. Default is 10 (n_blocks * block_size must equal 80).
      alpha (float): Scaling factor for the R_y rotation angles. Nominally 2π. Default is 2π.
      phi (float): Phase shift angle for the fixed diagonal phase gate D(φ). Default is π/4.
      phi_post (float): Phase shift for the post-global phase modulation layer U_phase^(post). Default is π/8.

    Note:
      This implementation is designed for a 10-qubit simulator and assumes an 80-dimensional input vector.
    """
    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10, 
                 alpha: float = 2 * np.pi, phi: float = np.pi / 4, phi_post: float = np.pi / 8) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.total_features = self.n_blocks * self.block_size
        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must be 80, but got {self.total_features}.")
        self.alpha = alpha
        self.phi = phi
        self.phi_post = phi_post

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Global Ring-Star with Tunable Phase Sensitivity feature map.
        
        The input vector x (of shape (80,)) is partitioned into 8 blocks of 10 features each. For each block b:
          1. Each feature is encoded onto a qubit by applying an R_y rotation with angle = alpha * x_(10b+j)
             followed immediately by a PhaseShift gate with angle φ, for j = 0,...,9.
          2. A local ring entanglement is applied within the block by connecting qubits 0→1, 1→2, …, 8→9, and closing
             the ring by connecting qubit 9 back to qubit 0.
          3. A fixed representative for block b is selected by mapping the block index to a qubit via rep = (b mod n_qubits).
        After processing all blocks, global entanglement is performed in two stages:
          A. Star entanglement: The representative from block 0 is designated as the central hub and entangled with
             the representatives from blocks 1 to 7 via CZ gates.
          B. Ring entanglement: The representatives are then connected sequentially in a closed ring using CZ gates.
        Finally, a post-global phase modulation layer is applied by applying a PhaseShift gate with angle phi_post
        to each representative qubit.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to store the representative qubit for each block
        representatives = []
        
        # Process each fixed block sequentially
        for b in range(self.n_blocks):
            start_idx = b * self.block_size
            # Encode features within block b
            for j in range(self.block_size):
                feature_index = start_idx + j
                angle = self.alpha * x[feature_index]
                qml.RY(phi=angle, wires=j)
                qml.PhaseShift(phi=self.phi, wires=j)
            
            # Apply local ring entanglement within the block
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select fixed representative for block b
            # Map block b to a representative qubit using: rep = b mod n_qubits
            rep = b % self.n_qubits
            representatives.append(rep)
        
        # Global Star Entanglement: Use the representative from block 0 as the central hub
        central_hub = representatives[0]
        for rep in representatives[1:]:
            qml.CZ(wires=[central_hub, rep])
        
        # Global Ring Entanglement: Connect the representatives in a closed loop
        num_reps = len(representatives)
        for i in range(num_reps - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
        
        # Post-global Phase Modulation: Apply a PhaseShift to each representative to fine-tune the phase landscape
        for rep in representatives:
            qml.PhaseShift(phi=self.phi_post, wires=rep)
