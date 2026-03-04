import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualGlobalHybridConnectivityWithIntegratedPhaseAdjustment(BaseFeatureMap):
    """
    Dual Global Hybrid Connectivity with Integrated Phase Adjustment Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 fixed blocks (each with 10 features).
    In each block, every feature is encoded onto a qubit via an R_y rotation with an angle computed as
    α * x, where α is a tunable, non-trainable scaling parameter determined by external calibration.
    Immediately after the rotation, a fixed diagonal phase gate D(φ) (implemented as a PhaseShift gate
    with angle φ, e.g. φ = π/4) is applied to each qubit, thereby enriching the encoding via controlled
    phase adjustments while maintaining linearity.

    Within each block, local ring entanglement is implemented using nearest-neighbor CZ gates in a cyclic
    topology to robustly mix intra-block correlations.

    To capture inter-block dependencies, a dual hybrid global connectivity mechanism is deployed:
      - A star entanglement (U_star^global) layer connects fixed representative qubits from each block to a
        common central hub. Here, the representative for each block is selected by mapping the block index
        to a qubit via (b mod n_qubits), ensuring distinct representatives for blocks 0 through 7 on a 10-qubit
        simulator.
      - A boundary (ring) entanglement (U_ring^boundary) layer further interconnects these representatives in a
        closed loop, thereby capturing adjacent (edge) correlations.

    Finally, a lightweight post-global phase modulation layer U_phase^(post) (implemented as a PhaseShift
    gate with parameter θ_post, e.g. θ_post = π/8) is applied to each representative qubit, fine-tuning the
    overall phase landscape of the aggregated global state.

    The overall unitary is given by:
      |Φ(x)⟩ = U_phase^(post) · U_global^(hybrid) · [ ⨂₍b=0₎⁷ ( U_ring^(b) · [ ⨂₍j=1₎¹⁰ D(φ) R_y(α · x₍10b+j₎) ] ) ] |0⟩,
    with U_global^(hybrid) = U_star^(global) · U_ring^(boundary).
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10,
                 alpha: float = 2 * np.pi, phi: float = np.pi / 4, theta_post: float = np.pi / 8) -> None:
        """Initialize the Dual Global Hybrid Connectivity with Integrated Phase Adjustment feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            n_blocks (int, optional): Number of blocks to partition the input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10 (n_blocks * block_size must equal 80).
            alpha (float, optional): Scaling factor for the R_y rotations. Typically set to 2π. Default is 2π.
            phi (float, optional): Phase shift for the fixed diagonal phase gate D(φ). Default is π/4.
            theta_post (float, optional): Phase shift for the post-global phase modulation layer. Default is π/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.total_features = n_blocks * block_size
        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must be 80, but got {self.total_features}.")
        self.alpha = alpha
        self.phi = phi
        self.theta_post = theta_post

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual Global Hybrid Connectivity with Integrated Phase Adjustment feature map.
        
        The input vector x is assumed to have 80 features, partitioned into 8 blocks of 10 features each.
        For each block b (0 ≤ b ≤ 7):
          1. Each feature is encoded on a qubit by applying an R_y rotation with angle = alpha * x_(10b+j)
             followed immediately by a PhaseShift gate with angle φ, for j = 0,...,9.
          2. A local ring entanglement is applied within the block via CZ gates between adjacent qubits, with a
             closing CZ gate connecting the last qubit to the first.
          3. A fixed representative qubit for block b is selected by mapping b to a qubit index via (b mod n_qubits).
        
        Global inter-block connectivity is then achieved by: 
          A. U_star^(global): A star entanglement is applied by choosing the representative of block 0 as the central hub
             and entangling it with the representatives from blocks 1 to 7 using CZ gates.
          B. U_ring^(boundary): A ring entanglement is applied by connecting the representatives sequentially in a closed loop.
        
        Finally, a post-global phase modulation layer U_phase^(post) is applied by performing a PhaseShift gate with angle
        theta_post on each representative qubit.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to store the fixed representative qubit for each block
        representatives = []
        
        # Process each block sequentially
        for b in range(self.n_blocks):
            start_idx = b * self.block_size
            # Encode features in block b: Apply R_y followed by PhaseShift (D(φ)) on each qubit
            for j in range(self.block_size):
                feature_index = start_idx + j
                angle = self.alpha * x[feature_index]
                qml.RY(phi=angle, wires=j)
                qml.PhaseShift(phi=self.phi, wires=j)
            
            # Apply local ring entanglement within block b
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select fixed representative for block b using (b mod n_qubits)
            rep = b % self.n_qubits
            representatives.append(rep)
        
        # Global Connectivity: U_global^(hybrid) = U_star^(global) * U_ring^(boundary)
        
        # U_star^(global): Star entanglement using representative of block 0 as central hub
        central_hub = representatives[0]
        for rep in representatives[1:]:
            qml.CZ(wires=[central_hub, rep])
        
        # U_ring^(boundary): Ring entanglement on all representatives
        num_reps = len(representatives)
        for i in range(num_reps - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
        
        # Post-global phase modulation: Apply PhaseShift with theta_post to each representative qubit
        for rep in representatives:
            qml.PhaseShift(phi=self.theta_post, wires=rep)
