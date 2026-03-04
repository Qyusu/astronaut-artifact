import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TunablePhaseOptimizationWithGlobalRingModulation(BaseFeatureMap):
    """
    Tunable Phase Optimization with Global Ring Modulation Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 fixed blocks of 10 features each.
    Within each block, each feature is encoded onto a qubit via an R_y rotation with an angle computed as
    α * x, where α is a tunable (but non-trainable) scaling factor (typically set to 2π via cross-validation).
    Immediately after the rotation, a fixed diagonal phase gate D(φ) is applied uniformly (implemented using
    a PhaseShift gate with parameter φ, e.g. φ = π/4) to modify the state phases in a controlled manner.

    Local entanglement is then induced within each block by applying a ring entanglement circuit using
    nearest-neighbor CZ gates (with the last qubit connected back to the first).

    To capture inter-block correlations, a unified global ring entanglement layer is applied on fixed
    representative qubits selected from each block. Here, the representative for each block is chosen by
    mapping the block index to a qubit index via (b mod n_qubits), ensuring that on a 10-qubit simulator, the
    representatives from blocks 0 to 7 are distinct when possible. Finally, a lightweight post-global phase
    modulation layer D′(θ) (implemented with PhaseShift gates with parameter θ, e.g. θ = π/8) is applied
    to the representative qubits, fine-tuning the overall phase landscape.

    Overall, the unitary operation is given by:
      |Φ(x)⟩ = D′(θ) · U_{ring}^{global} · [ ⨂_{b=0}^{7} ( U_{ring}^{(b)} · [ ⨂_{j=1}^{10} ( D(φ) R_y(α * x_{10b+j}) ) ] ) ] |0⟩

    This implementation assumes that the input vector has 80 features (8 blocks of 10 features each) and is
    executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10,
                 alpha: float = 2 * np.pi, phi: float = np.pi / 4, theta: float = np.pi / 8) -> None:
        """Initialize the Tunable Phase Optimization with Global Ring Modulation feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            n_blocks (int, optional): Number of fixed blocks to partition the input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10 (thus, n_blocks * block_size must equal 80).
            alpha (float, optional): Scaling factor for R_y rotations. Typically set to 2π. Default is 2π.
            phi (float, optional): Phase shift for the fixed diagonal phase gate D(φ). Default is π/4.
            theta (float, optional): Phase shift for the post-global phase modulation layer D′(θ). Default is π/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.total_features = self.n_blocks * self.block_size
        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must be 80, but got {self.total_features}.")
        self.alpha = alpha
        self.phi = phi
        self.theta = theta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Tunable Phase Optimization with Global Ring Modulation feature map.
        
        The input vector x is assumed to have 80 features, partitioned into 8 blocks of 10 features each.
        For each block b:
          - Each feature is encoded on qubit j (for j = 0,...,9) by applying R_y(α * x₍₁₀b+j₎) followed by
            a PhaseShift(φ) gate.
          - Local ring entanglement is applied within the block via CZ gates between adjacent qubits, with the
            last qubit connected to the first to close the ring.
        After processing all blocks, fixed representative qubits are selected from each block via rep = (b mod n_qubits).
        A global ring entanglement is then applied by connecting these representatives in a closed loop using CZ gates.
        Finally, a post-global phase modulation layer D′(θ) is applied to each representative qubit.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to store fixed representative qubits from each block
        representatives = []
        
        # Process each block
        for b in range(self.n_blocks):
            start_idx = b * self.block_size
            # Encode features in block b
            for j in range(self.block_size):
                feature_index = start_idx + j
                angle = self.alpha * x[feature_index]
                qml.RY(phi=angle, wires=j)
                qml.PhaseShift(phi=self.phi, wires=j)
            
            # Apply local ring entanglement within block b
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Fixed representative selection: map block b to qubit (b mod n_qubits)
            rep = b % self.n_qubits
            representatives.append(rep)
        
        # Apply unified global ring entanglement on the fixed representatives
        for i in range(len(representatives) - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
        
        # Apply post-global phase modulation: D'(θ) on each representative qubit
        for rep in representatives:
            qml.PhaseShift(phi=self.theta, wires=rep)
