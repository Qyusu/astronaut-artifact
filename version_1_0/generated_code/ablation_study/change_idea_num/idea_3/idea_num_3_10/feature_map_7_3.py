import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CombinedAlternatingPhaseAugmentedGlobalConnectivity(BaseFeatureMap):
    """
    Combined Alternating & Phase-Augmented Global Connectivity Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 fixed blocks, each containing 10 features.
    Within each block, every feature is encoded onto a qubit via an R_y rotation with an angle given by
    α * x, where α is a tunable scaling factor (nominally 2π). Immediately after the rotation, a fixed
    diagonal phase gate D(φ) is applied to each qubit (implemented here as a PhaseShift gate with parameter φ,
    e.g. φ = π/4) to enrich the encoding by modifying qubit phases.

    Next, local ring entanglement is implemented within each block using nearest-neighbor CZ gates in a cyclic
    topology to effectively mix intra-block correlations. Global correlations are then enhanced using an
    alternating representative selection scheme: for even-indexed blocks (0, 2, 4, ...), the representative
    is chosen as the last qubit of the block, while for odd-indexed blocks (1, 3, 5, ...), the representative
    is chosen as the first qubit.

    Additionally, direct CZ couplings (U_border) are applied between the border qubits of adjacent blocks to
    integrate cross-boundary features. Finally, a unified global ring entanglement layer (U_global^alt) is
    applied to connect the fixed representatives (collected in an alternating manner) in a closed loop.

    The overall unitary is given by:
      |Φ(x)⟩ = U_global^alt [ ∏(b=0)^7 { U_ring^(b) [ ⨂(j=1)^(10) ( D(φ) R_y(α · x_(10b+j)) ) ] } · U_border ] |0⟩

    Note:
      - The input vector is assumed to have 80 features (8 blocks of 10 features each).
      - This implementation is configured for a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10,
                 alpha: float = 2 * np.pi, phi: float = np.pi / 4) -> None:
        """Initialize the Combined Alternating & Phase-Augmented Global Connectivity feature map.

        Args:
            n_qubits (int, optional): Number of qubits available in the register. Default is 10.
            n_blocks (int, optional): Number of fixed blocks to partition the 80-dimensional input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10 (n_blocks * block_size must equal 80).
            alpha (float, optional): Scaling factor for R_y rotations. Nominally 2π. Default is 2π.
            phi (float, optional): Phase shift for the diagonal phase gate D(φ). Default is π/4.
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

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Combined Alternating & Phase-Augmented Global Connectivity feature map.
        
        The input vector x (of shape (80,)) is partitioned into 8 blocks of 10 features each. For each block b:
          1. Each feature is encoded on a qubit via R_y(α * x) followed by a PhaseShift(φ) gate.
          2. A local ring entanglement is applied using CZ gates between neighboring qubits (with a closing CZ to complete the ring).
          3. An alternating representative is selected: if b is even, the representative is the last qubit; if b is odd, it is the first qubit.
        After processing all blocks, additional boundary couplings (U_border) are applied by connecting the border qubits of adjacent blocks.
        Finally, a unified global ring entanglement layer (U_global^alt) connects the fixed representatives in a closed loop.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        representatives = []  # List to store the fixed representative from each block
        borders = []        # List to store border qubits for cross-boundary coupling
        
        # Process each block sequentially
        for b in range(self.n_blocks):
            start_idx = b * self.block_size
            # Embed features: For each qubit in the block, apply R_y followed by PhaseShift
            for j in range(self.block_size):
                feature_index = start_idx + j
                angle = self.alpha * x[feature_index]
                qml.RY(phi=angle, wires=j)
                qml.PhaseShift(phi=self.phi, wires=j)
            
            # Apply local ring entanglement within the block
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Alternating representative selection and border definition
            # For even-indexed blocks (b even): representative = last qubit, border = first qubit
            # For odd-indexed blocks (b odd): representative = first qubit, border = last qubit
            if b % 2 == 0:
                rep = self.block_size - 1
                border = 0
            else:
                rep = 0
                border = self.block_size - 1
            representatives.append(rep)
            borders.append(border)
        
        # U_border: Direct CZ couplings between border qubits of adjacent blocks for cross-boundary integration
        for b in range(self.n_blocks - 1):
            qml.CZ(wires=[borders[b], borders[b + 1]])
        
        # U_global^alt: Unified global ring entanglement on the fixed representatives
        num_reps = len(representatives)
        for i in range(num_reps - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
