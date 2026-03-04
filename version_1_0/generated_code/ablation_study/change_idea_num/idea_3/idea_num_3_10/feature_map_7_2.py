import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PhaseEnhancedEncodingWithModifiedScaling(BaseFeatureMap):
    """
    Phase-Enhanced Encoding with Modified Scaling Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 fixed blocks (each containing 10 features).
    In each block, every feature is encoded onto a qubit via an R_y rotation with an angle given by α * x, where
    α is a fixed, tunable scaling factor (nominally 2π). Immediately following the rotation, a fixed diagonal
    phase gate D(φ) is applied to each qubit (implemented via a PhaseShift gate with parameter φ, e.g. φ = π/4),
    which enriches the encoding by modifying the qubit phases in a controlled, non-trainable manner.

    After encoding, a local ring entanglement is executed within each block using nearest-neighbor CZ gates in a
    cyclic topology, effectively mixing intra-block correlations.

    Finally, a single unified global ring entanglement layer is applied to aggregate inter-block correlations.
    The global layer connects a fixed representative qubit from each block. For practical execution on a
    10-qubit simulator, the representative for block b is mapped to wire (b mod n_qubits), thereby ensuring
    that the representatives from the 8 blocks reside on distinct wires when possible.

    The overall unitary implemented is:
      |Φ(x)⟩ = U_ring^(global) [ ⨂_{b=0}^{7} ( U_ring^(b) [ ⨂_{j=1}^{10} D(φ) R_y(α * x_{10b+j}) ] ) ] |0⟩,
    where D(φ) is a fixed diagonal phase gate (implemented via a PhaseShift gate) and α is the scaling parameter.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10,
                 alpha: float = 2 * np.pi, phi: float = np.pi / 4) -> None:
        """Initialize the Phase-Enhanced Encoding with Modified Scaling feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the register. Default is 10.
            n_blocks (int, optional): Number of fixed blocks to partition the input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10 (n_blocks * block_size must equal 80).
            alpha (float, optional): Scaling factor for the R_y rotation angles. Nominally 2π. Default is 2π.
            phi (float, optional): Phase shift angle for the diagonal phase gate D(φ). Default is π/4.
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
        """Construct the quantum circuit for the Phase-Enhanced Encoding with Modified Scaling feature map.
        
        The input vector x is assumed to have 80 features, partitioned into 8 blocks of 10 features each.
        For each block b:
          - Each feature is encoded on a corresponding qubit via an R_y rotation with angle = alpha * x_{10b+j},
            followed immediately by a PhaseShift gate with angle φ.
          - A local ring entanglement is then applied within the block using CZ gates between consecutive qubits,
            with a closing CZ gate connecting the last qubit back to the first.
        After processing all blocks, a unified global ring entanglement layer is applied on the fixed representatives
        from each block. Here, the representative for block b is taken as wire (b mod n_qubits), and CZ gates are
        applied in a closed ring to connect these representatives.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to store the representative from each block
        representatives = []
        
        # Process each block sequentially
        for b in range(self.n_blocks):
            # For block b, embed its 10 features on wires 0 to (block_size - 1)
            for j in range(self.block_size):
                feature_index = b * self.block_size + j
                angle = self.alpha * x[feature_index]
                qml.RY(phi=angle, wires=j)
                qml.PhaseShift(phi=self.phi, wires=j)
            
            # Apply local ring entanglement within the block
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select fixed representative for block b (map to wire (b mod n_qubits))
            rep = b % self.n_qubits
            representatives.append(rep)
        
        # Apply unified global ring entanglement among the representatives
        num_reps = len(representatives)
        for i in range(num_reps - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
