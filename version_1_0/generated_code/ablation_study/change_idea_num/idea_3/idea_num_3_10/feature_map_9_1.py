import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingBlockDualAxisEncodingWithAlternatingGlobalConnectivity(BaseFeatureMap):
    """Overlapping Block Dual-Axis Encoding with Alternating Global Connectivity Feature Map.

    This feature map partitions an 80-dimensional normalized input into overlapping blocks as determined
    by mutual information analysis. By default, the input is divided into B overlapping blocks, where each
    block has a fixed size (block_size) and overlaps with the previous block by a specified number of features.
    The mapping from the input vector to blocks is given by:

      P(b, j) = b * (block_size - overlap) + j,   for b = 0, 1, ..., n_blocks-1 and j = 0, ..., block_size-1

    With default parameters (block_size = 10, overlap = 5, n_blocks = 15) the total number of features
    is computed as:
         total_features = block_size + (n_blocks - 1) * (block_size - overlap) = 10 + 14*5 = 80.

    Within each block, encoding is performed sequentially by applying an R_y rotation with angle α * x followed
    by an R_z rotation with angle β * x, and then a fixed diagonal phase gate D(φ) (implemented via PhaseShift gate
    with angle φ) to each qubit. This dual-axis encoding enriches the representation by incorporating both amplitude
    and phase information, while all operations remain strictly linear and non-trainable.

    After the encoding within a block, a local ring entanglement is applied by using nearest-neighbor CZ gates in
    a cyclic fashion (i.e., connecting qubit 0→1, 1→2, ..., block_size-2→block_size-1 and closing the ring
    by connecting qubit block_size-1 to 0).

    Global connectivity is achieved via an alternating representative selection:
      - For even-indexed blocks, the representative qubit is chosen as the first qubit of the block (wire 0).
      - For odd-indexed blocks, the representative qubit is chosen as the last qubit of the block (wire block_size-1).
    Additionally, direct CZ couplings are added between the border qubits of adjacent blocks to capture cross-block
    correlations.

    Finally, a global ring entanglement is applied among the selected representative qubits.

    The overall unitary implemented is given by:
      |Φ(x)⟩ = U_boundary · ∏_(b=0)^(n_blocks-1) [ U_ring^(b) ( ⨂_(j=0)^(block_size-1) D(φ) R_z(β·x_{P(b,j)}) R_y(α·x_{P(b,j)}) ) ] |0⟩
    where U_boundary captures the CZ couplings between border qubits of adjacent blocks and the global ring
    entanglement among the fixed representatives.

    Note:
      - This implementation is designed for a 10-qubit simulator, so all block operations are performed on wires 0 to 9.
      - The parameters α, β, and φ are tunable (via offline calibration) but remain non-trainable.
    """
    
    def __init__(self, n_qubits: int = 10, n_blocks: int = 15, block_size: int = 10, overlap: int = 5,
                 alpha: float = 2 * np.pi, beta: float = np.pi / 2, phi: float = np.pi / 4) -> None:
        """Initialize the Overlapping Block Dual-Axis Encoding with Alternating Global Connectivity feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            n_blocks (int, optional): Number of overlapping blocks. Default is 15.
            block_size (int, optional): Number of features per block. Default is 10.
            overlap (int, optional): Number of features that overlap between consecutive blocks. Default is 5.
            alpha (float, optional): Scaling factor for the R_y rotations. Typically tuned via calibration; default is 2π.
            beta (float, optional): Scaling factor for the R_z rotations. Default is π/2.
            phi (float, optional): Phase shift for the diagonal phase gate D(φ). Default is π/4.
        
        The total number of input features is computed as:
          total_features = block_size + (n_blocks - 1) * (block_size - overlap).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.overlap = overlap
        self.total_features = block_size + (n_blocks - 1) * (block_size - overlap)
        if self.total_features != 80:
            raise ValueError(f"Total features (block_size + (n_blocks - 1) * (block_size - overlap)) must equal 80, but got {self.total_features}.")
        self.alpha = alpha
        self.beta = beta
        self.phi = phi

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Overlapping Block Dual-Axis Encoding with Alternating Global Connectivity feature map.
        
        The input vector x is assumed to have 80 features. The features are partitioned into n_blocks overlapping
        blocks. For each block b (0 ≤ b < n_blocks), the j-th feature in that block is obtained via the mapping:
            index = b * (block_size - overlap) + j,  for j = 0, ..., block_size - 1.
        Within each block, the following operations are applied sequentially on wires 0 to block_size-1:
            1. R_y(α * x[index])
            2. R_z(β * x[index])
            3. PhaseShift(φ) representing the fixed diagonal phase gate D(φ)
        After encoding, local ring entanglement is established within the block via CZ gates connecting
        consecutive qubits and closing the ring (i.e., between wire block_size-1 and wire 0).
        
        Global connectivity is achieved by:
          - Alternating representative selection: for even-indexed blocks, the representative is wire 0; for odd-indexed
            blocks, the representative is wire (block_size - 1).
          - Direct CZ couplings between the border qubits of adjacent blocks are added to capture cross-block correlations.
          - A global ring entanglement is applied among all representatives.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # Lists to store representatives and border qubits for each block
        representatives = []
        borders = []
        
        # Process each overlapping block
        for b in range(self.n_blocks):
            start_idx = b * (self.block_size - self.overlap)
            # Encode features in block b on wires 0 to (block_size - 1)
            for j in range(self.block_size):
                feature_index = start_idx + j
                angle_ry = self.alpha * x[feature_index]
                angle_rz = self.beta * x[feature_index]
                qml.RY(angle_ry, wires=j)
                qml.RZ(phi=angle_rz, wires=j)
                qml.PhaseShift(phi=self.phi, wires=j)
            
            # Apply local ring entanglement in block b
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Alternating representative selection
            if b % 2 == 0:
                rep = 0  # For even-indexed blocks, choose first qubit
                border = self.block_size - 1  # Border qubit for even block is last qubit
            else:
                rep = self.block_size - 1  # For odd-indexed blocks, choose last qubit
                border = 0  # Border qubit for odd block is first qubit
            representatives.append(rep)
            borders.append(border)
        
        # Global Boundary Couplings: Connect border qubits of adjacent blocks
        for b in range(self.n_blocks - 1):
            qml.CZ(wires=[borders[b], borders[b + 1]])
        
        # Global Ring Entanglement: Connect the representatives in a closed ring
        num_reps = len(representatives)
        for i in range(num_reps - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        if representatives[-1] != representatives[0]:
            qml.CZ(wires=[representatives[-1], representatives[0]])
