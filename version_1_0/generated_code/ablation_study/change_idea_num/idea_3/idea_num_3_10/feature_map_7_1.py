import numpy as np
import pennylane as qml

# Configure numpy to ignore divide by zero, overflow, and invalid value warnings
np.seterr(divide='ignore', over='ignore', invalid='ignore')

from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingGlobalConnectivityWithBoundaryCouplings(BaseFeatureMap):
    """
    Alternating Global Connectivity with Boundary Couplings Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 fixed blocks of 10 features each.
    Each feature is encoded onto a qubit via an R_y rotation with an angle of 2π*x, where x is the normalized
    feature value. This linear encoding is non-trainable and preserves the full classical information.

    Within each block, local ring entanglement is implemented using nearest-neighbor CZ gates arranged in a
    cyclic (ring) topology, effectively mixing intra-block correlations.

    To enhance inter-block connectivity, an alternating representative selection scheme is employed:
      - For even-indexed blocks (0, 2, 4, ...), the representative qubit is chosen as the first qubit (wire 0).
      - For odd-indexed blocks (1, 3, 5, ...), the representative qubit is chosen as the last qubit (wire 9).

    In addition, direct CZ couplings are added between the border qubits of adjacent blocks to capture
    boundary (cross-block) correlations. Here, the border qubit is defined as follows:
      - For even-indexed blocks, the border qubit is the last qubit (wire 9).
      - For odd-indexed blocks, the border qubit is the first qubit (wire 0).

    Finally, a unified global entanglement layer is applied by connecting the chosen representative qubits
    in a star configuration (with the representative from block 0 serving as the central hub).

    Overall, the implemented unitary is:
      |Φ(x)⟩ = U_boundary · U_ring^(global) · ∏_(b=0)^(7) [ U_ring^(b) ⨂_(j=1)^(10) R_y(2π · x_(10b+j)) ] |0⟩
    where the alternating representative selection is given by:
      rep(b) = { first qubit (wire 0) for even-indexed blocks; last qubit (wire 9) for odd-indexed blocks }.
    """
    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10, alpha: float = 2 * np.pi) -> None:
        """Initialize the Alternating Global Connectivity with Boundary Couplings feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            n_blocks (int, optional): Number of fixed blocks to partition the 80-dimensional input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10 (such that n_blocks * block_size = 80).
            alpha (float, optional): Scaling factor for the R_y rotation angles. Nominally 2π. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.total_features = self.n_blocks * self.block_size
        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must be 80, but got {self.total_features}.")
        self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternating Global Connectivity with Boundary Couplings feature map.

        The input vector x should have 80 features, partitioned into 8 blocks of 10 features each.
        For each block b (with 0 ≤ b ≤ 7):
          1. Each feature is encoded by applying an R_y rotation with angle = alpha * x[10*b + j] on qubit j (for j = 0,...,9).
          2. A local ring entanglement is applied within the block: CZ gates are applied between qubits 0→1, 1→2, ..., 8→9, 
             and finally between qubit 9 and 0 to close the ring.
          3. The global representative is selected in an alternating fashion:
             - If b is even, representative is set to qubit 0 (first qubit).
             - If b is odd, representative is set to qubit 9 (last qubit).
          4. Additionally, the border qubit for each block is defined to capture boundary correlations:
             - For even-indexed blocks, border qubit = qubit 9.
             - For odd-indexed blocks, border qubit = qubit 0.
        After processing all blocks, two sets of global connections are applied:
          A. A unified global star entanglement is implemented by taking the representative qubits from each block,
             using the representative from block 0 as a central hub, and applying CZ gates between the hub and each other representative.
          B. Direct boundary couplings (CZ gates) are added between the border qubits of adjacent blocks (from b to b+1).
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")

        # Ensure x is a numpy array of floats
        x = np.asarray(x, dtype=float)

        representatives = []  # List to store global representative qubit for each block
        borders = []        # List to store border qubit for each block

        # Process each block sequentially
        for b in range(self.n_blocks):
            start_idx = b * self.block_size
            # Embed features of block b
            for j in range(self.block_size):
                feature_index = start_idx + j
                angle = self.alpha * x[feature_index]
                qml.RY(phi=angle, wires=j)
            
            # Apply local ring entanglement for block b
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select global representative based on alternating rule
            if b % 2 == 0:
                rep = 0  # Even-indexed block: representative is first qubit
                border = self.block_size - 1  # Use last qubit as border
            else:
                rep = self.block_size - 1  # Odd-indexed block: representative is last qubit
                border = 0  # Use first qubit as border
            representatives.append(rep)
            borders.append(border)
        
        # Global Star Entanglement: Use representative from block 0 as central hub
        central_hub = representatives[0]
        for rep in representatives[1:]:
            # Only add a CZ gate if the representative qubit differs from the central hub
            if rep != central_hub:
                qml.CZ(wires=[central_hub, rep])
        
        # Boundary Couplings: Add CZ between border qubits of adjacent blocks
        for b in range(self.n_blocks - 1):
            qml.CZ(wires=[borders[b], borders[b + 1]])
