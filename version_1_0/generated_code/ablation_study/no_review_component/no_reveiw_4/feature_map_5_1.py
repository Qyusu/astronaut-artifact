import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedGlobalStarBridgeFeatureMapV2(BaseFeatureMap):
    """
    Enhanced Global-Star and Bridge Entanglement Feature Map - V2

    This feature map partitions an 80-dimensional normalized MNIST input into 8 sequential blocks of 10 features each.
    Within each block:
      - Every qubit is encoded using two fixed rotations: Ry(π·x) followed by Rz(2π·x), where x is the input feature value.
      - A three-step entanglement sequence is applied immediately after encoding:
          1. Star entanglement (U_star): Qubit 0 (hub) is entangled with all other qubits via CZ gates.
          2. Ring entanglement (U_ring): Each qubit is connected with its adjacent neighbor in a cyclic (ring) topology via CZ gates.
          3. Bridge entanglement (U_bridge): Qubits diametrically opposite in the ring are entangled (e.g., pairs (0,5), (1,6), ..., (4,9)) via CZ gates.
    After processing all 8 blocks, a final global entanglement layer (U_global) is applied, which uses pairwise CZ gates across all qubits.

    The overall quantum circuit can be expressed as:
      |Φ(x)⟩ = U_global ∏[j=1 to 8] ( U_bridge · U_ring · U_star · U_reupload^(j) ) |0⟩^(⊗10)
    where:
      U_reupload^(j) = ⨂[i=1 to 10] [ R_y(π·x_(10(j-1)+i)) · R_z(2π·x_(10(j-1)+i)) ]
      U_star = ∏[i=2 to 10] CZ(1, i)  [implemented with qubit 0 as hub in 0-indexing]
      U_ring = ∏[i=1 to 10] CZ(i, ((i mod 10) + 1))
      U_bridge = ∏[i=1 to 5] CZ(i, i+5)
      U_global = ∏[1 ≤ i < j ≤ 10] CZ(i, j)

    Note:
      - This implementation assumes the input feature vector has a dimension of n_qubits * n_blocks (80 features for 10 qubits and 8 blocks).
      - It leverages fixed rotation scaling factors (π for Ry and 2π for Rz) to encode the input data deterministically.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 8, ry_factor: float = np.pi, rz_factor: float = 2 * np.pi) -> None:
        """
        Initialize the Enhanced Global-Star and Bridge Entanglement Feature Map - V2.

        Args:
            n_qubits (int): Number of qubits. Typically, this should be 10 for an 80-dimensional input.
            n_blocks (int, optional): Number of sequential blocks. Defaults to 8 (for 80 features with 10 qubits per block).
            ry_factor (float, optional): Multiplicative factor for the Ry rotation angles. Defaults to π.
            rz_factor (float, optional): Multiplicative factor for the Rz rotation angles. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_blocks: int = n_blocks
        self.ry_factor: float = ry_factor
        self.rz_factor: float = rz_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Enhanced Global-Star and Bridge Entanglement Feature Map - V2.

        The circuit processes the input in n_blocks sequential blocks. In each block:
          1. U_reupload: Encode the data by applying Ry(π·x) and Rz(2π·x) rotations on each qubit.
          2. U_star: Apply a star entanglement layer by connecting qubit 0 with all other qubits via CZ gates.
          3. U_ring: Apply a ring entanglement layer by connecting each qubit with its adjacent neighbor cyclically.
          4. U_bridge: Apply a bridge entanglement layer by connecting qubits diametrically opposite in the ring.
        After all blocks, a final U_global entanglement layer applies pairwise CZ gates across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * n_blocks,). For a 10-qubit system with 8 blocks, the input should have 80 features.
        """
        expected_dim = self.n_qubits * self.n_blocks
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector length ({x.shape[0]}) must equal n_qubits * n_blocks ({expected_dim}).")
        
        # Process each block sequentially
        for block in range(self.n_blocks):
            # U_reupload^(j): Encode data for the current block
            for qubit in range(self.n_qubits):
                feature_index = block * self.n_qubits + qubit
                feature_val = x[feature_index]
                # Apply Ry rotation with angle π * x
                qml.RY(phi=self.ry_factor * feature_val, wires=[qubit])
                # Apply Rz rotation with angle 2π * x
                qml.RZ(phi=self.rz_factor * feature_val, wires=[qubit])
            
            # U_star: Star entanglement layer with qubit 0 as hub
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])
            
            # U_ring: Ring entanglement layer connecting adjacent qubits in a cyclic manner
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # U_bridge: Bridge entanglement layer connecting diametrically opposite qubits (e.g., (0,5), (1,6), ...)
            for i in range(self.n_qubits // 2):
                qml.CZ(wires=[i, i + self.n_qubits // 2])
        
        # U_global: Global entanglement layer applying pairwise CZ gates between all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
