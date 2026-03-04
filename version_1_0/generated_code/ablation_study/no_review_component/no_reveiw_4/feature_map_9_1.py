import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedFusionReuploadingFeatureMapV5(BaseFeatureMap):
    """
    Interleaved Fusion Reuploading Feature Map - V5

    This feature map partitions the 80-dimensional input into 8 blocks of 10 features each.
    For each block:
      - Every one of the 10 qubits is encoded using two fixed rotations:
          * R_y with an angle of π * x
          * R_z with an angle of 2π * x
        where x is the normalized feature value.
      - For odd-indexed blocks (1, 3, 5, 7 when using 1-indexing) a ring entanglement layer is applied by
        applying CZ gates between each qubit and its neighbor in a cyclic fashion.
      - For even-indexed blocks (2, 4, 6, 8 when using 1-indexing) a hybrid entanglement layer is applied,
        which first employs a star entanglement pattern (using qubit 0 as a hub to entangle with all other qubits)
        and then applies the ring entanglement.
    After processing all blocks, a global entanglement layer is applied by entangling every unique pair of qubits via CZ gates.

    Overall, the circuit is constructed as:
      |Φ(x)⟩ = U_global · ∏_(j=1)^8 [ U_ent^(j) · U_reupload^(j)(x) ] |0⟩^(⊗10)
    where
      U_reupload^(j)(x) = ⨂_(i=1)^10 [ R_y(π·x_(10(j-1)+i)) followed by R_z(2π·x_(10(j-1)+i)) ],
      U_ent^(j) = { ring entanglement if j is odd,
                      star entanglement (hub at qubit 0) then ring entanglement if j is even },
      U_global   = entanglement of every pair of qubits via CZ gates.

    Note: The input x is assumed to be normalized to [0, 1]. A fixed normalization step can be added if necessary.
    """
    def __init__(self, n_qubits: int, ry_factor: float = np.pi, rz_factor: float = 2 * np.pi) -> None:
        """
        Initialize the Interleaved Fusion Reuploading Feature Map - V5.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            ry_factor (float, optional): Scaling factor for R_y rotations. Defaults to π.
            rz_factor (float, optional): Scaling factor for R_z rotations. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # For an 80-dimensional input partitioned into 8 blocks
        self.n_blocks: int = 8
        self.block_size: int = 10
        
        # Rotation scaling factors
        self.ry_factor: float = ry_factor
        self.rz_factor: float = rz_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Interleaved Fusion Reuploading Feature Map - V5.

        For each of the 8 blocks, the circuit applies the following:
          1. U_reupload^(j): For each qubit, apply R_y(π * x) followed by R_z(2π * x) using the block's features.
          2. U_ent^(j): Apply an entanglement layer. For blocks with odd numbering (j=1,3,5,7, corresponding to 0-index even blocks),
             a ring entanglement is applied via CZ gates between each qubit and its neighbor (cyclic).
             For blocks with even numbering (j=2,4,6,8, corresponding to 0-index odd blocks), a hybrid entanglement is used
             involving star entanglement (with qubit 0 as the hub connecting to all other qubits) followed by ring entanglement.
          3. U_global: After all blocks, a global entanglement layer is applied via CZ gates between every unique pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim = self.n_blocks * self.block_size
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match expected {expected_dim}.")
        
        # Process each block sequentially
        for block in range(self.n_blocks):
            start_idx = block * self.block_size

            # U_reupload^(j): Encode each qubit with its corresponding feature in the current block
            for qubit in range(self.n_qubits):
                feature = x[start_idx + qubit]
                qml.RY(phi=self.ry_factor * feature, wires=[qubit])
                qml.RZ(phi=self.rz_factor * feature, wires=[qubit])
            
            # U_ent^(j): Apply entanglement based on block index (using 1-indexing logic)
            # For odd-numbered blocks (block indices 0,2,4,6 corresponding to j=1,3,5,7): ring entanglement only
            if (block % 2) == 0:
                # Ring entanglement: connect each qubit to its neighbor in a cycle
                for q in range(self.n_qubits):
                    next_q = (q + 1) % self.n_qubits
                    qml.CZ(wires=[q, next_q])
            else:
                # For even-numbered blocks (block indices 1,3,5,7 corresponding to j=2,4,6,8): hybrid entanglement
                # Star entanglement: use qubit 0 as a hub connecting to all other qubits
                for q in range(1, self.n_qubits):
                    qml.CZ(wires=[0, q])
                # Follow with ring entanglement
                for q in range(self.n_qubits):
                    next_q = (q + 1) % self.n_qubits
                    qml.CZ(wires=[q, next_q])
        
        # U_global: Global entanglement across all unique pairs of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
