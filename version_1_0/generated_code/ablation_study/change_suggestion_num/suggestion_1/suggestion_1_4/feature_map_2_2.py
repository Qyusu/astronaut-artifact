import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map class implementing the Hybrid Partitioned Alternating Feature Map.

    This feature map encodes an 80-dimensional input (assumed to be pre-normalized to [0, 1])
    into a 10-qubit quantum state using a dual-stage process:

    Stage 1 (Local Encoding + Ring Entanglement):
      - The 80-dimensional vector is partitioned into 10 groups of 8 features (one group per qubit).
      - For each qubit i, the corresponding 8 features are encoded as four alternating pairs of RX and RZ rotations
        with angles computed as 2π times the feature value:
            U_encode^(i) = ∏_{k=1}^{4} [ RX(2π·x_{8·i+2k-2})  RZ(2π·x_{8·i+2k-1}) ]
        (using zero-indexing for Python, the first pair uses x[8*i] and x[8*i+1]).
      - After encoding all qubits, a ring entanglement layer is applied using CZ gates to cyclically connect the qubits:
            U_ring = ∏_{i=0}^{9} CZ(i, (i+1) mod 10)

    Stage 2 (Global Reuploading with Alternating Entanglement):
      - The same input is reuploaded by partitioning it into 8 sequential blocks of 10 features each.
      - In each block j (j = 0,...,7), every qubit receives an RY rotation whose angle is π times the corresponding feature:
            RY(π·x_{10·j + i}) on qubit i
      - The entanglement topology alternates per block:
            * For blocks with j even (corresponding to odd-indexed blocks in one-indexing), a chain of CNOT gates is applied:
              CNOT(0,1), CNOT(1,2), …, CNOT(8,9)
            * For blocks with j odd (even-indexed blocks), a star topology is used where qubit 0 acts as the control:
              CNOT(0,1), CNOT(0,2), …, CNOT(0,9)

    The overall circuit is given by:
      |Φ(x)⟩ = [ Stage2 ] · [ Stage1 ] |0⟩^⊗10

    Note:
      - This implementation assumes the input feature vector has length 80 (i.e. 8 * n_qubits with n_qubits = 10).
      - The circuit is designed in a modular way such that the pattern depends primarily on the partitioning as described.
    """

    def __init__(self, n_qubits: int, stage1_scale: float = 2 * np.pi, stage2_scale: float = np.pi) -> None:
        """Initialize the Hybrid Partitioned Alternating Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            stage1_scale (float, optional): Scaling factor for RX and RZ rotations in Stage 1. Default is 2π.
            stage2_scale (float, optional): Scaling factor for RY rotations in Stage 2. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # For Stage 1: Partition input into 10 groups of 8 features each
        self.stage1_block_size: int = 8
        # For Stage 2: Partition input into 8 blocks of n_qubits features each
        self.stage2_num_blocks: int = 8
        # Total number of features must be 8 * n_qubits
        self.total_features: int = self.n_qubits * self.stage1_block_size
        self.stage1_scale: float = stage1_scale
        self.stage2_scale: float = stage2_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Hybrid Partitioned Alternating Feature Map.

        Stage 1:
          - Partition the input x (length = 8 * n_qubits) into n_qubits groups of 8 features.
          - For each qubit i, apply four pairs of RX and RZ rotations with angles 2π·x.
          - Apply a ring entanglement layer connecting qubit i to qubit (i+1) mod n_qubits using CZ gates.

        Stage 2:
          - Reupload the input by partitioning x into 8 blocks of n_qubits features each.
          - For each block j, apply RY rotations with angles π·x on each qubit.
          - Then, according to the block index (using one-indexing logic):
                * For odd-indexed blocks (j + 1 odd, i.e. j even in zero-indexing): apply a CNOT chain (qubit 0→1, 1→2, …, 8→9).
                * For even-indexed blocks (j + 1 even, i.e. j odd in zero-indexing): apply a star entanglement with qubit 0 controlling all others.

        Args:
            x (np.ndarray): Input data vector of shape (80,), where 80 = n_qubits * 8.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data length must be {self.total_features}, but got {len(x)}.")

        # ------------------------- Stage 1 -------------------------
        # Partition x into n_qubits groups, each with stage1_block_size features (8 features per group)
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.stage1_block_size
            end_idx = start_idx + self.stage1_block_size
            group = x[start_idx:end_idx]  # group is of length 8
            # Apply four pairs of RX and RZ rotations on the qubit using the group's features
            for k in range(4):
                rx_angle = self.stage1_scale * group[2 * k]      # 2π * feature
                rz_angle = self.stage1_scale * group[2 * k + 1]  
                qml.RX(phi=rx_angle, wires=qubit)
                qml.RZ(phi=rz_angle, wires=qubit)

        # Apply ring entanglement: cyclically connect qubits using CZ gates
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, target])

        # ------------------------- Stage 2 -------------------------
        # Partition x into stage2_num_blocks blocks, each block with n_qubits features
        for j in range(self.stage2_num_blocks):
            start_idx = j * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block = x[start_idx:end_idx]  
            # For each qubit, apply an RY rotation with angle π * feature
            for qubit in range(self.n_qubits):
                ry_angle = self.stage2_scale * block[qubit]
                qml.RY(phi=ry_angle, wires=qubit)

            # Apply entanglement based on alternating topology
            # In one-indexing: odd-indexed block (j+1 odd) -> chain topology, even-indexed block -> star topology
            if (j % 2) == 0:
                # Chain topology: CNOT from qubit 0→1, 1→2, ..., (n_qubits-2 → n_qubits-1)
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
            else:
                # Star topology: qubit 0 as control for all other qubits
                for target in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, target])
