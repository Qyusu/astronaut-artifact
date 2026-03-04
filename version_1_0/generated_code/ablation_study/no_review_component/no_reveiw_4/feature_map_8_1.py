import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalTreeEntangledReuploadingFeatureMapV4(BaseFeatureMap):
    """
    Hierarchical Tree-Entangled Reuploading Feature Map - V4

    This feature map encodes an 80-dimensional input (normalized to [0, 1]) by partitioning it into 8 blocks of 10 features.
    Each block is reuploaded onto 10 qubits using fixed rotations R_y(π·x) and R_z(2π·x), where for block j (j=1,...,8),
    the i-th qubit undergoes the operations:
        R_y(π * x[10*(j-1) + i]) followed by R_z(2π * x[10*(j-1) + i]).

    The overall circuit is structured in a cascade of layers:
      1. Four iterations (k = 1,...,4) where in each iteration two consecutive reuploading layers are applied
         (representing two blocks), followed by a local ring entanglement layer (U_ring^(k)) which applies cyclic
         controlled-Z (CZ) gates connecting adjacent qubits.
      2. A balanced binary tree entanglement layer (U_tree) that entangles a set of representative qubits from the fused
         blocks. In this implementation, the first 4 qubits are chosen as representatives. The tree entanglement is
         executed in two layers: first pairing (qubit 0 with 1, and qubit 2 with 3), then pairing one representative from
         each pair (qubit 0 with 2).
      3. A global entanglement stage (U_global) that applies CZ gates between every unique pair of qubits in order to
         interlace the entire system. The ordering here is chosen to be favorable for typical hardware connectivity.

    The resulting feature map is given by the expression:

      |Φ(x)⟩ = U_global · U_tree · ∏ₖ₌₁⁴ [ U_ring^(k) · U_reupload^(2k-1)(x) · U_reupload^(2k)(x) ] |0⟩^(⊗10),

    where for j = 1,...,8 the reuploading layers are defined as:

      U_reupload^(j)(x) = ⨂₍ᵢ₌₁₎¹⁰ [ R_y(π · x[10*(j-1)+i]) R_z(2π · x[10*(j-1)+i]) ].

    Note:
      - This circuit is designed for a 10-qubit simulator and assumes an 80-dimensional input vector.
      - All rotations use fixed scaling factors; there are no trainable parameters.
    """
    def __init__(self, n_qubits: int, reupload_factor_y: float = np.pi, reupload_factor_z: float = 2 * np.pi) -> None:
        """
        Initialize the Hierarchical Tree-Entangled Reuploading Feature Map - V4.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input).
            reupload_factor_y (float, optional): Scaling factor for R_y rotations. Defaults to π.
            reupload_factor_z (float, optional): Scaling factor for R_z rotations. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Partition the 80-dimensional input into 8 blocks of 10 features each
        self.n_blocks: int = 8
        self.block_size: int = 10
        self.reupload_factor_y: float = reupload_factor_y
        self.reupload_factor_z: float = reupload_factor_z

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hierarchical Tree-Entangled Reuploading Feature Map - V4.

        The circuit executes the following stages in order:
          1. For k = 0, 1, 2, 3 (four iterations):
             a. Apply U_reupload for block 2k (i.e. block index 0,2,4,6) on all qubits:
                For each qubit i, apply R_y(π * x[10*(2k) + i]) and then R_z(2π * x[10*(2k) + i]).
             b. Apply U_reupload for block 2k+1 (i.e. block index 1,3,5,7) on all qubits:
                For each qubit i, apply R_y(π * x[10*(2k+1) + i]) and then R_z(2π * x[10*(2k+1) + i]).
             c. Apply a local ring entanglement layer U_ring^(k) by connecting each qubit i with qubit (i+1) mod n_qubits using CZ.
          2. Apply a balanced binary tree entanglement layer (U_tree) on representative qubits.
             Here, the first four qubits [0, 1, 2, 3] are used as representatives.
             - Tree Layer 1: Apply CZ between qubits 0 and 1, and between qubits 2 and 3.
             - Tree Layer 2: Apply CZ between qubits 0 and 2.
          3. Apply a global entanglement layer (U_global) by applying CZ gates for every unique pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim = self.n_blocks * self.block_size
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector length ({x.shape[0]}) must equal n_blocks * block_size ({expected_dim}).")

        # Process reuploading layers in pairs, with each pair followed by a local ring entanglement layer.
        # There are 8 reuploading layers (from 8 blocks), grouped into 4 pairs.
        for k in range(4):
            # Determine block indices for the two reuploading layers in this iteration
            block_index1 = 2 * k      # Corresponds to U_reupload^(2k+1) in 1-indexing
            block_index2 = 2 * k + 1  # Corresponds to U_reupload^(2k+2) in 1-indexing

            # U_reupload for block block_index1: Apply local rotations on each qubit
            for qubit in range(self.n_qubits):
                feature_index = block_index1 * self.block_size + qubit
                qml.RY(phi=self.reupload_factor_y * x[feature_index], wires=[qubit])
                qml.RZ(phi=self.reupload_factor_z * x[feature_index], wires=[qubit])

            # U_reupload for block block_index2: Apply local rotations on each qubit
            for qubit in range(self.n_qubits):
                feature_index = block_index2 * self.block_size + qubit
                qml.RY(phi=self.reupload_factor_y * x[feature_index], wires=[qubit])
                qml.RZ(phi=self.reupload_factor_z * x[feature_index], wires=[qubit])

            # U_ring^(k): Local ring entanglement layer using cyclic CZ gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

        # U_tree: Balanced binary tree entanglement layer on representative qubits
        # Choose representative qubits from fused blocks; here we select the first 4 qubits [0, 1, 2, 3]
        reps = [0, 1, 2, 3]
        # Tree Layer 1: Pair qubits (0,1) and (2,3)
        qml.CZ(wires=[reps[0], reps[1]])
        qml.CZ(wires=[reps[2], reps[3]])
        # Tree Layer 2: Pair one representative from each previous pair, e.g., qubits 0 and 2
        qml.CZ(wires=[reps[0], reps[2]])

        # U_global: Global entanglement layer applying CZ gates between every unique pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
