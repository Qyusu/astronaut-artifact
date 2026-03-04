import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveBlockPartitioningWithGlobalInterBlockEntanglementFeatureMap(BaseFeatureMap):
    """Adaptive Block Partitioning with Global Inter-Block Entanglement feature map.

    This feature map partitions an 80-dimensional normalized input vector into B disjoint blocks.
    For example, with B = 4, each block contains 20 features. For each block b, a cyclic shift δ_b
    (computed offline) and a scaling factor λ_b (derived from the block's feature variances) are used
    to adaptively encode the features. It is assumed that both δ_b and λ_b are provided via lists
    (delta_list and scaling_list) whose lengths equal the number of blocks.

    In each encoding layer l (l = 1, ..., L), for block b with block size S and P = S/2 pairs,
    the i-th pair (for i = 0, ..., P-1) is selected using cyclic pairing with fixed shift:

        first_index  = (2*i + δ_b * (l - 1)) mod S
        second_index = (2*i + 1 + δ_b * (l - 1)) mod S

    The corresponding rotation angles are computed as:
        angle_1 = 2π · λ_b · (feature value at first_index)
        angle_2 = 2π · λ_b · (feature value at second_index)

    Each pair is encoded via a controlled-Rz rotation (with angle_1) followed by an Ry rotation (with angle_2).
    The pairs from all blocks are mapped onto the available qubits in a cyclic manner:
        target_wire  = (global_pair_index) mod n_qubits
        control_wire = (global_pair_index + 1) mod n_qubits

    After the encoding step, two entanglement layers are applied:
      1. A uniform nearest-neighbor entanglement layer (local entanglement) using CZ gates with periodic
         boundary conditions.
      2. A global entanglement layer that connects qubits across blocks via CZ gates between every distinct pair.

    This two-step entanglement scheme is designed to consolidate both local and long-range correlations,
    ensuring robust, linear, and non-trainable feature mapping suitable for QSVM classification on NISQ devices.

    Hyperparameters:
      n_qubits   (int): Number of qubits available in the simulator. Default is 10.
      reps       (int): Number of re-uploading (encoding) layers. Default is 2.
      n_blocks   (int): Number of disjoint blocks to partition the input. Default is 4.
      delta_list (List[int]): List of cyclic shift constants for each block. Default is [1, 1, 1, 1].
      scaling_list (List[float]): List of scaling factors for each block. Default is [1.0, 1.0, 1.0, 1.0].
    """
    def __init__(self, n_qubits: int = 10, reps: int = 2, n_blocks: int = 4, delta_list: list = None, scaling_list: list = None) -> None:
        """Initialize the Adaptive Block Partitioning with Global Inter-Block Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of encoding layers. Default is 2.
            n_blocks (int, optional): Number of disjoint blocks for partitioning the input. Default is 4.
            delta_list (List[int], optional): List of cyclic shift constants δ_b for each block. If not provided,
                                              defaults to [1]*n_blocks.
            scaling_list (List[float], optional): List of scaling factors λ_b for each block. If not provided,
                                                  defaults to [1.0]*n_blocks.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.n_blocks = n_blocks
        self.input_size = 80
        if self.input_size % self.n_blocks != 0:
            raise ValueError(f"n_blocks must evenly divide {self.input_size}.")
        self.block_size = self.input_size // self.n_blocks  # S, e.g. 20 when n_blocks=4
        if self.block_size % 2 != 0:
            raise ValueError("Each block must have an even number of features to form pairs.")
        self.num_pairs_per_block = self.block_size // 2  # P, e.g. 10 pairs per block
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == n_blocks else [1] * n_blocks
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == n_blocks else [1.0] * n_blocks

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Block Partitioning with Global Inter-Block Entanglement feature map.

        The input vector x (of shape (80,)) is assumed to be normalized so that each feature lies in [0, 1].
        It is partitioned into n_blocks disjoint blocks, each of size S = input_size / n_blocks.
        For each layer l (with l = 1, ..., reps) and for each block b, the features are paired using a cyclic shift
        determined by the block-specific constant δ_b. The rotation angles are scaled by the block-specific factor λ_b.
        The pairs are encoded via a controlled-Rz followed by an Ry rotation, and the operations are mapped onto qubits
        in a cyclic manner. After encoding all blocks, a local (nearest-neighbor) entanglement layer is applied
        followed by a global entanglement layer connecting all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0, 1].
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")

        # Process each re-uploading/encoding layer
        for rep in range(self.reps):
            layer = rep + 1  # 1-indexed layer number
            global_pair_index = 0  # For mapping encoded pairs to qubits cyclically

            # Process each block
            for b in range(self.n_blocks):
                # Determine the slice for block b
                start_idx = b * self.block_size
                end_idx = (b + 1) * self.block_size
                block = x[start_idx:end_idx]  # block is a 1D array of length block_size (S)
                S = self.block_size
                P = self.num_pairs_per_block
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]

                # For each pair in the block (using 0-indexing for pair index i)
                for i in range(P):
                    # Compute cyclic indices with fixed shift for this layer
                    shift = (delta_b * (layer - 1))  # shift amount for block b in layer l
                    first_index = (2 * i + shift) % S
                    second_index = (2 * i + 1 + shift) % S

                    # Retrieve the corresponding features from the block
                    feature_1 = float(block[first_index])
                    feature_2 = float(block[second_index])

                    # Compute the rotation angles scaled by lambda_b and 2π
                    angle_crz = 2 * np.pi * lambda_b * feature_1
                    angle_ry = 2 * np.pi * lambda_b * feature_2

                    # Map this pair to qubits in a cyclic manner
                    target_wire = global_pair_index % self.n_qubits
                    control_wire = (global_pair_index + 1) % self.n_qubits

                    # Apply the encoding operations
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])

                    global_pair_index += 1
            
            # Apply nearest-neighbor (local) entanglement layer with periodic boundaries
            for j in range(self.n_qubits):
                next_qubit = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_qubit])

            # Apply a global entanglement layer connecting all distinct pairs of qubits
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    # Optionally skip nearest-neighbor pairs if desired; here we entangle all pairs
                    qml.CZ(wires=[j, k])
