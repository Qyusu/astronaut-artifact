import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveCyclicPairingWithPeriodicGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Adaptive Cyclic Pairing with Periodic Global Entanglement feature map.

    This feature map partitions an 80-dimensional input vector (with features normalized in [0, 1])
    into disjoint blocks. For example, with B = 4, each block contains 20 features. For each block b,
    an adaptive cyclic shift δ_b and a block-specific scaling factor λ_b (both determined offline
    via robust statistical methods) are used to modulate the encoding. In each layer l (l = 1, ..., L),
    within block b (of size S), the features are paired as follows:

      For pair index i (with i = 0, 1, ..., P-1, and where P = S/2),
          first_index  = (2 * i + δ_b * (l - 1)) mod S
          second_index = (2 * i + 1 + δ_b * (l - 1)) mod S

    The rotation angles for the pair are computed as:
          angle_1 = 2π · λ_b · (feature at first_index)
          angle_2 = 2π · λ_b · (feature at second_index)

    Each pair is encoded by applying a controlled-Rz rotation (with angle_1) followed by an Ry rotation (with angle_2),
    and the pairs from all blocks are mapped onto qubits in a cyclic manner. After encoding, a uniform nearest-
    neighbor (local) entanglement layer is applied using CZ gates with periodic boundary conditions. In addition,
    a global entanglement layer is applied every m layers to interlink qubits across blocks, thereby capturing
    long-range correlations.

    Hyperparameters:
      n_qubits    (int): Number of qubits available in the simulator. Default is 10.
      reps        (int): Number of encoding (re-uploading) layers. Default is 2.
      n_blocks    (int): Number of disjoint blocks to partition the input. Default is 4.
      delta_list  (List[int]): List of cyclic shift constants δ_b for each block. Default is [1, 1, 1, 1].
      scaling_list(List[float]): List of scaling factors λ_b for each block. Default is [1.0, 1.0, 1.0, 1.0].
      global_every(int): Frequency (in layers) at which to apply the additional global entanglement layer. Default is 2.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, n_blocks: int = 4, delta_list: list = None, scaling_list: list = None, global_every: int = 2) -> None:
        """Initialize the Adaptive Cyclic Pairing with Periodic Global Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of encoding layers. Default is 2.
            n_blocks (int, optional): Number of disjoint blocks for partitioning the input. Default is 4.
            delta_list (List[int], optional): List of cyclic shift constants δ_b for each block. Defaults to [1]*n_blocks.
            scaling_list (List[float], optional): List of scaling factors λ_b for each block. Defaults to [1.0]*n_blocks.
            global_every (int, optional): Frequency (in layers) to apply a global entanglement layer. Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.n_blocks = n_blocks
        self.input_size = 80
        if self.input_size % self.n_blocks != 0:
            raise ValueError(f"n_blocks must evenly divide {self.input_size}.")
        self.block_size = self.input_size // self.n_blocks  # S
        if self.block_size % 2 != 0:
            raise ValueError("Each block must have an even number of features to form pairs.")
        self.num_pairs_per_block = self.block_size // 2  # P
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == n_blocks else [1] * n_blocks
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == n_blocks else [1.0] * n_blocks
        self.global_every = global_every

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Cyclic Pairing with Periodic Global Entanglement feature map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0, 1].
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")

        # Partition the input vector into n_blocks disjoint blocks
        blocks = [x[i * self.block_size : (i + 1) * self.block_size] for i in range(self.n_blocks)]

        # Loop over each encoding layer (layers are 1-indexed)
        for rep in range(self.reps):
            layer = rep + 1
            global_pair_index = 0  # For cyclic mapping of pairs to qubits

            # Process each block
            for b in range(self.n_blocks):
                block = blocks[b]
                S = self.block_size
                P = self.num_pairs_per_block
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                # Compute cyclic shift for this block in the current layer
                shift = (delta_b * (layer - 1)) % S

                for i in range(P):
                    # Determine the pair indices within the block using cyclic pairing
                    first_index = (2 * i + shift) % S
                    second_index = (2 * i + 1 + shift) % S

                    feature1 = float(block[first_index])
                    feature2 = float(block[second_index])

                    # Compute rotation angles scaled by λ_b and 2π
                    angle_crz = 2 * np.pi * lambda_b * feature1
                    angle_ry = 2 * np.pi * lambda_b * feature2

                    # Map this pair onto available qubits cyclically
                    target_wire = global_pair_index % self.n_qubits
                    control_wire = (global_pair_index + 1) % self.n_qubits

                    # Apply encoding operations
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])

                    global_pair_index += 1

            # Apply local nearest-neighbor entanglement (periodic boundary conditions)
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])

            # Apply a global entanglement layer every 'global_every' layers to interlink qubits across blocks
            if layer % self.global_every == 0:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
