import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveCyclicPairingWithPeriodicGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Adaptive Cyclic Pairing with Periodic Global Entanglement feature map.

    This feature map implements a hybrid local-global entanglement strategy using adaptive cyclic pairing.
    The 80-dimensional input vector (with features normalized to [0, 1]) is partitioned into B disjoint blocks.
    For example, with B = 4, each block contains S = 20 features. For each block b, an adaptive cyclic shift δ_b and
    a scaling factor λ_b (both computed offline via robust statistical methods) are used to modulate the encoding.

    In each encoding layer l (l = 1, ..., L), within block b, the features are paired in a fixed order that is
    cyclically shifted by δ_b. In one-indexed notation the pairing is expressed as
        ( x_{b,((2i-1 + δ_b*(l-1)) mod S)+1}, x_{b,((2i + δ_b*(l-1)) mod S)+1} )
    where S is the block size and i = 1,...,P with P = S/2. Converting to 0-indexed notation, the pair for
    pair index i (where i = 0, 1, …, P-1) in block b is given by:
        first_index  = (2*i     + δ_b*(l-1)) mod S
        second_index = (2*i + 1 + δ_b*(l-1)) mod S
    The corresponding rotation angles are computed as:
        angle_1 = 2π · λ_b · (feature at first_index)
        angle_2 = 2π · λ_b · (feature at second_index)
    and the pair is encoded by applying a controlled-Rz rotation with angle_1 followed by an Ry rotation with angle_2.

    The encoded pairs from all blocks are mapped onto the available qubits in a cyclic manner according to a global
    pair index:
          target_wire  = (global_pair_index) mod n_qubits
          control_wire = (global_pair_index + 1) mod n_qubits

    After the encoding step in each layer, a uniform nearest-neighbor entanglement layer is applied using CZ gates
    with periodic (cyclic) boundary conditions to reinforce local correlations. Additionally, every third layer (i.e.,
    when l mod 3 == 0) an extra global entanglement layer is applied to interconnect qubits from different blocks,
    thereby capturing long-range, inter-block correlations.

    Hyperparameters:
      n_qubits     (int): Number of qubits in the simulator. Default is 10.
      reps         (int): Number of encoding (re-uploading) layers, L. Default is 3.
      n_blocks     (int): Number of disjoint blocks for partitioning the input vector. Default is 4.
      delta_list   (List[int]): List of cyclic shift constants δ_b for each block b. Default is [1, 1, 1, 1].
      scaling_list (List[float]): List of scaling factors λ_b for each block b. Default is [1.0, 1.0, 1.0, 1.0].
      global_every (int): Frequency (in layers) to apply the additional global entanglement layer. Default is 3.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 3, n_blocks: int = 4, delta_list: list = None, scaling_list: list = None, global_every: int = 3) -> None:
        """Initialize the Adaptive Cyclic Pairing with Periodic Global Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of encoding layers. Default is 3.
            n_blocks (int, optional): Number of disjoint blocks to partition the input vector. Default is 4.
            delta_list (List[int], optional): List of cyclic shift constants for each block. If not provided, defaults to [1]*n_blocks.
            scaling_list (List[float], optional): List of scaling factors for each block. If not provided, defaults to [1.0]*n_blocks.
            global_every (int, optional): Frequency (in layers) to apply the global entanglement layer. Default is 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.n_blocks = n_blocks
        self.input_size = 80  # Fixed input dimension
        if self.input_size % self.n_blocks != 0:
            raise ValueError(f"n_blocks must evenly divide {self.input_size}.")
        self.block_size = self.input_size // self.n_blocks  # S, e.g., 20 if n_blocks=4
        if self.block_size % 2 != 0:
            raise ValueError("Each block must contain an even number of features to form pairs.")
        self.num_pairs_per_block = self.block_size // 2  # P, e.g., 10 pairs per block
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

        # Loop over each encoding layer (l = 1, ..., reps)
        for rep in range(self.reps):
            layer = rep + 1  # 1-indexed layer number
            global_pair_index = 0  # For cyclic mapping of pairs to qubits

            # Process each block
            for b in range(self.n_blocks):
                block = blocks[b]
                S = self.block_size
                P = self.num_pairs_per_block
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                # Compute cyclic shift for block b in the current layer
                shift = (delta_b * (layer - 1)) % S

                for i in range(P):
                    # Determine the indices within the block using cyclic pairing
                    first_index = (2 * i + shift) % S
                    second_index = (2 * i + 1 + shift) % S

                    feature1 = float(block[first_index])
                    feature2 = float(block[second_index])

                    # Compute rotation angles scaled by λ_b and 2π
                    angle_crz = 2 * np.pi * lambda_b * feature1
                    angle_ry = 2 * np.pi * lambda_b * feature2

                    # Map the pair onto available qubits cyclically
                    target_wire = global_pair_index % self.n_qubits
                    control_wire = (global_pair_index + 1) % self.n_qubits

                    # Apply the encoding operations
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])

                    global_pair_index += 1

            # Apply local (nearest-neighbor) entanglement layer with periodic boundaries
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])

            # Every 'global_every' layers, apply a global entanglement layer to interlink all qubits
            if layer % self.global_every == 0:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
