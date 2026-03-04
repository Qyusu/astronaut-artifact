import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# This implementation of the Multi-Scale Enhanced Dual Entanglement Map with Global Inter-Block Coupling
# provides two modes of operation. When the flag 'global_entanglement' is set to True, it is assumed that
# the device has enough wires to encode all blocks in parallel (i.e. total_wires = n_blocks * block_size),
# and an additional global entangling layer is applied on the representative (first) qubit of each block.
# Otherwise (default), the blocks are processed sequentially on the same set of wires (n_qubits),
# which is suitable for execution on a 10-qubit simulator. In this sequential mode the global entanglement
# layer is omitted since the representative qubits are not stored separately.


class SeedFeatureMap(BaseFeatureMap):
    """Multi-Scale Enhanced Dual Entanglement Map with Global Inter-Block Coupling.

    This quantum feature map first divides the 80-dimensional normalized input vector into blocks. Each block
    (of size equal to the number of qubits, e.g. 10) is processed as follows:
      S1:  Data encoding sublayer where each qubit is sequentially rotated with R_Z and R_X with angles π·x_i.
      U_local: A local entanglement layer using a circular nearest-neighbor CNOT pattern.
      P:   A fixed permutation applied via SWAP gates to rearrange the qubit order within the block.
      S2:  A second data re-uploading sublayer using the same rotation gates.
      U_star: A star-pattern entanglement layer connecting the first qubit (hub) to all other qubits in the block.
    Optionally, when operating in parallel (global_entanglement=True), the blocks are encoded on disjoint sets of wires
    and a final global entanglement layer U_global is applied on the representative qubits (the first qubit of each block)
    using a star connectivity.

    Note:
      - In sequential mode (global_entanglement=False, default), the same physical qubits are reused for each block,
        which is compatible with a 10-qubit simulator.
      - In global mode (global_entanglement=True), it is assumed that the total number of wires available is equal to
        (n_blocks * n_qubits), where n_blocks = input_dimension / n_qubits.

    Hyperparameters:
      n_qubits: Number of qubits per block (e.g. 10).
      global_entanglement: Whether to use the global inter-block entangling layer (default False).
      permutation_P: A fixed permutation for mid-layer reordering. If None and n_qubits==10, a default cyclic
                     permutation [1,2,...,9,0] is used.
    """

    def __init__(self, n_qubits: int, global_entanglement: bool = False, permutation_P: list = None) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits per block. For an 80-dimensional input and 10-qubit blocks, n_qubits should be 10.
            global_entanglement (bool): If True, encode blocks in parallel and apply a global entangling layer across blocks.
                                        If False (default), blocks are processed sequentially on the same qubits.
            permutation_P (list): A fixed permutation for the mid-layer. If None and n_qubits==10, default is [1,2,...,9,0].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.global_entanglement: bool = global_entanglement

        # Default permutation for mid-layer (P) if not provided
        if permutation_P is None:
            if n_qubits == 10:
                # A cyclic permutation: qubit 0 -> position 1, 1 -> position 2, ..., 9 -> position 0
                self.permutation_P = list(range(1, n_qubits)) + [0]
            else:
                self.permutation_P = list(range(n_qubits))
        else:
            self.permutation_P = permutation_P

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Multi-Scale Enhanced Dual Entanglement Map with Global Inter-Block Coupling.

        The 80-dimensional normalized input vector is divided into blocks of size 'n_qubits'. For each block l:
          S1:         Apply R_Z(π * x_i) followed by R_X(π * x_i) on each qubit using the block’s feature values.
          U_local:    Apply a circular CNOT entanglement (nearest-neighbor, with wrap-around).
          P:          Apply a fixed permutation (via SWAP gates) to reorder the qubits.
          S2:         Re-upload the same data using R_Z and R_X rotations.
          U_star:     Apply a star entanglement by using CNOT from the first qubit to all others in the block.
        Optionally, in parallel mode, a final U_global layer applies a star-pattern entanglement among the representative
        qubits (first qubit of each block).

        Args:
            x (np.ndarray): Input data of shape (80,), with each element normalized to [0, 1].
        """
        # Check that input dimension is a multiple of n_qubits
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits
        
        if self.global_entanglement:
            # Parallel encoding: each block is encoded on its own disjoint set of wires.
            # It is assumed that the total number of wires available equals (n_blocks * self.n_qubits).
            for block in range(n_blocks):
                # Determine the set of wires for the current block
                block_wires = list(range(block * self.n_qubits, (block + 1) * self.n_qubits))
                # Extract features for the block
                block_features: np.ndarray = x[block * self.n_qubits : (block + 1) * self.n_qubits]

                # --- Sublayer S1: Data encoding ---
                for idx in range(self.n_qubits):
                    angle: float = np.pi * float(block_features[idx])
                    qml.RZ(phi=angle, wires=[block_wires[idx]])
                    qml.RX(phi=angle, wires=[block_wires[idx]])

                # --- Local Entanglement U_local: Circular CNOTs ---
                for idx in range(self.n_qubits):
                    target = (idx + 1) % self.n_qubits
                    qml.CNOT(wires=[block_wires[idx], block_wires[target]])

                # --- Mid-Layer Permutation P: Reorder qubits via SWAP gates ---
                self.apply_permutation(block_offset=block * self.n_qubits)

                # --- Sublayer S2: Data re-uploading ---
                for idx in range(self.n_qubits):
                    angle: float = np.pi * float(block_features[idx])
                    qml.RZ(phi=angle, wires=[block_wires[idx]])
                    qml.RX(phi=angle, wires=[block_wires[idx]])

                # --- Star Entanglement U_star: Connect first qubit (hub) to all others ---
                hub = block_wires[0]
                for idx in range(1, self.n_qubits):
                    qml.CNOT(wires=[hub, block_wires[idx]])

            # --- Global Entanglement U_global: Star pattern among representative qubits ---
            # Representative qubits are chosen as the first qubit of each block
            rep_wires = [block * self.n_qubits for block in range(n_blocks)]
            # Apply CNOT from the first representative to every other representative
            for wire in rep_wires[1:]:
                qml.CNOT(wires=[rep_wires[0], wire])

        else:
            # Sequential encoding: process each block one after the other on the same set of wires (0 to n_qubits-1)
            # In this mode, the global entanglement layer is omitted since the representative qubit is reused.
            for block in range(n_blocks):
                # Extract features for the current block
                block_features: np.ndarray = x[block * self.n_qubits : (block + 1) * self.n_qubits]

                # --- Sublayer S1: Data encoding ---
                for idx in range(self.n_qubits):
                    angle: float = np.pi * float(block_features[idx])
                    qml.RZ(phi=angle, wires=[idx])
                    qml.RX(phi=angle, wires=[idx])

                # --- Local Entanglement U_local: Circular CNOTs ---
                for idx in range(self.n_qubits):
                    target = (idx + 1) % self.n_qubits
                    qml.CNOT(wires=[idx, target])

                # --- Mid-Layer Permutation P: Reorder qubits via SWAP gates ---
                self.apply_permutation(block_offset=0)

                # --- Sublayer S2: Data re-uploading ---
                for idx in range(self.n_qubits):
                    angle: float = np.pi * float(block_features[idx])
                    qml.RZ(phi=angle, wires=[idx])
                    qml.RX(phi=angle, wires=[idx])

                # --- Star Entanglement U_star: Connect first qubit (hub) to all others ---
                for idx in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, idx])

    def apply_permutation(self, block_offset: int) -> None:
        """Apply the fixed permutation P on the qubits of a block via SWAP gates.

        The permutation P (self.permutation_P) is a list of length n_qubits that defines the new positions for the
        qubits in the block. That is, the qubit at position i will be moved to position permutation_P[i].
        The permutation is decomposed into cycles and implemented using SWAP gates on the wires offset by block_offset.

        Args:
            block_offset (int): The starting wire index for the current block.
        """
        n = self.n_qubits
        visited = [False] * n
        for i in range(n):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = self.permutation_P[j]
                # For a cycle of length k, perform (k - 1) SWAP operations
                if len(cycle) > 1:
                    for k in range(1, len(cycle)):
                        qml.SWAP(wires=[block_offset + cycle[0], block_offset + cycle[k]])
