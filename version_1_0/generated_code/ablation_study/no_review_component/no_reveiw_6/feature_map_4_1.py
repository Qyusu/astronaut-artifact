import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# This implementation defines the Mixed-Axis Triple Re-uploading Map which processes an 80-dimensional input
# divided into 8 blocks, each encoded into a 10-qubit register. For every block, the circuit applies:
#   S1: First encoding using RZ then RX rotations (angle = π · x_i)
#   U_local: A circular nearest-neighbor entanglement via CNOT chain
#   S2: Second encoding using RX then RY rotations
#   P:  A fixed permutation of the qubits (applied via SWAP gates) to scramble the qubit order
#   U_star: A star entanglement layer using CNOT gates from a designated hub (qubit 0) to all others
#   S3: Third encoding using RY then RZ rotations
#   U_all: A global entanglement via all-to-all CNOT gates connecting every pair of qubits
# An optional scaling factor can be applied to the rotation angles. The circuit applies these operations
# sequentially for each block of 10 input features, yielding a rich feature map.


class SeedFeatureMap(BaseFeatureMap):
    """Mixed-Axis Triple Re-uploading Map quantum feature map.

    The feature map decomposes an 80-dimensional normalized input into 8 blocks that are sequentially
    mapped onto a 10-qubit register. For each block, the following operations are applied in order:
      S1:  Encode data with RZ(π·x) and RX(π·x).
      U_local: Circular nearest-neighbor entanglement using CNOT gates.
      S2:  Re-upload data with RX(π·x) and RY(π·x).
      P:   Apply a fixed, non-trainable permutation to scramble qubit order.
      U_star: Star entanglement connecting qubit 0 (hub) to all other qubits via CNOTs.
      S3:  Final encoding using RY(π·x) and RZ(π·x).
      U_all: Global all-to-all entanglement using CNOT gates on every pair of qubits.
    
    Args:
        n_qubits (int): Number of qubits per block (should be 10 for an 80-dimensional input divided into 8 blocks).
        scaling (float): A non-trainable scaling factor applied to the rotation angles (default is 1.0).
        permutation_P (list): A fixed permutation for scrambling qubits in stage P. If None and n_qubits==10,
                              defaults to [1, 3, 5, 7, 9, 0, 2, 4, 6, 8].
    """

    def __init__(self, n_qubits: int, scaling: float = 1.0, permutation_P: list = None) -> None:
        """Initialize the Mixed-Axis Triple Re-uploading Map feature map.

        Args:
            n_qubits (int): Number of qubits per block (recommended 10 for an 80-dimensional input).
            scaling (float): Scaling factor for rotation angles (default is 1.0).
            permutation_P (list): Fixed permutation of qubit indices for stage P. 
                                  Defaults to [1, 3, 5, 7, 9, 0, 2, 4, 6, 8] for n_qubits=10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling

        if permutation_P is None:
            if self.n_qubits == 10:
                # A default non-trivial permutation for 10 qubits
                self.permutation_P = [1, 3, 5, 7, 9, 0, 2, 4, 6, 8]
            else:
                self.permutation_P = list(range(n_qubits))  # Identity permutation for other sizes
        else:
            self.permutation_P = permutation_P

    def feature_map(self, x: np.ndarray) -> None:
        """Create the circuit for the Mixed-Axis Triple Re-uploading Map feature map.

        The 80-dimensional normalized input vector is divided into blocks of size 'n_qubits'. For each block, the following
        stages are executed sequentially:
          S1:  Each qubit is rotated by RZ and RX with angles π * scaling * x_i.
          U_local: A circular nearest-neighbor CNOT chain is applied.
          S2:  Each qubit is re-encoded using RX and RY rotations.
          P:   A fixed permutation (via SWAP gates) scrambles the qubit ordering.
          U_star: A star entanglement layer connects the hub (qubit 0) to all others using CNOT gates.
          S3:  Each qubit is encoded with RY and RZ rotations.
          U_all: Global entanglement via all-to-all CNOT gates is applied.

        Args:
            x (np.ndarray): Input data of shape (80,), with values normalized to [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits

        # Process each block sequentially on the same set of qubits
        for block in range(n_blocks):
            # Extract the features for the current block
            block_features: np.ndarray = x[block * self.n_qubits:(block + 1) * self.n_qubits]

            # --- Stage S1: First Encoding (RZ followed by RX) ---
            for j in range(self.n_qubits):
                angle: float = np.pi * self.scaling * float(block_features[j])
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])

            # --- U_local: Local Entanglement via a Circular Nearest-Neighbor CNOT Chain ---
            for j in range(self.n_qubits):
                target: int = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # --- Stage S2: Second Encoding (RX followed by RY) ---
            for j in range(self.n_qubits):
                angle: float = np.pi * self.scaling * float(block_features[j])
                qml.RX(phi=angle, wires=[j])
                qml.RY(phi=angle, wires=[j])

            # --- P: Fixed Permutation of Qubits ---
            self.apply_permutation(perm=self.permutation_P, block_offset=0)

            # --- U_star: Star Entanglement (CNOT from hub qubit to all others) ---
            hub: int = 0  # Using qubit 0 as the hub
            for j in range(1, self.n_qubits):
                qml.CNOT(wires=[hub, j])

            # --- Stage S3: Third Encoding (RY followed by RZ) ---
            for j in range(self.n_qubits):
                angle: float = np.pi * self.scaling * float(block_features[j])
                qml.RY(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])

            # --- U_all: Global All-to-All Entanglement via CNOT Gates ---
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.CNOT(wires=[j, k])

    def apply_permutation(self, perm: list, block_offset: int) -> None:
        """Apply a fixed permutation to the qubits using SWAP gates via cycle decomposition.

        Args:
            perm (list): A permutation list of length n_qubits specifying the new ordering of qubits.
            block_offset (int): An offset added to qubit indices (useful for parallel encoding).
        """
        n: int = self.n_qubits
        visited = [False] * n
        for i in range(n):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = perm[j]
                # For a cycle with k elements, perform (k - 1) SWAP operations
                if len(cycle) > 1:
                    for idx in range(1, len(cycle)):
                        qml.SWAP(wires=[block_offset + cycle[0], block_offset + cycle[idx]])
