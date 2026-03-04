import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedLayeredBlockRotationFeatureMap(BaseFeatureMap):
    """
    Optimized Layered Block Rotation with Interleaved Global Entanglement Feature Map.

    This feature map encodes an 80-dimensional input (obtained from PCA reduction) into a 10-qubit circuit.
    The encoding procedure is as follows:
      1. The 80 input features are divided into 8 blocks of 10 features each.
      2. For each block:
           a. Each feature is scaled by 2π and embedded into the quantum state space using an RY rotation on a corresponding qubit.
           b. A fixed CNOT ladder is applied across adjacent qubits to establish local (intra-block) entanglement.
           c. An interleaved cross-entanglement layer is applied using CZ gates; the specific CZ pattern alternates between two
              configurations: U_crossA for odd-indexed blocks and U_crossB for even-indexed blocks.
      3. After processing all blocks, a global entanglement layer (U_final) is applied using a fixed CZ connectivity pattern
         that entangles selected pairs of qubits across the entire register.
      4. Finally, a post-processing unitary layer (U_post) is applied, consisting of fixed RZ rotations on each qubit with
         predetermined angles, to optimize the interference pattern in the measurement basis.

    The circuit is designed for a 10-qubit simulator, hence the input must have 80 features (8 blocks x 10 features).
    """

    def __init__(self, n_qubits: int, scale_factor: float = 2 * np.pi, seed: int = 0, post_angles: np.ndarray = None) -> None:
        """Initialize the Optimized Layered Block Rotation feature map.

        Args:
            n_qubits (int): Number of qubits. This feature map is designed for 10 qubits.
            scale_factor (float, optional): Scaling factor to map the normalized features to rotation angles. Defaults to 2π.
            seed (int, optional): Seed for reproducibility in any randomized component. Defaults to 0.
            post_angles (np.ndarray, optional): Fixed angles for the final U_post layer. If not provided, default angles will be used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale_factor: float = scale_factor

        if self.n_qubits != 10:
            raise ValueError("OptimizedLayeredBlockRotationFeatureMap is designed for 10 qubits.")

        # Define the interleaved cross-entanglement patterns
        # U_crossA: applied to odd-indexed blocks (1st, 3rd, etc.)
        self.crossA = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
        # U_crossB: applied to even-indexed blocks (2nd, 4th, etc.)
        self.crossB = [(0, 9), (1, 2), (3, 4), (5, 6), (7, 8)]

        # Define global entanglement pattern U_final as a list of qubit pairs for CZ operations
        self.global_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]

        # Define the U_post layer angles for each qubit (for RZ rotations)
        if post_angles is None:
            # Default fixed angles (could be derived from offline calibration)
            self.theta_post = np.array([0.1 * (i + 1) for i in range(self.n_qubits)])
        else:
            if len(post_angles) != self.n_qubits:
                raise ValueError("post_angles must have length equal to n_qubits")
            self.theta_post = post_angles

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        The quantum circuit encodes the 80-dimensional input x through a layered sequence of rotations and entangling gates:
          - The input is partitioned into 8 blocks of 10 features.
          - For each block:
              1. Each qubit undergoes an RY rotation with angle = 2π * feature_value (embedding the block's features).
              2. A fixed CNOT ladder (from qubit 0 to 9) induces local entanglement within the block.
              3. An interleaved cross-entanglement layer is applied via CZ gates; the pattern alternates between U_crossA and U_crossB
                 for odd- and even-indexed blocks, respectively.
          - After processing all blocks, a global entanglement layer U_final is applied using a predetermined CZ connectivity
            pattern.
          - Finally, a U_post layer comprising fixed RZ rotations with preset angles is applied to optimize the measurement basis.

        Args:
            x (np.ndarray): Input data vector with 80 features (shape: (80,)).
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features (shape (80,)).")

        num_blocks = 8
        block_size = 10

        # Process each block sequentially
        for block in range(num_blocks):
            # Step 1: Embed the block's features with RY rotations
            for qubit in range(self.n_qubits):
                feature_index = block * block_size + qubit
                angle = self.scale_factor * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])

            # Step 2: Apply a CNOT ladder to induce local entanglement within the block
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

            # Step 3: Apply the interleaved cross-entanglement layer using CZ gates
            # Use U_crossA for odd-indexed blocks and U_crossB for even-indexed blocks
            if (block + 1) % 2 == 1:
                for pair in self.crossA:
                    qml.CZ(wires=list(pair))
            else:
                for pair in self.crossB:
                    qml.CZ(wires=list(pair))

        # Step 4: Apply the global entanglement layer U_final
        for pair in self.global_pairs:
            qml.CZ(wires=list(pair))

        # Step 5: Apply the final U_post layer as a product of RZ rotations with preset angles
        for qubit in range(self.n_qubits):
            qml.RZ(phi=self.theta_post[qubit], wires=[qubit])
