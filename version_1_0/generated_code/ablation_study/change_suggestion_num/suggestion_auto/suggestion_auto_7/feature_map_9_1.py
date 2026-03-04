import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Stacked Hybrid Star-Ring Map with Dynamic Calibration.
    
    This feature map segments an 80-dimensional input into eight non-overlapping blocks of 10 features each and
    processes them sequentially on a fixed 10-qubit register. For each block l, the circuit performs the following:
      1. Computes a calibration function f(x^(l)) = Var(x^(l)) + Median(x^(l)).
      2. Determines scaling factors based on the block statistics:
            αₗ = c₁ · [f(x^(l)) / (maxₖ{f(x^(k))} + ε)]
            βₗ = c₂ · [f(x^(l)) / (maxₖ{f(x^(k))} + ε)]
      3. Applies a first layer of single-qubit RY rotations on all 10 qubits with angles αₗ · x_i, where x_i are the block features.
      4. Applies an intra-block CNOT ladder to entangle adjacent qubits (from qubit 0 to qubit 9).
      5. Applies a second layer of single-qubit RY rotations with angles βₗ · x_i.
    This entire block-wise encoding is stacked twice to amplify feature separations.
    
    Global entanglement is then achieved via a hybrid topology consisting of:
      - A star topology: a designated central qubit (qubit 1) is connected via CZ gates to representative qubits of each block.
      - A ring topology: the representative qubits (qubits [1,2,3,4,5,6,7,8]) are linked in a closed loop via CZ gates.
    
    Note:
      - The input vector is expected to have 80 features.
      - This implementation is designed to run on a 10-qubit simulator.
    """
    def __init__(self, n_qubits: int, c1: float = 1.0, c2: float = 1.0, epsilon: float = 1e-8) -> None:
        """Initialize the Stacked Hybrid Star-Ring Map with Dynamic Calibration feature map.

        Args:
            n_qubits (int): Number of qubits. Must be 10 for this feature map.
            c1 (float, optional): Scaling constant for the first RY rotation layer. Default is 1.0.
            c2 (float, optional): Scaling constant for the second RY rotation layer. Default is 1.0.
            epsilon (float, optional): Stability constant to avoid division by zero. Default is 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        if n_qubits != 10:
            raise ValueError("Stacked Hybrid Star-Ring Map with Dynamic Calibration requires n_qubits to be 10.")
        self.n_qubits: int = n_qubits
        self.input_dim: int = 80
        self.num_blocks: int = 8
        self.block_size: int = 10
        self.c1: float = c1
        self.c2: float = c2
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Stacked Hybrid Star-Ring Map with Dynamic Calibration.

        The circuit workflow is as follows:
          1. Reshape the 80-dimensional input into 8 blocks of 10 features each.
          2. For each block, compute the calibration function f(x^(l)) = Var(x^(l)) + Median(x^(l)), and determine scaling
             factors:
                αₗ = c₁ · [f(x^(l)) / (maxₖ{f(x^(k))} + ε)]
                βₗ = c₂ · [f(x^(l)) / (maxₖ{f(x^(k))} + ε)]
          3. Apply a block-wise encoding sequence (stacked twice):
                a. First layer: RY rotations on each qubit with angles = αₗ · feature value.
                b. Intra-block entanglement via a CNOT ladder (connecting qubits 0→1, 1→2, …, 8→9).
                c. Second layer: RY rotations on each qubit with angles = βₗ · feature value.
          4. Follow with global entanglement using a hybrid topology:
                - Star topology: Designate qubit 1 as the central node and connect it (via CZ gates) to representatives of each block
                  (using qubits [2,3,4,5,6,7,8]).
                - Ring topology: Link the representative qubits [1,2,3,4,5,6,7,8] in a closed loop via CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, got {x.shape[0]}.")

        # Reshape input into 8 blocks of 10 features
        blocks = np.reshape(x, (self.num_blocks, self.block_size))

        # Compute calibration function for each block: f(x^(l)) = Var(x^(l)) + Median(x^(l))
        block_stats = [np.var(block) + np.median(block) for block in blocks]
        max_stat = max(block_stats)

        # Stacked encoding: repeat the block-wise transformation twice
        for _ in range(2):
            # Process each block sequentially
            for l in range(self.num_blocks):
                block = blocks[l]
                stat = block_stats[l]
                
                # Dynamically compute scaling factors for this block
                alpha = self.c1 * (stat / (max_stat + self.epsilon))
                beta = self.c2 * (stat / (max_stat + self.epsilon))
                
                # First layer: apply RY rotations on each qubit using alpha scaling
                for j in range(self.block_size):
                    angle = alpha * block[j]
                    qml.RY(phi=angle, wires=[j])
                
                # Intra-block entanglement: CNOT ladder (from qubit 0 to 9)
                for j in range(self.block_size - 1):
                    qml.CNOT(wires=[j, j + 1])
                
                # Second layer: apply RY rotations on each qubit using beta scaling
                for j in range(self.block_size):
                    angle = beta * block[j]
                    qml.RY(phi=angle, wires=[j])
        
        # Global entanglement using a hybrid topology
        # Define representative qubits for each block. Here, we choose qubits [1,2,3,4,5,6,7,8] as representatives.
        representatives = [1, 2, 3, 4, 5, 6, 7, 8]
        
        # Star topology: use qubit 1 (first representative) as the central node and connect it to the others via CZ gates
        central = representatives[0]
        for rep in representatives[1:]:
            qml.CZ(wires=[central, rep])
        
        # Ring topology: connect the representatives in a closed loop
        for i in range(len(representatives) - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
