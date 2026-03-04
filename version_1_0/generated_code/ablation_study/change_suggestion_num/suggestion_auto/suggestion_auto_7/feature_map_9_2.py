import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Reordered Dual-Layer Hybrid Star-Ring Map feature map.
    
    This feature map splits the 80-dimensional input into eight non-overlapping blocks of 10 features each. A fixed, offline computed
    permutation reorders these blocks in descending order based on their variance, which serves as a measure of their discriminative power.
    For each block in the reordered sequence, two layers of RY rotations are applied. The first layer uses angles
    \( \alpha_l = c_1 \cdot \frac{\mathrm{Var}(x^{(l)})}{\max_{k}\{\mathrm{Var}(x^{(k)})\}+\epsilon} \) and the second layer uses
    \( \beta_l = c_2 \cdot \frac{\mathrm{Var}(x^{(l)})}{\max_{k}\{\mathrm{Var}(x^{(k)})\}+\epsilon} \), with an intra-block CNOT ladder inserted between them.
    Global entanglement is then established via a hybrid topology: first a star topology connecting a central representative qubit
    to all other representatives, followed by a ring topology linking these representatives in a closed loop.
    
    Note:
      - The input vector is expected to have 80 features.
      - This implementation is intended for a 10-qubit simulator.
    """
    def __init__(self, n_qubits: int, c1: float = 1.0, c2: float = 1.0, epsilon: float = 1e-8) -> None:
        """Initialize the Reordered Dual-Layer Hybrid Star-Ring Map feature map.
        
        Args:
            n_qubits (int): Number of qubits. Must be 10 for this feature map.
            c1 (float, optional): Scaling constant for the first RY rotation layer. Default is 1.0.
            c2 (float, optional): Scaling constant for the second RY rotation layer. Default is 1.0.
            epsilon (float, optional): Stabilizing term to prevent division by zero. Default is 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        if n_qubits != 10:
            raise ValueError("Reordered Dual-Layer Hybrid Star-Ring Map requires n_qubits to be 10.")
        
        self.n_qubits: int = n_qubits
        self.input_dim: int = 80
        self.num_blocks: int = 8
        self.block_size: int = 10
        self.c1: float = c1
        self.c2: float = c2
        self.epsilon: float = epsilon
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Reordered Dual-Layer Hybrid Star-Ring Map feature map.
        
        Steps:
          1. Reshape the 80-dimensional input into 8 blocks of 10 features each.
          2. Compute the variance for each block and reorder the blocks in descending order based on variance.
          3. For each block in the reordered sequence:
             - Compute scaling factors: 
                   \( \alpha = c_1 \cdot \frac{\mathrm{Var}(x^{(l)})}{\max_{k}\{\mathrm{Var}(x^{(k)})\}+\epsilon} \) and 
                   \( \beta = c_2 \cdot \frac{\mathrm{Var}(x^{(l)})}{\max_{k}\{\mathrm{Var}(x^{(k)})\}+\epsilon} \).
             - Apply a first layer of RY rotations on each qubit with angle \( \alpha \cdot x_{i} \) (for the 10 features in the block).
             - Apply an intra-block CNOT ladder to entangle qubits sequentially (qubit 0 to 1, 1 to 2, ..., 8 to 9).
             - Apply a second layer of RY rotations on each qubit with angle \( \beta \cdot x_{i} \).
          4. Apply a global entangling operation using a hybrid star-ring topology:
             - Star topology: Connect the central representative qubit to all other representative qubits via CZ gates.
             - Ring topology: Connect the representative qubits in a closed loop using CZ gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, got {x.shape[0]}.")
        
        # Reshape input into 8 blocks of 10 features each
        blocks = np.reshape(x, (self.num_blocks, self.block_size))

        # Compute variance for each block
        block_vars = [np.var(block) for block in blocks]
        max_var = max(block_vars)

        # Determine the permutation: sort block indices in descending order of variance
        permutation = np.argsort(block_vars)[::-1]

        # Process each block in the reordered sequence
        for idx in permutation:
            block = blocks[idx]
            var_val = block_vars[idx]
            alpha = self.c1 * (var_val / (max_var + self.epsilon))
            beta = self.c2 * (var_val / (max_var + self.epsilon))
            
            # First layer: apply RY rotations on each qubit with angle = alpha * feature value
            for j in range(self.block_size):
                angle = alpha * block[j]
                qml.RY(phi=angle, wires=[j])
            
            # Intra-block entanglement: apply a CNOT ladder connecting qubits 0 -> 1, 1 -> 2, ..., 8 -> 9
            for j in range(self.block_size - 1):
                qml.CNOT(wires=[j, j + 1])
            
            # Second layer: apply RY rotations on each qubit with angle = beta * feature value
            for j in range(self.block_size):
                angle = beta * block[j]
                qml.RY(phi=angle, wires=[j])
        
        # Global entanglement using the hybrid star-ring topology
        # Assign representative qubits for the reordered blocks; here we use qubits 1 through 8
        representatives = [1, 2, 3, 4, 5, 6, 7, 8]
        
        # Star topology: use the first representative as the central node and connect it to others
        central = representatives[0]
        for rep in representatives[1:]:
            qml.CZ(wires=[central, rep])
        
        # Ring topology: connect the representatives in a closed loop
        for i in range(len(representatives) - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
