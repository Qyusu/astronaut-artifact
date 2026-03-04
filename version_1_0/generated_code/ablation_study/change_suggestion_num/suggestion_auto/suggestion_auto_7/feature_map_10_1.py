import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Stacked Triple-Pass Hybrid Star-Ring Map with IQR Calibration feature map.
    
    This feature map splits the 80-dimensional PCA-reduced input into eight sequential, non-overlapping blocks of 10 features each.
    Each block is encoded three times (triple pass) on a fixed 10-qubit register using a dual-layer scheme.
    In each pass for a given block, a first layer of RY rotations is applied using angles based on a fixed, linear calibration
    function f(x^(l)) = Var(x^(l)) + Median(x^(l)) + IQR(x^(l)), followed by an intra-block CNOT ladder, and then a second
    set of RY rotations with similarly computed angles. The calibration values are normalized by the maximum value across all
    blocks (with a small epsilon added for numerical stability). Global entanglement is established via a hybrid star-ring
    topology: a star configuration (connecting a designated central representative qubit to the others) is applied first,
    followed by a ring configuration that fuses the representative qubits in a closed loop.
    
    Note:
      - The input vector is expected to have 80 features (PCA-reduced).
      - This implementation is intended for a 10-qubit simulator.
    """
    def __init__(self, n_qubits: int, c1: float = 1.0, c2: float = 1.0, epsilon: float = 1e-8, num_passes: int = 3) -> None:
        """Initialize the Stacked Triple-Pass Hybrid Star-Ring Map with IQR Calibration feature map.
        
        Args:
            n_qubits (int): Number of qubits. Must be 10 for this feature map.
            c1 (float, optional): Scaling constant for the first RY rotation layer. Default is 1.0.
            c2 (float, optional): Scaling constant for the second RY rotation layer. Default is 1.0.
            epsilon (float, optional): Small constant to avoid division by zero. Default is 1e-8.
            num_passes (int, optional): Number of encoding repetitions (passes). Default is 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        if n_qubits != 10:
            raise ValueError("Stacked Triple-Pass Hybrid Star-Ring Map requires exactly 10 qubits.")
        
        self.n_qubits: int = n_qubits
        self.input_dim: int = 80
        self.num_blocks: int = 8
        self.block_size: int = 10
        self.c1: float = c1
        self.c2: float = c2
        self.epsilon: float = epsilon
        self.num_passes: int = num_passes
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Stacked Triple-Pass Hybrid Star-Ring Map with IQR Calibration feature map.
        
        The encoding process consists of the following steps:
          1. Reshape the 80-dimensional input into 8 sequential blocks of 10 features each.
          2. For each block, compute the calibration value f(x^(l)) = Var(x^(l)) + Median(x^(l)) + IQR(x^(l)),
             where IQR is computed as the difference between the 75th and 25th percentiles.
          3. Normalize the calibration values by dividing each by the maximum calibration value across blocks plus epsilon,
             and compute scaling factors:
                   alpha_l = c1 * f(x^(l)) / (max_k{f(x^(k))} + epsilon)
                   beta_l  = c2 * f(x^(l)) / (max_k{f(x^(k))} + epsilon)
          4. Perform a triple pass over the blocks. In each pass for block l:
             a. Apply a first layer of RY rotations on all 10 qubits using angles = alpha_l * feature value.
             b. Apply an intra-block CNOT ladder to entangle the qubits sequentially (qubit 0 -> 1, 1 -> 2, ..., 8 -> 9).
             c. Apply a second layer of RY rotations on all 10 qubits using angles = beta_l * feature value.
          5. Apply a global entangling operation using a hybrid topology:
             - Star topology: Connect a designated central representative qubit to the representative qubits of each block via CZ gates.
             - Ring topology: Fuse the representative qubits in a closed ring via CZ gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, got {x.shape[0]}.")
        
        # Reshape the input into 8 blocks of 10 features each
        blocks = np.reshape(x, (self.num_blocks, self.block_size))
        
        # Precompute calibration values for each block: f = Var + Median + IQR
        calibrations = []
        for block in blocks:
            var_val = np.var(block)
            median_val = np.median(block)
            iqr_val = np.percentile(block, 75) - np.percentile(block, 25)
            calibration = var_val + median_val + iqr_val
            calibrations.append(calibration)
        
        max_calibration = max(calibrations)
        
        # Compute scaling factors for each block
        alpha_list = []
        beta_list = []
        for cal in calibrations:
            alpha_list.append(self.c1 * cal / (max_calibration + self.epsilon))
            beta_list.append(self.c2 * cal / (max_calibration + self.epsilon))
        
        # Stacked triple-pass encoding over the blocks
        for _ in range(self.num_passes):
            for l in range(self.num_blocks):
                block = blocks[l]
                alpha = alpha_list[l]
                beta = beta_list[l]
                
                # First layer: Apply RY rotations with angle = alpha * feature value
                for j in range(self.block_size):
                    angle = alpha * block[j]
                    qml.RY(phi=angle, wires=[j])
                
                # Intra-block entanglement: Apply a CNOT ladder (qubit 0 -> 1, 1 -> 2, ..., 8 -> 9)
                for j in range(self.block_size - 1):
                    qml.CNOT(wires=[j, j + 1])
                
                # Second layer: Apply RY rotations with angle = beta * feature value
                for j in range(self.block_size):
                    angle = beta * block[j]
                    qml.RY(phi=angle, wires=[j])
        
        # Global entanglement: Hybrid Star-Ring topology
        # Designate representative qubits for each block; here, we use qubits 1 through 8 as representatives
        representatives = list(range(1, 9))
        
        # Star topology: Use the first representative as the central node and connect it to all others via CZ gates
        central = representatives[0]
        for rep in representatives[1:]:
            qml.CZ(wires=[central, rep])
        
        # Ring topology: Connect the representative qubits in a closed loop via CZ gates
        for i in range(len(representatives) - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
