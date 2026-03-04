import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Simplified Dual-Layer Block Feature Map.

    This feature map first normalizes the 80-dimensional input using zero-mean unit variance normalization and
    then partitions it into eight sequential, non-overlapping blocks (each with 10 features).
    For each block l:
      1. The first encoding layer applies RY rotations with angles given by α'_l * x_{l,j}, where
         α_l is computed as the variance of the block and α'_l = α_l / maxₖ(αₖ).
      2. A preset intra‐block CNOT ladder is applied to introduce local entanglement among the 10 qubits.
      3. A second encoding layer applies RY rotations with angles given by β'_l * x_{l,j}, where
         β_l is also computed from the block’s variance and normalized as β'_l = β_l / maxₖ(βₖ).
    After all blocks are processed, a fixed global entanglement layer is imposed via a ring of Controlled‑Z gates
    connecting the qubits in a well-defined pattern.

    This implementation is designed to be executed on a 10-qubit simulator.

    Args:
        n_qubits (int): number of qubits (should be 10 for this design).
        block_size (int, optional): number of features per block; default is 10 (80-dimensional input / 8 blocks).
    """

    def __init__(self, n_qubits: int, block_size: int = 10) -> None:
        """Initialize the Simplified Dual-Layer Block Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            block_size (int, optional): Number of features per block (default is 10 for an 80-dimensional input divided into 8 blocks).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.input_dim: int = 80

        if self.input_dim % self.block_size != 0:
            raise ValueError(f"Input dimension {self.input_dim} is not divisible by block_size {self.block_size}.")

        self.num_blocks: int = self.input_dim // self.block_size
        if self.num_blocks != 8:
            print(f"Warning: Expected 8 blocks for an 80-dimensional input, got {self.num_blocks} blocks.")

        if self.n_qubits != 10:
            print(f"Warning: The Simplified Dual-Layer Block Feature Map is designed for a 10-qubit simulator, but got {self.n_qubits} qubits.")

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Simplified Dual-Layer Block Feature Map.
        
        The operations are executed in the following order:
          1. Normalize the input x using zero-mean unit variance normalization.
          2. Partition the normalized input into 8 blocks of 10 features each.
          3. For each block l:
             a. Apply a first layer of RY rotations on all 10 qubits using angles = α'_l * x_{l,j}, where
                α'_l is the block variance normalized by the maximum variance across blocks.
             b. Introduce intra‑block entanglement by applying a CNOT ladder over the 10 qubits.
             c. Apply a second layer of RY rotations on all 10 qubits using angles = β'_l * x_{l,j}, where
                β'_l is similarly normalized from the block variance.
          4. Apply a global entanglement layer: a ring of Controlled‑Z gates connecting qubits in a circular pattern.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector x must have {self.input_dim} features.")

        # Normalize the input: zero-mean unit variance normalization
        mean_x: float = np.mean(x)
        std_x: float = np.std(x) if np.std(x) != 0 else 1.0
        x_norm: np.ndarray = (x - mean_x) / std_x

        # Compute raw variance for each block, which will serve as the basis for scaling factors
        alpha_raw = []  # For the first RY layer
        beta_raw = []   # For the second RY layer (computed similarly)

        for l in range(self.num_blocks):
            start = l * self.block_size
            end = start + self.block_size
            block = x_norm[start:end]
            # Compute the variance of the block's features
            var_block = np.var(block)
            alpha_raw.append(var_block)
            beta_raw.append(var_block)

        alpha_raw = np.array(alpha_raw)
        beta_raw = np.array(beta_raw)

        # Normalize the scaling factors across blocks
        max_alpha = np.max(alpha_raw) if np.max(alpha_raw) != 0 else 1.0
        max_beta = np.max(beta_raw) if np.max(beta_raw) != 0 else 1.0

        alpha_norm = alpha_raw / max_alpha
        beta_norm = beta_raw / max_beta

        # Process each block sequentially
        for l in range(self.num_blocks):
            start = l * self.block_size
            end = start + self.block_size
            block = x_norm[start:end]
            
            # First RY layer using normalized scaling factor alpha_norm[l]
            for j in range(self.block_size):
                angle = alpha_norm[l] * block[j]
                qml.RY(phi=angle, wires=[j])
            
            # Intra‐block entanglement using a preset CNOT ladder on the 10 qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
            
            # Second RY layer using normalized scaling factor beta_norm[l]
            for j in range(self.block_size):
                angle = beta_norm[l] * block[j]
                qml.RY(phi=angle, wires=[j])
        
        # Global entanglement layer: apply a ring of Controlled‑Z gates connecting the qubits
        for i in range(self.n_qubits):
            next_wire = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, next_wire])
