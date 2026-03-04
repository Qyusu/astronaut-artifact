import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockRotationButterflyFeatureMap(BaseFeatureMap):
    """
    Block Rotation with Butterfly Global Entanglement Feature Map.

    This quantum feature map encodes an 80-dimensional input (obtained via PCA) into a 10-qubit circuit by partitioning
    the input into 8 sequential blocks of 10 features each. For each block, the following operations are performed:
        1. Each feature in the block is scaled by a constant (default 2π) and encoded as an R_y rotation on the corresponding qubit.
        2. A local entanglement layer is applied in the form of a CNOT ladder to capture intra-block correlations.
        3. An interleaved butterfly entanglement layer using Controlled-Z (CZ) gates is applied to promote inter-block connectivity.
    After processing all 8 blocks, a final global entanglement stage is applied using another butterfly CZ pattern
    across all qubits to ensure robust mixing of the extracted feature information.
    
    The overall circuit is given by:

      Φ(x) = U_global ∏_{l=1}^{8} [ U_butterfly^(l) · (E_CNOT^(l) · (⊗_{j=1}^{10} R_y(2π · x_{10(l-1)+j})) ) ] |0⟩^⊗10

    Note:
      - This feature map is designed to work on a 10-qubit simulator. An input vector must have exactly 80 features.
      - The scaling constant (default 2π) and the entanglement patterns are fixed and non-trainable.
    """
    
    def __init__(self, n_qubits: int, scale_factor: float = 2 * np.pi) -> None:
        """Initialize the Block Rotation with Butterfly Global Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits. This feature map is designed for 10 qubits.
            scale_factor (float, optional): Scaling constant for the rotation angles. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale_factor: float = scale_factor
        
        # This feature map is designed for 10 qubits and 80 input features (8 blocks × 10 features per block).
        if self.n_qubits != 10:
            raise ValueError("BlockRotationButterflyFeatureMap is designed for 10 qubits.")

        self.input_dim: int = 80
        self.block_size: int = 10
        self.num_blocks: int = self.input_dim // self.block_size  # should be 8

        # Define local entanglement pattern (CNOT ladder) for each block.
        # This connects qubits sequentially: 0 -> 1, 1 -> 2, ..., 8 -> 9
        self.local_cnot = [(i, i + 1) for i in range(self.n_qubits - 1)]

        # Define butterfly entanglement pattern for interleaved block connectivity.
        # For simplicity, we use a fixed butterfly pattern after each block.
        # Example pattern: Connect qubit 0 with 5, 1 with 6, 2 with 7, 3 with 8, and 4 with 9.
        self.block_butterfly = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]

        # Define final global butterfly entanglement pattern to mix all qubits across blocks.
        # Example pattern: Connect qubit 0 with 9, 1 with 8, 2 with 7, 3 with 6, and 4 with 5.
        self.global_butterfly = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.
        
        The circuit processes the 80-dimensional input in 8 blocks. For each block:
          - Encodes 10 features into R_y rotations on the 10 qubits using the scaling factor (default 2π).
          - Applies a local CNOT ladder for intra-block entanglement.
          - Applies a butterfly entanglement layer using CZ gates to enhance inter-block connectivity.
        Finally, a global butterfly CZ entanglement layer is applied across all qubits.
        
        Args:
            x (np.ndarray): Input data vector with 80 features (shape: (80,)).
        """
        # Validate the input dimension
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features (shape: (80,)), but got {x.shape[0]}.")
        
        # Process each block sequentially
        for block in range(self.num_blocks):
            # Calculate the starting and ending index for the current block
            start_idx = block * self.block_size
            end_idx = start_idx + self.block_size
            
            # Apply R_y rotations for each qubit in the block using the corresponding feature
            for qubit in range(self.n_qubits):
                # Each qubit gets its rotation angle based on one feature from the block
                angle = self.scale_factor * x[start_idx + qubit]
                qml.RY(phi=angle, wires=[qubit])
                
            # Apply local entanglement via a CNOT ladder to capture intra-block dependencies
            for control, target in self.local_cnot:
                qml.CNOT(wires=[control, target])
            
            # Apply block-specific butterfly entanglement using CZ gates
            for pair in self.block_butterfly:
                qml.CZ(wires=list(pair))

        # After processing all blocks, apply a final global butterfly entanglement layer using CZ gates
        for pair in self.global_butterfly:
            qml.CZ(wires=list(pair))
