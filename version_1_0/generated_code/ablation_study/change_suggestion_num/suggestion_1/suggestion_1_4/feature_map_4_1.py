import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Interleaved R_y-R_z Reuploading Chain Feature Map.

    This feature map encodes an 80-dimensional normalized input (obtained via PCA) into a quantum state on n_qubits.
    The encoding is performed in three stages:
      1. The first 40 features are divided into 4 blocks (blocks 1–4), each of which is encoded using an R_y rotation
         with angle (π * x) for each qubit, followed by a sequential chain of CNOT gates.
      2. The next 10 features (block 5) are encoded using an R_z rotation with angle ((π/3) * x) for each qubit,
         again followed by the same CNOT chain.
      3. The final 30 features are divided into 3 blocks (blocks 6–8), each encoded using R_y rotations with angle (π * x)
         and a subsequent CNOT chain.

    Overall, the circuit is constructed as:
      |Φ(x)⟩ = [∏_{j=1}^{4} ( ∏_{i=1}^{10} R_y(π·x_{10(j-1)+i})  ·  ∏_{i=1}^{9} CNOT(i, i+1) )]
                [ ( ∏_{i=1}^{10} R_z((π/3)·x_{40+i})  ·  ∏_{i=1}^{9} CNOT(i, i+1) ) ]
                [∏_{j=5}^{7} ( ∏_{i=1}^{10} R_y(π·x_{10j+i})  ·  ∏_{i=1}^{9} CNOT(i, i+1) )] |0⟩^(⊗10).

    Note:
      - The circuit is built to run on a 10-qubit simulator, but the construction does not depend on the number of qubits.
      - The input vector x is assumed to have 80 features (10 features/block × 8 blocks).
    """

    def __init__(self, n_qubits: int, num_layers_first: int = 4, num_layers_rz: int = 1, num_layers_final: int = 3,
                 rotation_scale_Ry: float = np.pi, rotation_scale_Rz: float = np.pi/3) -> None:
        """Initialize the Interleaved R_y-R_z Reuploading Chain Feature Map.

        Args:
            n_qubits (int): Number of qubits (for an 80-dimensional input, n_qubits should be 10).
            num_layers_first (int, optional): Number of initial R_y layers. Default is 4.
            num_layers_rz (int, optional): Number of R_z layers. Default is 1.
            num_layers_final (int, optional): Number of final R_y layers. Default is 3.
            rotation_scale_Ry (float, optional): Scaling factor for the R_y rotation angles (default π).
            rotation_scale_Rz (float, optional): Scaling factor for the R_z rotation angles (default π/3).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers_first: int = num_layers_first
        self.num_layers_rz: int = num_layers_rz
        self.num_layers_final: int = num_layers_final
        self.rotation_scale_Ry: float = rotation_scale_Ry
        self.rotation_scale_Rz: float = rotation_scale_Rz
        # Total expected features = (num_layers_first + num_layers_rz + num_layers_final) * n_qubits
        self.total_features: int = self.n_qubits * (self.num_layers_first + self.num_layers_rz + self.num_layers_final)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Interleaved R_y-R_z Reuploading Chain Feature Map.

        The circuit is constructed in three stages:
          1. First Stage (Blocks 1–4):
             For each of the first num_layers_first blocks, assign 10 features to the 10 qubits and apply an R_y
             rotation with angle = rotation_scale_Ry * feature, followed by a chain of CNOT gates.

          2. Second Stage (Block 5):
             Assign the next block of 10 features to the 10 qubits and apply an R_z rotation with angle = rotation_scale_Rz * feature,
             followed by the CNOT chain.

          3. Third Stage (Blocks 6–8):
             For each of the final num_layers_final blocks, encode the features using R_y rotations (with angle = rotation_scale_Ry * feature)
             and a CNOT chain.

        Args:
            x (np.ndarray): Input feature vector of shape (total_features,), where total_features = (num_layers_first + num_layers_rz + num_layers_final) * n_qubits.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data length must be {self.total_features}, but got {len(x)}.")

        total_layers = self.num_layers_first + self.num_layers_rz + self.num_layers_final

        # Iterate over each block/layer
        for block_index in range(total_layers):
            # Determine the starting and ending indices of the current block
            start_idx = block_index * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block = x[start_idx:end_idx]

            # Choose the rotation type and scaling based on the block index
            # Blocks 0 to (num_layers_first - 1) and blocks (num_layers_first + num_layers_rz) to end use R_y
            # Block(s) in between use R_z
            if self.num_layers_first <= block_index < (self.num_layers_first + self.num_layers_rz):
                # Use R_z rotation for this block
                for qubit in range(self.n_qubits):
                    angle = self.rotation_scale_Rz * block[qubit]
                    qml.RZ(phi=angle, wires=qubit)
            else:
                # Use R_y rotation for this block
                for qubit in range(self.n_qubits):
                    angle = self.rotation_scale_Ry * block[qubit]
                    qml.RY(phi=angle, wires=qubit)

            # Apply a chain of CNOT gates: qubit 0->1, 1->2, ..., (n_qubits-2)->(n_qubits-1)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
