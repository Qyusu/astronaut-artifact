import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StreamlinedBlockRotationWithRingGlobalEntanglementFeatureMap(BaseFeatureMap):
    """
    Streamlined Block Rotation with Ring Global Entanglement feature map.

    This feature map divides an 80-dimensional PCA-reduced input into sequential blocks, each of size equal to the number of qubits.
    For each block, the features are embedded onto the qubits via R_y rotations with angles scaled by 2π.
    Immediately after processing each block, a local entanglement layer is applied using a CNOT ladder to capture intra-block correlations.
    After all blocks have been processed, a final global entanglement layer is applied using a ring of CZ gates that connects each qubit to its neighbor cyclically.

    The overall operation can be expressed as:
      Φ(x) = U_global ∏_{l=1}^{num_blocks} [ E_CNOT^(l) ⋅ (⊗_{j=1}^{n_qubits} R_y(2π · x_{l,j}) ) ] |0⟩^{⊗ n_qubits},
    where the global entanglement operator is defined as:
      U_global = ∏_{j=0}^{n_qubits-1} CZ(j, (j+1) mod n_qubits).

    Note: Although the design does not inherently depend on the number of qubits, it is expected to run on a 10-qubit simulator.
    In this configuration, the 80 input features are divided into 8 blocks (80 / 10 = 8).
    """
    def __init__(self, n_qubits: int, rotation_scale: float = 2 * np.pi) -> None:
        """
        Initialize the Streamlined Block Rotation with Ring Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, the number of qubits should divide 80 (e.g., 10).
            rotation_scale (float, optional): Scaling factor for rotations. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.input_dim: int = 80
        
        # Ensure that the input dimension is divisible by the number of qubits
        if self.input_dim % self.n_qubits != 0:
            raise ValueError(f"Input dimension ({self.input_dim}) must be divisible by the number of qubits ({self.n_qubits}).")
        
        # Calculate the number of blocks from the input vector
        self.num_blocks: int = self.input_dim // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The circuit proceeds as follows:
          1. Divide the 80-dimensional input into blocks of size equal to the number of qubits (e.g., 10 features per block).
          2. For each block:
                - Apply R_y rotations on each qubit using the corresponding feature scaled by 2π.
                - Apply a local entanglement layer using a CNOT ladder (between qubits 0→1, 1→2, ..., n_qubits-2→n_qubits-1).
          3. After processing all blocks, apply a global entanglement layer with ring connectivity using CZ gates (qubit j with qubit (j+1) mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector with 80 features (shape: (80,)).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features (shape: (80,)), but got {x.shape[0]}.")
        
        # Process each block sequentially
        for block in range(self.num_blocks):
            # For each qubit, embed the corresponding feature from the current block using an R_y rotation
            for qubit in range(self.n_qubits):
                feature_index = block * self.n_qubits + qubit
                angle = self.rotation_scale * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply a local entanglement layer using a CNOT ladder across the qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Apply a global entanglement layer with ring connectivity using CZ gates
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])
