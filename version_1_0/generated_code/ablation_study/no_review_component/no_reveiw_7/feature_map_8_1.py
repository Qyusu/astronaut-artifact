import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedBlockRotationWithTripleStageRingEntanglementFeatureMap(BaseFeatureMap):
    """
    Enhanced Block Rotation with Triple-Stage Ring Entanglement Feature Map.

    This feature map performs the following operations:
      1. Applies a fixed linear normalization to the 80-dimensional input with
         N(x) = (x - min) / (max - min).
      2. Splits the normalized input into eight sequential blocks of 10 features each.
      3. For each block, each of the 10 normalized features is scaled by 2π and embedded
         as an R_y rotation on the corresponding qubit.
      4. Within each block, a local entanglement layer is applied as a CNOT ladder
         connecting adjacent qubits to capture intra-block correlations.
      5. After processing all blocks, three sequential global entanglement layers are
         applied:
           - Global Layer 1: Connects each qubit with its immediate neighbor (CZ gate).
           - Global Layer 2: Connects each qubit with its second-nearest neighbor (CZ gate).
           - Global Layer 3: Connects each qubit with its third-nearest neighbor (CZ gate).

    The overall circuit is given by:

      Φ(x) = U_global3 · U_global2 · U_global1 · ∏_{l=1}^{8} [ E_CNOT^(l) · (⊗_{j=1}^{10} R_y(2π · N(x_{10(l-1)+j})) ) ] |0⟩^(⊗10)

    where E_CNOT^(l) represents the local CNOT ladder for block l, and the U_global layers
    implement the described ring entanglement using CZ gates.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 2 * np.pi) -> None:
        """Initialize the Enhanced Block Rotation with Triple-Stage Ring Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for this configuration).
            rotation_scale (float, optional): Scaling factor for rotation angles (default is 2π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.input_dim: int = 80  # Expecting an 80-dimensional input
        self.n_blocks: int = self.input_dim // self.n_qubits  # Here, 80 / 10 = 8 blocks

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the enhanced block rotation feature map with triple-stage ring entanglement.

        The circuit operations are as follows:
          1. Normalize the 80-dimensional input using fixed linear normalization.
          2. Partition the normalized input into eight blocks of 10 features.
          3. For each block:
               a. Apply R_y rotations to all 10 qubits using the block features scaled by 2π.
               b. Apply a local entanglement layer (CNOT ladder) connecting adjacent qubits.
          4. After all blocks, apply three sequential global entanglement layers:
               - Global Layer 1: Connect each qubit with its immediate neighbor using CZ gates.
               - Global Layer 2: Connect each qubit with its second-nearest neighbor using CZ gates.
               - Global Layer 3: Connect each qubit with its third-nearest neighbor using CZ gates.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Verify input dimension
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, but got {x.shape[0]}.")

        # Fixed linear normalization: N(x) = (x - min) / (max - min)
        x_min: float = np.min(x)
        x_max: float = np.max(x)
        # Avoid division by zero
        denom: float = x_max - x_min if x_max != x_min else 1.0
        normalized_x: np.ndarray = (x - x_min) / denom

        # Process the input in 8 sequential blocks
        for block in range(self.n_blocks):
            # For each block, embed 10 normalized features as R_y rotations on the 10 qubits
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                angle: float = self.rotation_scale * normalized_x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply local entanglement layer: CNOT ladder across adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Apply three sequential global entanglement layers
        # Global entanglement layer 1: Connect each qubit with its immediate neighbor (ring structure)
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # Global entanglement layer 2: Connect each qubit with its second-nearest neighbor
        for qubit in range(self.n_qubits):
            target: int = (qubit + 2) % self.n_qubits
            qml.CZ(wires=[qubit, target])

        # Global entanglement layer 3: Connect each qubit with its third-nearest neighbor
        for qubit in range(self.n_qubits):
            target: int = (qubit + 3) % self.n_qubits
            qml.CZ(wires=[qubit, target])
