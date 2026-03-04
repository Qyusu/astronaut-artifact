import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedBlockRotationWithMultiRingGlobalEntanglementFeatureMap(BaseFeatureMap):
    """
    Enhanced Block Rotation with Multi-Ring Global Entanglement feature map.

    This feature map implements the following steps using a 10-qubit quantum circuit:
      1. Divide the 80-dimensional input into eight sequential blocks of 10 features each.
      2. For each block:
            a. Linearly scale each feature by a factor (default 2π) and encode it on the corresponding qubit via an RY gate.
            b. Apply a forward CNOT ladder (from qubit 0 to 1, 1 to 2, ..., 8 to 9) to entangle the qubits within the block.
            c. Apply a reversed CNOT ladder (from qubit 9 to 8, 8 to 7, ..., 1 to 0) to enforce symmetric intra-block mixing.
      3. Apply two global entanglement layers:
            a. The first uses a cyclic ring of Controlled-Z (CZ) gates connecting each qubit to its immediate neighbor.
            b. The second uses a cyclic ring of CZ gates connecting each qubit to its second-nearest neighbor.

    The overall circuit operation is given by:
      Φ(x) = U_global2 · U_global1 · [∏_{l=1}^{8} ( reversed_CNOT_ladder · forward_CNOT_ladder · ⨂_{j=1}^{10} RY(2π * x_{10(l-1)+j}) )] |0⟩^{⊗10}

    Note: This feature map assumes a fixed input dimension of 80 (from PCA reduction) and a 10-qubit quantum circuit.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 2 * np.pi) -> None:
        """Initialize the enhanced block rotation feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for this configuration).
            rotation_scale (float, optional): Scaling factor for the rotation angles (default is 2π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.input_dim: int = 80  # Fixed dimensionality of the PCA-reduced input
        self.num_blocks: int = 8  # 80 features divided into 8 blocks of 10 features each

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The circuit processes the input in eight blocks. For each block, it applies:
          1. RY rotations on each qubit with angles scaled by 2π multiplied by the feature value.
          2. A forward CNOT ladder to entangle the qubits in the natural order.
          3. A reversed CNOT ladder to reinforce symmetric entanglement within the block.
        After processing all blocks, two global entanglement layers are applied:
          a. A cyclic ring of CZ gates connecting each qubit to its immediate neighbor.
          b. A cyclic ring of CZ gates connecting each qubit to its second-nearest neighbor.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features (shape: (80,)), but got {x.shape[0]}.")

        block_size: int = self.n_qubits  # 10 features per block

        # Process each of the 8 blocks sequentially
        for block in range(self.num_blocks):
            start_idx: int = block * block_size
            # Apply RY rotations for the current block
            for qubit in range(self.n_qubits):
                feature_value: float = x[start_idx + qubit]
                angle: float = self.rotation_scale * feature_value
                qml.RY(phi=angle, wires=[qubit])

            # Apply forward CNOT ladder: from qubit 0 -> 1, 1 -> 2, ..., 8 -> 9
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

            # Apply reversed CNOT ladder: from qubit 9 -> 8, 8 -> 7, ..., 1 -> 0
            for qubit in range(self.n_qubits - 1, 0, -1):
                qml.CNOT(wires=[qubit, qubit - 1])

        # Apply first global entanglement layer: cyclic ring of CZ gates connecting each qubit to its immediate neighbor
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # Apply second global entanglement layer: cyclic ring of CZ gates connecting each qubit to its second-nearest neighbor
        for qubit in range(self.n_qubits):
            second_next_qubit: int = (qubit + 2) % self.n_qubits
            qml.CZ(wires=[qubit, second_next_qubit])
