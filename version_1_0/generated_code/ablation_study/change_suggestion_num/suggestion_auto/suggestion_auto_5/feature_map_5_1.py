import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports if needed


class BlockCirculantPreMixedMultiScaleRYFeatureMap(BaseFeatureMap):
    """
    Block-Circulant Pre-Mixed Multi-Scale RY Feature Map.

    This feature map implements the following steps:
      1. Pre-mixing: The 80-dimensional input (obtained via PCA) is first normalized and then
         mixed using a fixed, invertible block-circulant matrix M of size 80x80. The block-circulant
         structure redistributes feature variances in a controlled manner.
      2. Partitioning: The mixed vector is divided into 8 groups of 10 features, corresponding to 8 layers.
      3. Local rotations: In each layer l, every qubit (there are 10 qubits in total) undergoes an RY rotation.
         Even-indexed layers (l mod 2 == 0) use a rotation angle of π times the feature value,
         while odd-indexed layers use π/2. This alternating scaling introduces a multi-scale encoding.
      4. Cyclic entanglement: Immediately after the rotations, CZ gates are applied in a cyclic (ring)
         topology to connect adjacent qubits within the same layer.
      5. Rotated cross-group entanglement: Then, a cross-group entanglement stage is applied by partitioning
         the 10 qubits into two groups of 5 and applying CZ gates between corresponding qubits with a layer-dependent
         rotation of the second group (controlled by an offset). The pairing set S_l is predetermined and rotated
         for each layer to capture non-local feature interactions.

    The overall unitary encoding of the input x is given by:

      U(x) = ∏ₗ₌₀⁷ [ ( ⨂ᵢ₌₁¹⁰ RY(γ(l) * (Mx)₁₀l+i) ) · ( ∏₍i₌₁₎¹⁰ CZ₍i,i+1₎ ) · ( ∏₍(j,k)∈Sₗ₎ CZ₍j,k₎ ) ],

    where γ(l) = π for even layers and π/2 for odd layers, M is the fixed block-circulant mixing matrix,
    and Sₗ is the rotated cross-group pairing set for layer l.

    Args:
        n_qubits (int): Number of qubits. Although the design is general, this implementation is intended to run
                          on a 10-qubit simulator.
        reps (int, optional): Number of layers (default is 8, corresponding to 80 features).
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Block-Circulant Pre-Mixed Multi-Scale RY Feature Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the target simulator).
            reps (int, optional): Number of layers. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.total_dim: int = self.reps * self.n_qubits  # Expected to be 80

        # Build the fixed, invertible block-circulant mixing matrix M of shape (80, 80)
        self.M: np.ndarray = self._build_block_circulant_matrix(total_dim=self.total_dim, block_size=self.n_qubits)

    def _build_block_circulant_matrix(self, total_dim: int, block_size: int) -> np.ndarray:
        """Construct a block-circulant matrix of shape (total_dim, total_dim).

        The matrix is built by first generating a set of blocks for the first row and then
        constructing subsequent rows by cyclically shifting these blocks. This matrix is fixed and invertible.

        Args:
            total_dim (int): Total dimension of the matrix (e.g., 80).
            block_size (int): Size of each block (e.g., 10).

        Returns:
            np.ndarray: The block-circulant mixing matrix of shape (total_dim, total_dim).
        """
        num_blocks = total_dim // block_size  
        # Use a fixed random seed for reproducibility
        rng = np.random.default_rng(seed=42)

        # Generate the first row of blocks; each block is a (block_size x block_size) matrix with entries in [0.1, 1.0]
        first_row_blocks = [rng.uniform(low=0.1, high=1.0, size=(block_size, block_size)) for _ in range(num_blocks)]

        # Build the full block-circulant matrix by cyclically shifting the first row blocks
        block_rows = []
        for i in range(num_blocks):
            row_blocks = []
            for j in range(num_blocks):
                # The block in position (i, j) comes from a cyclic shift of the first row blocks
                index = (j - i) % num_blocks
                row_blocks.append(first_row_blocks[index])
            block_rows.append(row_blocks)

        M = np.block(block_rows)
        return M

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Block-Circulant Pre-Mixed Multi-Scale RY Feature Map.

        The input vector x (of shape (80,)) is first normalized and mixed using the fixed block-circulant matrix M.
        The resulting vector is partitioned into 8 layers. In each layer:
          1. Local RY rotations are applied on the 10 qubits. Even layers use a rotation angle of π times the feature value,
             while odd layers use π/2 times the feature value.
          2. Cyclic entanglement is created by applying CZ gates between adjacent qubits (in a closed ring).
          3. A rotated cross-group entanglement stage is applied. The 10 qubits are divided into two groups of 5, and CZ gates
             are applied between qubits in the first group and a rotated version of the second group. The rotation offset is
             determined by the layer index.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_length = self.total_dim
        if len(x) != expected_length:
            raise ValueError(f"Expected input vector of length {expected_length}, but got {len(x)}")

        # Normalize x to ensure each feature contributes equally
        norm = np.linalg.norm(x)
        if norm > 0:
            x_norm = x / norm
        else:
            x_norm = x

        # Pre-mix the input using the fixed block-circulant mixing matrix M
        mixed = self.M @ x_norm  # mixed is an 80-dimensional vector

        # Process each layer (there are 'reps' layers; here reps=8) sequentially
        for layer in range(self.reps):
            # Extract the 10 features for this layer
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            layer_features = mixed[start_idx:end_idx]

            # Determine the rotation scaling factor: π for even layers, π/2 for odd layers
            scale = np.pi if (layer % 2 == 0) else (np.pi / 2)

            # 1. Apply local RY rotations on each qubit with the scaled feature value
            for qubit in range(self.n_qubits):
                angle = scale * float(layer_features[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Apply cyclic entanglement: CZ between each qubit and its neighbor in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 3. Apply the rotated cross-group entanglement stage
            # Partition the 10 qubits into two groups of 5
            group_size = self.n_qubits // 2  # This is 5 for 10 qubits
            group1 = list(range(0, group_size))
            group2 = list(range(group_size, self.n_qubits))
            
            # Determine a rotation offset for the second group based on the layer index
            offset = layer % group_size  # offset ranges from 0 to 4
            rotated_group2 = group2[offset:] + group2[:offset]

            # Apply CZ gates between corresponding qubits in the first group and the rotated second group
            for idx in range(group_size):
                qml.CZ(wires=[group1[idx], rotated_group2[idx]])
