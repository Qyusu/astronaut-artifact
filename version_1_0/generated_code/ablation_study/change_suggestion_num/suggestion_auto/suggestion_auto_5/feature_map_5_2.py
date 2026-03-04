import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below this line if needed


class MultiMetricRefinedCrossGroupRYFeatureMapWithPreMixing(BaseFeatureMap):
    """
    Multi-Metric Refined Cross-Group RY Feature Map with Pre-Mixing.

    This feature map implements the following steps:
      1. Pre-mixing: The 80-dimensional input vector is transformed using a fixed, invertible linear mixing matrix M.
      2. Partitioning: The mixed vector is divided into 8 sequential groups of 10 features each.
      3. Local encoding: Within each group, every qubit undergoes an RY rotation with an angle of π times the corresponding feature value.
      4. Cyclic entanglement: A cyclic CZ gate layer connects neighboring qubits to generate strong local correlations.
      5. Cross-group entanglement: On every K-th layer (determined by 'cross_entanglement_interval'), additional CZ gates
         are applied according to a refined pairing pattern Tₗ that rotates across layers, capturing non-local interactions.
         Integrated error mitigation techniques (e.g., bit flip tolerance) can be implemented around this stage to enhance
         robustness on noisy hardware.

    Args:
        n_qubits (int): Number of qubits. Although the design is independent of n_qubits, it is executed on a 10-qubit simulator.
        reps (int, optional): Number of layers (default is 8, corresponding to 80 features).
        cross_entanglement_interval (int, optional): Apply additional cross-group entanglement on every K-th layer (default is 2).
    """

    def __init__(self, n_qubits: int, reps: int = 8, cross_entanglement_interval: int = 2) -> None:
        """Initialize the Multi-Metric Refined Cross-Group RY Feature Map with Pre-Mixing.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the target simulator).
            reps (int, optional): Number of layers. Defaults to 8.
            cross_entanglement_interval (int, optional): Interval for applying extra cross-group entanglement. Defaults to 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.cross_entanglement_interval: int = cross_entanglement_interval
        self.total_dim: int = self.reps * self.n_qubits  # Expected: 80 features

        # Build the fixed linear mixing matrix M (using, for example, a block-circulant structure)
        self.M: np.ndarray = self._build_block_circulant_matrix(total_dim=self.total_dim, block_size=self.n_qubits)

    def _build_block_circulant_matrix(self, total_dim: int, block_size: int) -> np.ndarray:
        """Construct a fixed block-circulant mixing matrix of shape (total_dim, total_dim).

        Args:
            total_dim (int): Total dimension (e.g., 80).
            block_size (int): Block size (e.g., 10) corresponding to features per layer.

        Returns:
            np.ndarray: A block-circulant matrix of shape (total_dim, total_dim).
        """
        num_blocks = total_dim // block_size
        rng = np.random.default_rng(seed=42)  # Fixed seed for reproducibility

        # Generate blocks for the first row; each block is a (block_size x block_size) matrix with values in [0.1, 1.0]
        first_row_blocks = [rng.uniform(low=0.1, high=1.0, size=(block_size, block_size)) for _ in range(num_blocks)]

        # Build the full block-circulant matrix by cyclically shifting the first row blocks
        block_rows = []
        for i in range(num_blocks):
            row_blocks = []
            for j in range(num_blocks):
                index = (j - i) % num_blocks
                row_blocks.append(first_row_blocks[index])
            block_rows.append(row_blocks)
        M = np.block(block_rows)
        return M

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Multi-Metric Refined Cross-Group RY Feature Map with Pre-Mixing.

        The input x (of shape (80,)) is first pre-processed with a fixed linear mixing transformation x' = Mx.
        The transformed vector is then partitioned into 8 layers of 10 features each. For each layer:
          1. Local RY rotations are applied on each qubit with an angle of π times the corresponding feature value.
          2. A cyclic entanglement layer is implemented using CZ gates in a ring topology.
          3. On every K-th layer (i.e., when layer mod cross_entanglement_interval == 0), additional refined
             cross-group entanglement is applied using a pairing set Tₗ. This is achieved by partitioning the qubits
             into two groups and rotating the pairing pattern based on the layer index.

        Note: Additional error mitigation protocols (e.g., bit flip tolerance) and periodic calibration (e.g., via dynamical
              decoupling) can be integrated near the cross-group entanglement phase to enhance noise robustness.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_dim:
            raise ValueError(f"Expected input vector of length {self.total_dim}, but got {len(x)}")

        # Normalize the input vector to ensure uniform feature contributions
        norm = np.linalg.norm(x)
        if norm > 0:
            x_norm = x / norm
        else:
            x_norm = x

        # Pre-mix the input: x' = M * x_norm
        mixed = self.M @ x_norm

        # Process the mixed vector layer-by-layer (each layer has n_qubits features)
        for layer in range(self.reps):
            # Extract features for this layer
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            layer_features = mixed[start_idx:end_idx]

            # 1. Local RY rotations with angle = π * feature value on each qubit
            for qubit in range(self.n_qubits):
                angle = np.pi * float(layer_features[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Cyclic entanglement: Apply CZ gates in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 3. Refined cross-group entanglement on selected layers (every K-th layer)
            if layer % self.cross_entanglement_interval == 0:
                # Partition the qubits into two groups (assumes even number of qubits)
                group_size = self.n_qubits // 2
                group1 = list(range(0, group_size))
                group2 = list(range(group_size, self.n_qubits))

                # Determine a refined pairing offset based on the layer index
                offset = (layer // self.cross_entanglement_interval) % group_size
                rotated_group2 = group2[offset:] + group2[:offset]

                # Apply CZ gates between corresponding qubits of group1 and the rotated group2
                for idx in range(group_size):
                    qml.CZ(wires=[group1[idx], rotated_group2[idx]])

                # Placeholder for error mitigation: bit flip tolerance protocols can be integrated here
                # to mitigate errors on noisy hardware.
