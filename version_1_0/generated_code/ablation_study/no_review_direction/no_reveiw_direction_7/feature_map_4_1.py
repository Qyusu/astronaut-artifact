import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Fine-Grained Adaptive Feature Map with Extended Global Entanglement

    This feature map implements the following procedure:
    1. The 80-dimensional input vector (obtained via PCA) is partitioned into 8 blocks of 10 features each.
    2. Each feature x_i is encoded via an R_y rotation gate with angle = 2π * α_i * x_i,
       where the scaling factor α_i is computed as the ratio of its explained variance p_i to the sum of all variances.
    3. Within each block, a fixed CNOT ladder (entangling nearest-neighbor qubits) is applied to capture local correlations.
    4. Finally, a secondary global entanglement stage is applied by coupling representative qubits (selected
       deterministically based on the highest explained variance in each block) using CZ gates in a ring pattern.

    Note:
        The circuit is designed to run on a 10-qubit simulator. The design is independent of the number of qubits,
        but here it is tailored to 10 qubits, partitioning the 80 input features into 8 sequential layers.

    Args:
        n_qubits (int): Number of qubits in the circuit (expected to be 10 for the simulator).
        total_features (int): Dimensionality of the input data (default is 80).
        explained_variances (np.ndarray, optional): Array of PCA explained variances of shape (total_features,).
            If not provided, a default linearly spaced array is used.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, explained_variances: np.ndarray = None) -> None:
        """Initialize the Fine-Grained Adaptive Feature Map with Extended Global Entanglement.

        Args:
            n_qubits (int): Number of qubits in the circuit (ideally 10).
            total_features (int): Number of features in the input data (default 80).
            explained_variances (np.ndarray, optional): PCA explained variances for each feature. Should have shape
                                                        (total_features,). If None, a default array is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        # If no explained variances provided, generate a default array
        if explained_variances is None:
            self.explained_variances: np.ndarray = np.linspace(0.1, 1.0, num=total_features)
        else:
            if explained_variances.shape[0] != total_features:
                raise ValueError(f"explained_variances must have length {total_features}.")
            self.explained_variances: np.ndarray = explained_variances

        # Compute individual scaling factors α_i = p_i / sum_j p_j
        total_variance = np.sum(self.explained_variances)
        self.alphas: np.ndarray = self.explained_variances / total_variance

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The circuit consists of 8 sequential layers (blocks). In each block:
            - 10 features are encoded onto the 10 qubits via R_y rotations with angles 2π * α_i * x_i.
            - A local entanglement is introduced through a fixed CNOT ladder connecting the qubits.
        After processing all blocks, a global entanglement stage is applied by connecting representative qubits
        (selected from each block based on the highest explained variance) using CZ gates in a ring pattern.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, but got {len(x)}.")

        # Determine the number of blocks by partitioning the total features across the available qubits
        num_blocks: int = self.total_features // self.n_qubits  # Expected to be 8 for 80 features and 10 qubits

        # Process each block sequentially
        for b in range(num_blocks):
            # Encode each of the 10 features in the current block onto the corresponding qubit
            for q in range(self.n_qubits):
                # Calculate the global index for the feature
                index: int = b * self.n_qubits + q
                # Calculate rotation angle: 2π * α[index] * x[index]
                angle: float = 2 * np.pi * self.alphas[index] * x[index]
                qml.RY(phi=angle, wires=[q])
            
            # Local entanglement within the block using a fixed CNOT ladder
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])

        # Global entanglement stage
        # Select representative qubit from each block based on the highest explained variance in that block
        reps = []
        for b in range(num_blocks):
            # Extract explained variances for the current block
            block_variances = self.explained_variances[b * self.n_qubits : (b + 1) * self.n_qubits]
            # Determine the qubit index (within the block, range 0 to n_qubits-1) with maximum variance
            rep_index = int(np.argmax(block_variances))
            reps.append(rep_index)

        # Use unique representative qubits; if less than 2 unique, default to using all qubits
        unique_reps = sorted(set(reps))
        if len(unique_reps) < 2:
            reps = list(range(self.n_qubits))
        else:
            reps = unique_reps
        
        # Apply a global entanglement pattern (ring) among the selected representative qubits
        for i in range(len(reps)):
            next_rep = reps[(i + 1) % len(reps)]
            qml.CZ(wires=[reps[i], next_rep])
