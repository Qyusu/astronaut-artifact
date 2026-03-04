import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedRandomOrthogonalLayeredFeatureMap(BaseFeatureMap):
    """
    Simplified Random Orthogonal Layered Feature Map.

    This feature map embeds an 80-dimensional PCA-reduced input (normalized to [0, 1]) into a 10-qubit quantum state by
    partitioning the input into 8 layers, each of which corresponds to a 10-feature block. For each layer l, a fixed random
    orthogonal matrix R^(l) is used as the permutation operator to linearly mix the features. Optionally, a non-trainable
    linear normalization operator N (implemented as a fixed scaling factor) is applied to the permuted features to ensure
    that the 2π scaling produces rotation angles within an optimal range. Following normalization, single-qubit rotations
    are executed: RX rotations in odd layers and RY rotations in even layers, with each rotation angle computed as 2π times
    the corresponding (normalized) transformed feature value. A fixed RZ rotation with an angle of π/16 is then applied to
    uniformly enrich the phase landscape. Next, a ring-based entanglement layer using nearest-neighbor CZ gates is applied to
    foster local correlations, and a subsequent global entanglement stage with complete pairwise CZ connectivity integrates
    both local and global interactions.

    Args:
        n_qubits (int, optional): Number of qubits to use. Defaults to 10.
        normalization_factor (float, optional): Fixed scaling factor for linear normalization. Defaults to 1.0.
        random_seed (int, optional): Seed for random number generation to ensure reproducibility. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, normalization_factor: float = 1.0, random_seed: int = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # There are 8 layers since 80 features / 10 = 8
        self.n_layers: int = 8
        self.norm_factor: float = normalization_factor

        # Optionally set random seed for reproducibility
        if random_seed is not None:
            np.random.seed(random_seed)

        # Precompute a fixed random orthogonal matrix for each layer
        # Each R^(l) is obtained using QR decomposition of a random matrix
        self.R_matrices = []
        for _ in range(self.n_layers):
            A = np.random.randn(self.n_qubits, self.n_qubits)
            Q, _ = np.linalg.qr(A)
            self.R_matrices.append(Q)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Simplified Random Orthogonal Layered Feature Map.

        The 80-dimensional input x (normalized to [0, 1]) is partitioned into 8 layers of 10 features each. For each layer l,
        the following steps are performed:
          1. Extract the 10-feature block corresponding to the layer.
          2. Apply the fixed random orthogonal matrix R^(l) to scramble the features.
          3. Apply a fixed linear normalization operator N by scaling the permuted features by a constant factor.
          4. Encode the normalized features onto the qubits using single-qubit rotations:
                 - RX rotations for odd layers (l odd).
                 - RY rotations for even layers (l even).
             The rotation angle for each qubit is 2π times the corresponding feature value.
          5. Apply a fixed RZ rotation with an angle of π/16 to each qubit to enrich the phase.
          6. Implement ring entanglement by applying CZ gates between nearest neighbors in a cyclic (ring) topology.
        After all layers, perform global entanglement using complete pairwise CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features} (8 layers * {self.n_qubits} features), but got {x.shape[0]}.")

        # Process each of the 8 layers sequentially
        for l in range(1, self.n_layers + 1):
            # Extract the block corresponding to the current layer
            start_idx = (l - 1) * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block_features = x[start_idx:end_idx]

            # Apply the fixed random orthogonal permutation R^(l)
            transformed = np.dot(self.R_matrices[l - 1], block_features)

            # Apply the linear normalization operator N
            # Here, we simply scale the features by the fixed normalization factor
            normalized_features = self.norm_factor * np.real(transformed)

            # Encode the features onto the qubits using single-qubit rotations
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(normalized_features[q])
                if l % 2 == 1:
                    # Odd layers: use RX rotations
                    qml.RX(phi=angle, wires=[q])
                else:
                    # Even layers: use RY rotations
                    qml.RY(phi=angle, wires=[q])

            # Apply a fixed RZ rotation of π/16 on each qubit
            for q in range(self.n_qubits):
                qml.RZ(phi=np.pi/16, wires=[q])

            # Apply ring-based entanglement: CZ between each qubit and its next neighbor (with periodic boundary conditions)
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])

        # Final global entanglement: apply complete pairwise CZ gates across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Circuit construction complete. No measurement operations are included.
