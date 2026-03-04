import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RandomizedOrthogonalHierarchicalFeatureMap(BaseFeatureMap):
    """
    Randomized Orthogonal Hierarchical Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input (with values in [0, 1]) into a 10-qubit quantum state
    using 8 sequential layers. In each layer, a fixed random orthogonal transformation is applied to a block of 10 features
    (corresponding to the qubits). The transformation reshuffles the input data via a random orthogonal matrix, and the
    resulting values parameterize single-qubit rotations. Specifically, odd-numbered layers (layers 1, 3, 5, 7) apply RX
    rotations, while even-numbered layers (layers 2, 4, 6, 8) use RY rotations, with rotation angles given by 2π times
    the transformed feature values.

    After the rotations in each layer, local entanglement is introduced by applying a ring of controlled-Z (CZ) gates
    between neighboring qubits (with periodic boundary conditions), followed by a fixed RZ rotation of π/12 on each qubit
    to enrich the phase profile. Finally, a global entanglement layer is applied via complete pairwise CZ gates across all
    qubits, integrating the locally and globally reshuffled information.

    Args:
        n_qubits (int, optional): Number of qubits to use. Defaults to 10.
        rz_angle (float, optional): Fixed RZ rotation angle applied after each rotation block. Defaults to π/12.
        random_seed (int, optional): Seed for random number generation to ensure reproducibility. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, rz_angle: float = np.pi/12, random_seed: int = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # The total number of layers is fixed to 8 (80 features / n_qubits)
        self.n_layers: int = 8
        self.rz_angle: float = rz_angle

        # Optionally set a random seed for reproducibility
        if random_seed is not None:
            np.random.seed(random_seed)

        # Precompute a list of fixed random orthogonal matrices, one for each layer
        self.R_matrices = []
        for _ in range(self.n_layers):
            # Generate a random matrix and perform QR decomposition to obtain an orthogonal matrix
            A = np.random.randn(self.n_qubits, self.n_qubits)
            Q, _ = np.linalg.qr(A)
            self.R_matrices.append(Q)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Randomized Orthogonal Hierarchical Feature Map.

        The 80-dimensional input x is divided into 8 sequential layers with 10 features each. For each layer:
          1. Extract a block of 10 features from x.
          2. Apply the fixed random orthogonal transformation R^(l) for the layer to reshuffle the features.
          3. Use the transformed features to parameterize single-qubit rotations:
             - If the layer is odd-numbered (1, 3, 5, 7), apply RX rotations with angle = 2π * transformed_feature.
             - If the layer is even-numbered (2, 4, 6, 8), apply RY rotations with angle = 2π * transformed_feature.
          4. Apply local entanglement via a ring of CZ gates between neighboring qubits (with cyclic boundary conditions).
          5. Apply a fixed RZ rotation of π/12 on all qubits.

        After processing all layers, a global entanglement layer is applied using complete pairwise CZ gates across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features: int = self.n_layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features} (n_qubits * n_layers), but got {x.shape[0]}.")
        
        # Process each of the 8 layers sequentially
        for layer in range(self.n_layers):
            # Determine the start and end indices for the current block of features
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            features = x[start_idx:end_idx]
            
            # Apply the fixed random orthogonal transformation for this layer
            transformed_features = np.dot(self.R_matrices[layer], features)
            
            # Apply single-qubit rotations based on the layer index
            # Odd-numbered layers (1-indexed odd): RX; Even-numbered: RY
            if (layer + 1) % 2 == 1:
                # Odd layer: use RX rotations
                for q in range(self.n_qubits):
                    angle = 2 * np.pi * float(transformed_features[q])
                    qml.RX(phi=angle, wires=[q])
            else:
                # Even layer: use RY rotations
                for q in range(self.n_qubits):
                    angle = 2 * np.pi * float(transformed_features[q])
                    qml.RY(phi=angle, wires=[q])
            
            # Apply local entanglement: ring of CZ gates between neighboring qubits (with periodic boundary conditions)
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])
            
            # Apply a fixed RZ rotation of π/12 on all qubits
            for q in range(self.n_qubits):
                qml.RZ(phi=self.rz_angle, wires=[q])
        
        # Apply final global entanglement: complete pairwise CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Circuit construction complete. No measurement operations are included.
