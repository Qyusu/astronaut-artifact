import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedRandomOrthogonalNormalizedFeatureMapWithTreeEntanglement(BaseFeatureMap):
    """
    Simplified Random Orthogonal Normalized Feature Map with Tree Entanglement.

    This feature map embeds an 80-dimensional PCA-reduced input (with values normalized to [0, 1]) into a 10-qubit quantum state.
    The input is partitioned into 8 layers (each containing 10 features). For each layer l (1 ≤ l ≤ 8):
      1. A fixed normalization operator N (implemented as scaling by a constant 'normalization_factor') is applied to the
         10-feature block to scale the features so that 2π multiplication yields effective rotation angles.
      2. A fixed random orthogonal permutation R^(l) is applied to the normalized features, scrambling the feature order while
         preserving inner-product structure.
      3. Encoding is carried out via single-qubit rotations: RX rotations are used if l is odd and RY rotations if l is even.
         Each rotation angle is computed as 2π times the corresponding (real part of the) transformed feature value.
      4. A constant RZ rotation of π/16 is applied to every qubit to finely adjust the phase.
      5. Intermediate entanglement is introduced using a tree (binary tree) structure that fuses qubit pairs hierarchically,
         capturing local correlations.
    After processing all layers sequentially, a final global entanglement stage with complete pairwise CZ connectivity is applied to
    integrate local and global correlations.

    Args:
        n_qubits (int, optional): Number of qubits. Defaults to 10.
        normalization_factor (float, optional): Scaling factor for the normalization operator. Defaults to 1.0.
        random_seed (int, optional): Seed for reproducibility. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, normalization_factor: float = 1.0, random_seed: int = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = 8  # 80 features divided into 8 layers of 10 features each
        self.norm_factor = normalization_factor

        if random_seed is not None:
            np.random.seed(random_seed)

        # Precompute a fixed random orthogonal matrix for each layer using QR decomposition
        self.R_matrices = []
        for _ in range(self.n_layers):
            A = np.random.randn(self.n_qubits, self.n_qubits)
            Q, _ = np.linalg.qr(A)
            self.R_matrices.append(Q)

    def _apply_tree_entanglement(self, wires: list) -> None:
        """
        Apply binary tree (hierarchical) entanglement by pairing adjacent qubits recursively.

        Args:
            wires (list): List of qubit indices to entangle in a tree structure.
        """
        current_wires = wires.copy()
        while len(current_wires) > 1:
            paired = []
            for i in range(0, len(current_wires) - 1, 2):
                qml.CZ(wires=[current_wires[i], current_wires[i + 1]])
                paired.append(current_wires[i])
            if len(current_wires) % 2 == 1:
                paired.append(current_wires[-1])
            current_wires = paired

    def _apply_global_entanglement(self) -> None:
        """
        Apply global entanglement using complete pairwise CZ gates across all qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Simplified Random Orthogonal Normalized Feature Map with Tree Entanglement.

        The 80-dimensional input x (normalized to [0, 1]) is divided into 8 layers of 10 features each. For each layer l:
          1. Extract the 10-feature block corresponding to layer l.
          2. Apply the fixed normalization operator N by scaling the features with 'normalization_factor'.
          3. Apply the fixed random orthogonal permutation operator R^(l) to the normalized block.
          4. Encode the resulting features onto the 10 qubits using single-qubit rotations with 2π scaling,
             where RX rotations are used for odd layers and RY rotations for even layers.
          5. Apply a fixed RZ rotation of π/16 to each qubit.
          6. Apply intermediate tree (binary) entanglement to hierarchically fuse qubit pairs.
        After processing all layers, apply a final global entanglement stage with complete pairwise CZ connectivity.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for l in range(1, self.n_layers + 1):
            # Extract block of 10 features for layer l
            start_idx = (l - 1) * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block_features = x[start_idx:end_idx]

            # Apply normalization
            normalized_features = self.norm_factor * block_features

            # Apply random orthogonal permutation: R^(l) * (normalized_features)
            transformed = np.dot(self.R_matrices[l - 1], normalized_features)
            # Use the real part for rotation angle encoding
            transformed = np.real(transformed)

            # Encode the features via single-qubit rotations with 2π scaling
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(transformed[q])
                if l % 2 == 1:
                    qml.RX(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

            # Apply fixed RZ rotation of π/16 to each qubit
            for q in range(self.n_qubits):
                qml.RZ(phi=np.pi/16, wires=[q])

            # Apply intermediate tree (binary) entanglement for the current layer
            self._apply_tree_entanglement(list(range(self.n_qubits)))

        # Apply final global entanglement: complete pairwise CZ connectivity across all qubits
        self._apply_global_entanglement()

        # Circuit construction complete. No measurement operations are included.
