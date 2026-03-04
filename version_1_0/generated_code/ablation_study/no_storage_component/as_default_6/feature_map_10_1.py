import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedRandomOrthogonalFeatureMapWithSimplifiedEntanglement(BaseFeatureMap):
    """
    Optimized Random Orthogonal Feature Map with Simplified Entanglement.

    This feature map embeds an 80-dimensional PCA-reduced input (with values normalized to [0, 1]) into a 10-qubit quantum state.
    The input is divided into 8 layers, where each layer corresponds to a block of 10 features. For each layer l (1 ≤ l ≤ 8):
      1. A fixed block-specific normalization operator (W), based on a whitening transformation derived from PCA variances,
         scales the features so that when multiplied by 2π the rotation angles fully span the available dynamic range.
      2. A fixed random orthogonal permutation operator R^(l) (drawn from a Haar-distributed ensemble) is applied to the
         normalized block to scramble the feature order while preserving inner-product structure.
      3. State encoding is performed by applying single-qubit rotations with angles given by 2π times the resulting feature
         value:
             - RX rotations are used in odd-numbered layers
             - RY rotations are used in even-numbered layers
      4. A fixed RZ rotation of π/16 is applied to every qubit to uniformly enrich the phase landscape.
      5. A local ring-based entanglement structure is then applied, which uses nearest-neighbor CZ gates in a cyclic topology.
    After all layers are processed sequentially, a final global entanglement stage with complete pairwise CZ connectivity
    integrates both local and long-range correlations.

    Args:
        n_qubits (int, optional): Number of qubits. Defaults to 10.
        normalization_factor (float, optional): Scaling factor for the fixed whitening (normalization) operator. Defaults to 1.0.
        random_seed (int, optional): Seed for reproducibility. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, normalization_factor: float = 1.0, random_seed: int = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = 8  # 80 features divided into 8 layers of 10 features each
        self.norm_factor = normalization_factor

        if random_seed is not None:
            np.random.seed(random_seed)

        # Precompute a fixed random orthogonal permutation for each layer (R^(l)) using QR decomposition
        self.R_matrices = []
        for _ in range(self.n_layers):
            A = np.random.randn(self.n_qubits, self.n_qubits)
            Q, _ = np.linalg.qr(A)
            self.R_matrices.append(Q)

    def _apply_ring_entanglement(self) -> None:
        """
        Apply local ring-based entanglement: for each qubit, apply a CZ gate with its nearest neighbor in a cyclic manner.
        """
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

    def _apply_global_entanglement(self) -> None:
        """
        Apply global entanglement: complete pairwise CZ connectivity across all qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Optimized Random Orthogonal Feature Map with Simplified Entanglement.

        The 80-dimensional input x (normalized to [0, 1]) is divided into 8 layers of 10 features each. For each layer l:
          1. Extract the 10-feature block corresponding to that layer.
          2. Apply a fixed normalization (whitening) operator W by scaling the block with 'normalization_factor'.
          3. Apply the fixed random orthogonal permutation R^(l) to the normalized block (i.e. compute W(P^(l)x) ).
          4. Encode the resulting features using single-qubit rotations with 2π scaling:
                 - Use RX rotations if l is odd
                 - Use RY rotations if l is even
          5. Apply a fixed RZ rotation of π/16 to each qubit.
          6. Apply local ring-based entanglement (CZ gates between neighboring qubits in a cyclic topology).
        Finally, apply a global entanglement stage with complete pairwise CZ connectivity across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features}, but got {x.shape[0]}.")

        # Process each of the 8 layers sequentially
        for l in range(1, self.n_layers + 1):
            # Extract block of 10 features for layer l
            start_idx = (l - 1) * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block_features = x[start_idx:end_idx]

            # Apply fixed normalization (whitening operator): W(x) = norm_factor * x
            normalized_features = self.norm_factor * block_features

            # Apply fixed random orthogonal permutation: compute transformed = R^(l) * (normalized_features)
            transformed = np.dot(self.R_matrices[l - 1], normalized_features)
            # Use the real part for rotation angle encoding
            transformed = np.real(transformed)

            # Encode the features using single-qubit rotations with 2π scaling
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(transformed[q])
                if l % 2 == 1:
                    qml.RX(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

            # Apply fixed RZ rotation of π/16 to each qubit
            for q in range(self.n_qubits):
                qml.RZ(phi=np.pi/16, wires=[q])

            # Apply local ring-based entanglement
            self._apply_ring_entanglement()

        # Apply global entanglement: complete pairwise CZ connectivity
        self._apply_global_entanglement()

        # Circuit construction complete. No measurement operations are included.
