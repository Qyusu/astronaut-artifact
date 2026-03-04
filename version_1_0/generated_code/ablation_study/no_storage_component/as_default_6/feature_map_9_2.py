import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedRandomOrthogonalFeatureMapWithHybridLadderAndGlobalEntanglement(BaseFeatureMap):
    """
    Optimized Random Orthogonal Feature Map with Hybrid Ladder and Global Entanglement.

    This feature map embeds an 80-dimensional PCA-reduced input (normalized to [0, 1]) into a 10-qubit quantum state.
    The input is divided into 8 layers (each corresponding to a block of 10 features).
    For each layer l (1 ≤ l ≤ 8):
      1. A block-specific normalization operator N^(l) scales the 10-feature block by a fixed factor (provided via
         normalization_factors) so that multiplying by 2π fully exploits the dynamic range of the features.
      2. A fixed random orthogonal permutation R^(l), drawn from a Haar-distributed ensemble (implemented via QR
         decomposition), is applied to the normalized features to scramble their ordering while preserving inner-product structure.
      3. Encoding is performed by applying single-qubit rotations with angles given by 2π times the transformed feature value:
             - RX rotations are used for odd-numbered layers
             - RY rotations are used for even-numbered layers
      4. A fixed RZ rotation of π/16 is applied to all qubits to enrich the phase profile.
      5. Entanglement is applied in two stages within each layer:
             - Local ring-based entanglement: CZ gates between each qubit and its neighbor (cyclic connectivity).
             - Intermediate ladder (hybrid) entanglement: CZ gates applied to paired qubits (e.g. qubits 0-1, 2-3, etc.).
    After processing all layers, a final global entanglement stage with complete pairwise CZ gates integrates long-range correlations.

    Args:
        n_qubits (int, optional): Number of qubits. Defaults to 10.
        normalization_factors (list, optional): A list of 8 scaling factors for block-specific normalization.
            Defaults to [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0].
        random_seed (int, optional): Random seed for reproducibility. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, normalization_factors: list = None, random_seed: int = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = 8  # 80 features divided into 8 layers of 10 features each

        # Set block-specific normalization factors; if not provided, default to 1.0 for each block
        if normalization_factors is None:
            self.norm_factors = [1.0] * self.n_layers
        else:
            if len(normalization_factors) != self.n_layers:
                raise ValueError(f"normalization_factors must be a list of length {self.n_layers}.")
            self.norm_factors = normalization_factors

        if random_seed is not None:
            np.random.seed(random_seed)

        # Precompute a fixed random orthogonal matrix for each layer (R^(l)) using QR decomposition
        self.R_matrices = []
        for _ in range(self.n_layers):
            A = np.random.randn(self.n_qubits, self.n_qubits)
            Q, _ = np.linalg.qr(A)
            self.R_matrices.append(Q)

    def _apply_ring_entanglement(self) -> None:
        """
        Apply local ring-based entanglement by applying CZ gates between adjacent qubits in a cyclic topology.
        """
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

    def _apply_ladder_entanglement(self) -> None:
        """
        Apply ladder entanglement by pairing qubits in groups (e.g., (0,1), (2,3), ...).
        """
        for q in range(0, self.n_qubits, 2):
            if q + 1 < self.n_qubits:
                qml.CZ(wires=[q, q + 1])

    def _apply_global_entanglement(self) -> None:
        """
        Apply global entanglement with complete pairwise CZ connectivity across all qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Optimized Random Orthogonal Feature Map with Hybrid Ladder and Global Entanglement.

        The 80-dimensional input x (normalized to [0, 1]) is split into 8 blocks of 10 features each. For each layer l (1-indexed):
          1. Extract the block of 10 features corresponding to layer l.
          2. Apply the block-specific normalization: multiply the block by norm_factors[l-1].
          3. Apply the fixed random orthogonal permutation R^(l): compute transformed = R_matrices[l-1] * (normalized block).
          4. Encode the resulting features via single-qubit rotations with 2π scaling, using:
                 - RX rotations if l is odd
                 - RY rotations if l is even
          5. Apply a fixed RZ rotation of π/16 to each qubit.
          6. Apply local entanglement in two steps:
                 - First, ring-based entanglement (CZ gates between neighboring qubits).
                 - Second, ladder entanglement (CZ gates between paired qubits, e.g., (0,1), (2,3), ...).
        After all layers have been processed sequentially, apply a final global entanglement stage with complete pairwise CZ connectivity.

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

            # Apply block-specific normalization N^(l)
            normalized = self.norm_factors[l - 1] * block_features

            # Apply fixed random orthogonal permutation R^(l)
            transformed = np.dot(self.R_matrices[l - 1], normalized)
            # Use the real part for rotation encoding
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

            # Apply ladder entanglement
            self._apply_ladder_entanglement()

        # Apply final global entanglement: complete pairwise CZ connectivity
        self._apply_global_entanglement()

        # Circuit construction complete. No measurement operations are included.
