import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedWhiteningFeatureMapWithRingAndGlobalEntanglement(BaseFeatureMap):
    """
    Optimized Whitening Feature Map with Ring and Global Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input (with values normalized to [0, 1]) into a 10-qubit quantum state.
    The input is partitioned into 8 layers (each corresponding to a block of 10 features). For each layer l (1 ≤ l ≤ 8):
      1. A fixed normalization operator, realized via a whitening transformation (W), scales the 10-feature block using a block-specific
         scaling factor (whitening_factors) so that 2π-scaled rotation angles fully span the dynamic range.
      2. A fixed random orthogonal permutation operator, P^(l), is applied to the normalized block to scramble the feature order while
         preserving inner-product structure.
      3. The resulting features are encoded via single-qubit rotations with angles given by 2π times the (real part of the) transformed
         feature value: RX rotations are used in odd layers and RY rotations in even layers.
      4. A fixed RZ rotation of π/16 is applied to every qubit to adjust the phase.
      5. A local ring-based entanglement is implemented by applying CZ gates between adjacent qubits (with cyclic boundary conditions).
    After all layers are processed, a global entanglement stage with complete pairwise CZ connectivity integrates local and long-range
    correlations.

    Args:
        n_qubits (int, optional): Number of qubits to be used. Defaults to 10.
        whitening_factors (list, optional): A list of 8 scaling factors for block-specific whitening. Defaults to [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0].
        random_seed (int, optional): Seed for random number generation to ensure reproducibility. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, whitening_factors: list = None, random_seed: int = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8  # 80 features divided into 8 layers of 10 features each

        # Set block-specific whitening (normalization) factors
        if whitening_factors is None:
            self.whitening_factors = [1.0] * self.n_layers
        else:
            if len(whitening_factors) != self.n_layers:
                raise ValueError(f"whitening_factors must be a list of length {self.n_layers}.")
            self.whitening_factors = whitening_factors

        if random_seed is not None:
            np.random.seed(random_seed)

        # Precompute fixed random orthogonal permutation matrices P^(l) for each layer via QR decomposition
        self.P_matrices = []
        for _ in range(self.n_layers):
            A = np.random.randn(n_qubits, n_qubits)
            Q, _ = np.linalg.qr(A)
            self.P_matrices.append(Q)

    def _apply_ring_entanglement(self) -> None:
        """
        Apply local ring-based entanglement by applying CZ gates between each qubit and its nearest neighbor (cyclically).
        """
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

    def _apply_global_entanglement(self) -> None:
        """
        Apply global entanglement using complete pairwise CZ connectivity across all qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Optimized Whitening Feature Map with Ring and Global Entanglement.

        The 80-dimensional input x (normalized to [0, 1]) is divided into 8 blocks (layers) of 10 features each. For each layer l:
          1. Extract the 10-feature block corresponding to that layer.
          2. Apply the fixed whitening operator W by scaling the block with the corresponding whitening factor.
          3. Apply the fixed random orthogonal permutation P^(l) to the normalized block.
          4. Encode the resulting features via single-qubit rotations with angles computed as 2π times the corresponding
             (real part of the) feature value:
                 - Use RX rotations if l is odd.
                 - Use RY rotations if l is even.
          5. Apply a fixed RZ rotation of π/16 to each qubit.
          6. Apply a local ring-based entanglement using nearest-neighbor CZ gates.
        Finally, apply a global entanglement stage with complete pairwise CZ connectivity.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features: int = self.n_layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for l in range(1, self.n_layers + 1):
            start_idx = (l - 1) * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block_features = x[start_idx:end_idx]

            # Apply the fixed whitening operator: W(x) = whitening_factor * x
            whitened = self.whitening_factors[l - 1] * block_features

            # Apply the fixed random orthogonal permutation: compute transformed = P^(l) * (whitened)
            transformed = np.dot(self.P_matrices[l - 1], whitened)
            # Take the real part for rotation angle encoding
            transformed = np.real(transformed)

            # Encode the features: use RX for odd layers and RY for even layers
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(transformed[q])
                if l % 2 == 1:
                    qml.RX(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

            # Apply a fixed RZ rotation of π/16 to each qubit
            for q in range(self.n_qubits):
                qml.RZ(phi=np.pi/16, wires=[q])

            # Apply local ring-based entanglement
            self._apply_ring_entanglement()

        # Apply final global entanglement: complete pairwise CZ connectivity
        self._apply_global_entanglement()

        # Circuit construction complete. No measurement operations are included.
