import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedFourierLayeredFeatureMap(BaseFeatureMap):
    """
    Simplified Fourier Layered Feature Map.

    This feature map embeds an 80-dimensional PCA-reduced input (normalized to [0, 1]) into a 10-qubit quantum state
    by partitioning the input into 8 layers. For each layer l (1 ≤ l ≤ 8), a fixed Fourier-based permutation operator
    F^(l) is applied to scramble the 10-feature block. The transformed features are then encoded via single-qubit rotations:
      - RX rotations are used in odd layers (l odd).
      - RY rotations are used in even layers (l even).
    Each rotation angle is defined as 2π times the corresponding permuted feature value. A subsequent fixed RZ rotation
    with an angle of π/16 is applied to enrich phase information. Immediately after, a ring-based entanglement
    structure is implemented via nearest-neighbor CZ gates (with cyclic boundary conditions). Finally, a global entanglement
    stage with complete pairwise CZ connectivity integrates both local and long-range qubit interactions.

    This implementation adheres strictly to non-trainable linear transformations, combining classical PCA preprocessing
    with fixed quantum operations.

    Args:
        n_qubits (int, optional): Number of qubits to use. Defaults to 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # There are 8 layers since 80 features / 10 qubits = 8 layers
        self.n_layers: int = 8

        # Precompute the base normalized Fourier matrix F_base
        # F_base[j, k] = (1/sqrt(n_qubits)) * exp(2π i * j * k / n_qubits)
        self.F_base = np.empty((self.n_qubits, self.n_qubits), dtype=complex)
        for j in range(self.n_qubits):
            for k in range(self.n_qubits):
                self.F_base[j, k] = np.exp(2j * np.pi * j * k / self.n_qubits) / np.sqrt(self.n_qubits)

        # Precompute Fourier-based permutation operators for each layer
        # For layer l (1-indexed), F^(l) = (F_base)^l
        self.F_matrices = []
        for l in range(1, self.n_layers + 1):
            F_l = np.linalg.matrix_power(self.F_base, l)
            self.F_matrices.append(F_l)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Simplified Fourier Layered Feature Map.

        The input x is assumed to be an 80-dimensional vector (normalized to [0, 1]). It is partitioned into 8 blocks of 10 features.
        For each layer l:
          1. Extract the 10-feature block from x.
          2. Apply the fixed Fourier-based permutation operator F^(l) to scramble the features.
          3. Encode the resulting features onto the 10 qubits using single-qubit rotations:
                - RX rotations for odd layers (l odd).
                - RY rotations for even layers (l even).
             Each rotation angle is computed as 2π times the corresponding (real part of the) permuted feature value.
          4. Apply a fixed RZ rotation of π/16 to each qubit.
          5. Implement ring entanglement: for each qubit, apply a CZ gate with its nearest neighbor (cyclically).
        Finally, a full global entanglement stage is performed using complete pairwise CZ gates across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features} (8 layers * {self.n_qubits} features), but got {x.shape[0]}.")

        # Process each of the 8 layers sequentially
        for l in range(1, self.n_layers + 1):
            # Extract block of 10 features for layer l
            start_idx = (l - 1) * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block_features = x[start_idx:end_idx]
            
            # Apply Fourier-based permutation: F^(l)x
            permuted = np.dot(self.F_matrices[l - 1], block_features)
            # Use the real part for rotation encoding
            permuted = np.real(permuted)
            
            # Encode features via single-qubit rotations
            # Odd layers use RX, even layers use RY
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(permuted[q])
                if l % 2 == 1:
                    qml.RX(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

            # Apply fixed RZ rotation with angle π/16 on all qubits
            for q in range(self.n_qubits):
                qml.RZ(phi=np.pi/16, wires=[q])
            
            # Apply ring-based entanglement: CZ between each qubit and its neighbor (with periodic boundary conditions)
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])

        # Global entanglement: apply complete pairwise CZ gates across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Circuit construction complete. No measurement operations are included.
