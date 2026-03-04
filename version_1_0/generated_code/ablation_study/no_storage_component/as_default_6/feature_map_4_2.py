import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedHybridAxisPermutationFeatureMap(BaseFeatureMap):
    """
    Interleaved Hybrid Axis Permutation Feature Map.

    This feature map embeds an 80-dimensional PCA-reduced input into a 10-qubit quantum state by processing the data
    in 4 blocks, each containing 20 features. For each block b (1 ≤ b ≤ 4) the encoding follows a two-step procedure:
      1. First sublayer:
         - The first 10 features are scrambled via a fixed Fourier-based permutation operator, F^(b),
           and then scaled by an adaptive normalization factor α^(b) computed using robust statistics (median absolute deviation).
         - The resulting values are encoded onto the 10 qubits using RX rotations with angles 2π·(α^(b)·(F^(b)x)_q).
         - A ring entanglement is then applied via CZ gates between adjacent qubits (with periodic boundary conditions).

      2. Second sublayer:
         - The remaining 10 features of the block are processed using a fixed structured orthogonal permutation operator, R^(b)
           (implemented here as a circulant permutation matrix), and scaled by the same adaptive factor α^(b).
         - These values are encoded using RY rotations with angles 2π·(α^(b)·(R^(b)x)_q).
         - A fixed RZ rotation of π/12 is applied to each qubit to enhance the phase landscape.

    After each block, an intermediate entanglement operation is applied comprising both nearest-neighbor (ring) and
    next-nearest-neighbor CZ connections to capture local and mid-range correlations. Finally, a global entanglement
    layer with complete pairwise CZ connectivity aggregates all qubit interactions.

    Args:
        n_qubits (int, optional): Number of qubits to use. Defaults to 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # There are 4 blocks each with 20 features, so total features = 80
        self.n_blocks: int = 4
        self.total_features: int = self.n_blocks * 20
        
        # Fixed RZ rotation angle for the second sublayer
        self.rz_angle: float = np.pi / 12
        
        # Small constant to avoid division by zero in adaptive scaling
        self.epsilon: float = 1e-6
        
        # Precompute the base normalized Fourier matrix for permutation (dimension: n_qubits x n_qubits)
        self.F_base: np.ndarray = np.empty((self.n_qubits, self.n_qubits), dtype=complex)
        for i in range(self.n_qubits):
            for j in range(self.n_qubits):
                self.F_base[i, j] = np.exp(2j * np.pi * i * j / self.n_qubits) / np.sqrt(self.n_qubits)
        
        # Precompute Fourier-based permutation operators for the first sublayer of each block
        # For block b (1-indexed), we define F^(b) = (F_base)^b
        self.F_matrices = []
        for b in range(1, self.n_blocks + 1):
            F_b = np.linalg.matrix_power(self.F_base, b)
            self.F_matrices.append(F_b)
        
        # Precompute structured (orthogonal) permutation operators for the second sublayer of each block
        # Here, we use circulant permutation matrices with a cyclic shift equal to the block index b
        self.R_matrices = []
        for b in range(1, self.n_blocks + 1):
            R_b = self._circulant_permutation_matrix(self.n_qubits, shift=b)
            self.R_matrices.append(R_b)

    def _circulant_permutation_matrix(self, n: int, shift: int) -> np.ndarray:
        """Constructs an n x n circulant permutation matrix with a given cyclic shift."""
        P = np.zeros((n, n))
        for i in range(n):
            P[i, (i + shift) % n] = 1
        return P

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Interleaved Hybrid Axis Permutation Feature Map.

        The 80-dimensional input x is divided into 4 blocks of 20 features. For each block b:
          1. Compute an adaptive normalization factor α^(b) using the median absolute deviation of the block's features.
          2. First sublayer:
               - Extract the first 10 features of the block.
               - Apply the fixed Fourier-based permutation operator F^(b) and take the real part of the result.
               - Scale the permuted features by α^(b) and encode them onto the qubits using RX rotations
                 (angle = 2π·(α^(b)·feature)).
               - Apply a ring entanglement using CZ gates between adjacent qubits (with cyclic boundary).
          3. Second sublayer:
               - Extract the remaining 10 features of the block.
               - Apply the fixed structured permutation operator R^(b) and take the real part.
               - Scale these features by α^(b) and encode them using RY rotations (angle = 2π·(α^(b)·feature)).
               - Apply a fixed RZ rotation of π/12 to each qubit.
          4. Apply an intermediate entanglement block:
               - First, apply nearest-neighbor (ring) CZ entanglement.
               - Then, apply next-nearest-neighbor CZ entanglement.
        After processing all blocks, a final global entanglement is applied via complete pairwise CZ gates across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features} (4 blocks * 20 features), but got {x.shape[0]}.")
        
        # Process each of the 4 blocks
        for b in range(self.n_blocks):
            # Extract block b (20 features)
            start_idx = b * 20
            end_idx = start_idx + 20
            block_features = x[start_idx:end_idx]

            # Compute the adaptive normalization factor α^(b) using the median absolute deviation (MAD)
            median_val = np.median(block_features)
            mad = np.median(np.abs(block_features - median_val))
            alpha_b = 1.0 / (mad + self.epsilon)  # Avoid division by zero

            # --- First sublayer: process first 10 features using Fourier-based permutation ---
            first_half = block_features[:10]
            # Apply the precomputed Fourier-based permutation operator for block b
            permuted_first = np.dot(self.F_matrices[b], first_half)
            permuted_first = np.real(permuted_first)  # Use the real part for rotation encoding
            scaled_first = alpha_b * permuted_first
            # Encode via RX rotations: angle = 2π * (scaled feature)
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(scaled_first[q])
                qml.RX(phi=angle, wires=[q])
            
            # Apply local ring entanglement (nearest-neighbor CZ gates) between sublayers
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])

            # --- Second sublayer: process remaining 10 features using structured permutation ---
            second_half = block_features[10:]
            # Apply the precomputed structured permutation operator for block b
            permuted_second = np.dot(self.R_matrices[b], second_half)
            permuted_second = np.real(permuted_second)
            scaled_second = alpha_b * permuted_second
            # Encode via RY rotations: angle = 2π * (scaled feature)
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(scaled_second[q])
                qml.RY(phi=angle, wires=[q])
            
            # Apply fixed RZ rotation (π/12) on each qubit
            for q in range(self.n_qubits):
                qml.RZ(phi=self.rz_angle, wires=[q])
            
            # Intermediate entanglement block for block b
            # 1. Nearest-neighbor (ring) entanglement
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])
            # 2. Next-nearest-neighbor entanglement
            for q in range(self.n_qubits):
                next2_q = (q + 2) % self.n_qubits
                qml.CZ(wires=[q, next2_q])
            
        # Final global entanglement: complete pairwise CZ connectivity across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Circuit construction complete. No measurement operations are included.