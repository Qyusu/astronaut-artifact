import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedHybridPermutationMultiPatternEntanglementFeatureMap(BaseFeatureMap):
    """
    Interleaved Hybrid Permutation with Multi-Pattern Entanglement Feature Map.

    This feature map embeds a normalized 80-dimensional PCA-reduced input into a 10-qubit state by partitioning the input
    into 4 blocks (each with 20 features). Within each block, two complementary sublayers are applied:
      1. First sublayer (Fourier branch):
         - The first 10 features are scrambled via a Fourier-based permutation operator F^(b) (precomputed as (F_base)^(b+1)).
         - The permuted values are encoded using RX rotations, with rotation angles 2π times the transformed feature values.
         - A ring entanglement (CZ between adjacent qubits in a cyclic topology) is applied to accentuate local correlations.
      2. Second sublayer (Composite branch):
         - The remaining 10 features are processed via a composite permutation Q^(b) = C^(b) · R^(b), where R^(b) is a fixed random
           orthogonal transformation and C^(b) is a circulant permutation matrix (with cyclic shift equal to b+1).
         - The resulting features are encoded using RY rotations, with rotation angles 2π times the transformed values.
         - A fixed RZ rotation with a small angle θ_b (default π/12) is then applied to each qubit.
      3. Fusion and intermediate entanglement:
         - The two sublayers are fused by applying star connectivity entanglement (using qubit 0 as the center).
         - Additional next-nearest-neighbor (NNN) entanglement (CZ between each qubit and its neighbor two positions ahead) helps mix
           the two patterns further.
    Finally, a global entanglement stage with complete pairwise CZ connectivity integrates all qubit interactions.

    Args:
        n_qubits (int, optional): Number of qubits to use. Defaults to 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # We partition the 80-dimensional input into 4 blocks of 20 features each
        self.n_blocks: int = 4
        self.total_features: int = self.n_blocks * 20  # 80 features in total
        
        # Fixed small angle for RZ rotation in the composite branch for each block
        # Here we choose the same angle for simplicity; one may customize these per block if needed
        self.theta_list = [np.pi / 12] * self.n_blocks
        
        # Precompute the base normalized Fourier matrix of dimension n_qubits x n_qubits
        self.F_base = np.empty((self.n_qubits, self.n_qubits), dtype=complex)
        for i in range(self.n_qubits):
            for j in range(self.n_qubits):
                self.F_base[i, j] = np.exp(2j * np.pi * i * j / self.n_qubits) / np.sqrt(self.n_qubits)
        
        # Precompute Fourier-based permutation operators F^(b) for the first sublayer in each block
        # For block b (0-indexed), we define F^(b) = (F_base)^(b+1)
        self.F_matrices = []
        for b in range(self.n_blocks):
            F_matrix = np.linalg.matrix_power(self.F_base, b + 1)
            self.F_matrices.append(F_matrix)
        
        # Precompute composite permutation operators Q^(b) for the second sublayer in each block
        # Q^(b) = C^(b) · R^(b), where R^(b) is a random orthogonal matrix and
        # C^(b) is a circulant permutation matrix with cyclic shift equal to (b+1).
        self.Q_matrices = []
        for b in range(self.n_blocks):
            # Generate a random orthogonal matrix R^(b) using QR decomposition
            A = np.random.randn(self.n_qubits, self.n_qubits)
            Q, _ = np.linalg.qr(A)
            # Generate circulant permutation matrix C^(b) with shift = b+1
            C = self._circulant_permutation_matrix(self.n_qubits, shift=b + 1)
            # Composite permutation
            composite = np.dot(C, Q)
            self.Q_matrices.append(composite)

    def _circulant_permutation_matrix(self, n: int, shift: int) -> np.ndarray:
        """
        Constructs an n x n circulant permutation matrix with a given cyclic shift.

        Args:
            n (int): Size of the matrix.
            shift (int): Cyclic shift amount.

        Returns:
            np.ndarray: An n x n circulant permutation matrix.
        """
        P = np.zeros((n, n))
        for i in range(n):
            P[i, (i + shift) % n] = 1
        return P

    def _apply_ring_entanglement(self) -> None:
        """Apply ring entanglement: CZ gates between adjacent qubits (with periodic boundary conditions)."""
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

    def _apply_star_entanglement(self) -> None:
        """Apply star connectivity entanglement: use qubit 0 as center connecting to all other qubits."""
        center = 0
        for q in range(1, self.n_qubits):
            qml.CZ(wires=[center, q])

    def _apply_next_nearest_neighbor_entanglement(self) -> None:
        """Apply next-nearest-neighbor entanglement: CZ gates between each qubit and the one two positions ahead."""
        for q in range(self.n_qubits):
            next2 = (q + 2) % self.n_qubits
            qml.CZ(wires=[q, next2])

    def _apply_global_entanglement(self) -> None:
        """Apply complete pairwise CZ entanglement across all qubits."""
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Interleaved Hybrid Permutation with Multi-Pattern Entanglement Feature Map.

        The 80-dimensional input (normalized to [0, 1]) is partitioned into 4 blocks of 20 features each. For each block b:
          1. The first 10 features are processed using a Fourier-based permutation F^(b) and encoded via RX rotations (2π scaling),
             followed by ring entanglement to link adjacent qubits.
          2. The remaining 10 features are processed using a composite permutation Q^(b) = C^(b)·R^(b) and encoded via RY rotations,
             then refined by a fixed RZ rotation with angle θ_b.
          3. The two sublayers are fused using star connectivity entanglement, followed by additional next-nearest-neighbor entanglement
             as an intermediate fusion step.
        After all blocks are processed, a final global entanglement stage (complete pairwise CZ gates) is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features} (4 blocks * 20 features), but got {x.shape[0]}.")

        # Process each block sequentially
        for b in range(self.n_blocks):
            # Extract block b features (20 features per block)
            start_idx = b * 20
            end_idx = start_idx + 20
            block_features = x[start_idx:end_idx]
            
            # Split block into two halves (each of 10 features)
            first_half = block_features[:10]
            second_half = block_features[10:]
            
            # --- Fourier branch (First sublayer) ---
            # Apply Fourier-based permutation F^(b) to the first half
            permuted_first = np.dot(self.F_matrices[b], first_half)
            # Use the real part for rotation encoding
            permuted_first = np.real(permuted_first)
            # Encode using RX rotations (angle = 2π * feature value)
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(permuted_first[q])
                qml.RX(phi=angle, wires=[q])
            # Enhance local correlations: ring entanglement
            self._apply_ring_entanglement()
            
            # --- Composite branch (Second sublayer) ---
            # Apply composite permutation Q^(b) = C^(b)·R^(b) to the second half
            permuted_second = np.dot(self.Q_matrices[b], second_half)
            permuted_second = np.real(permuted_second)
            # Encode using RY rotations (angle = 2π * feature value)
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(permuted_second[q])
                qml.RY(phi=angle, wires=[q])
            # Apply fixed RZ rotation with angle θ_b
            theta_b = self.theta_list[b]
            for q in range(self.n_qubits):
                qml.RZ(phi=theta_b, wires=[q])
            
            # Fuse the two sublayers: apply star connectivity entanglement (using qubit 0 as center)
            self._apply_star_entanglement()
            
            # Apply additional intermediate entanglement: next-nearest-neighbor connectivity
            self._apply_next_nearest_neighbor_entanglement()
            
        # Final global entanglement: complete pairwise CZ connectivity across all qubits
        self._apply_global_entanglement()
        
        # Circuit construction complete. No measurement operations are included.