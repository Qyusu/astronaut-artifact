import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridMultiStageHierarchicalFeatureMap(BaseFeatureMap):
    """
    Hybrid Multi-Stage Hierarchical Feature Map.

    This feature map embeds an 80-dimensional, PCA-reduced input into a 10-qubit quantum state by splitting the
    input into 8 layers (each with 10 features). For each layer l (1 ≤ l ≤ 8), a fixed permutation operator P^(l) is
    applied to the designated block of 10 features. In odd-numbered layers, a Fourier-based permutation operator is used
    while even-numbered layers employ a circulant matrix permutation. The permuted features are then linearly encoded
    into the quantum state via single-qubit rotations: RX rotations for odd layers and RY rotations for even layers, with
    each rotation angle given by 2π times the corresponding feature value. A fixed RZ rotation with a predetermined angle
    α_l is applied immediately after the rotation block. The values for α_l are set as follows:

         α₁ = π/16,  α₂ = π/12,  α₃ = π/10,  α₄ = π/8,  α₅ = π/8,  α₆ = π/10,  α₇ = π/12,  α₈ = π/16.

    Each layer is followed by an intermediate entanglement block that first applies nearest-neighbor CZ gates in a ring topology
    and then next-nearest-neighbor CZ connections, capturing both local and mid-range correlations. Finally, a global
    entanglement stage employing complete pairwise CZ gates aggregates all qubit interactions, ensuring that both fine-
    grained and long-range relationships are effectively represented.

    Args:
         n_qubits (int, optional): Number of qubits to use. Defaults to 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Total number of layers is fixed to 8 (80 features / n_qubits)
        self.n_layers: int = 8
        
        # Fixed RZ rotation angles for each layer
        self.rz_angles = [np.pi/16, np.pi/12, np.pi/10, np.pi/8, np.pi/8, np.pi/10, np.pi/12, np.pi/16]
        
        # Precompute the base normalized Fourier matrix for odd layers
        self.F_base: np.ndarray = np.empty((self.n_qubits, self.n_qubits), dtype=complex)
        for j in range(self.n_qubits):
            for k in range(self.n_qubits):
                self.F_base[j, k] = np.exp(2j * np.pi * j * k / self.n_qubits) / np.sqrt(self.n_qubits)
        
        # Precompute fixed permutation operators for each layer
        # For odd layers (l odd): use Fourier-based permutation operator: (F_base)^l
        # For even layers (l even): use a circulant permutation matrix with a cyclic shift of (l//2)
        self.P_matrices = []
        for l in range(1, self.n_layers + 1):
            if l % 2 == 1:
                # Fourier-based permutation operator for odd layers
                P = np.linalg.matrix_power(self.F_base, l)
            else:
                # Circulant permutation operator for even layers
                shift = l // 2
                P = self._circulant_permutation_matrix(self.n_qubits, shift)
            self.P_matrices.append(P)

    def _circulant_permutation_matrix(self, n: int, shift: int) -> np.ndarray:
        """
        Constructs a circulant permutation matrix of size n with a given cyclic shift.

        Args:
            n (int): Dimension of the matrix.
            shift (int): The cyclic shift amount.

        Returns:
            np.ndarray: An n x n circulant permutation matrix.
        """
        P = np.zeros((n, n))
        for i in range(n):
            P[i, (i + shift) % n] = 1
        return P

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the Hybrid Multi-Stage Hierarchical Feature Map.

        The 80-dimensional input vector x (assumed normalized in [0, 1]) is split into 8 consecutive blocks of 10 features.
        For each layer l (1-indexed):
          1. Extract the block of 10 features and apply the fixed permutation operator P^(l) to obtain a permuted feature
             vector.
          2. Embed the permuted features into the quantum state using single-qubit rotations:
                - RX rotations for odd layers (l odd).
                - RY rotations for even layers (l even).
             Each rotation angle is computed as 2π times the corresponding permuted feature value.
          3. Apply a fixed RZ rotation of angle α_l (predefined for each layer) to each qubit.
          4. Execute an intermediate entanglement block:
                - First, apply nearest-neighbor CZ gates in a ring (cyclic connectivity).
                - Then, apply next-nearest-neighbor CZ gates to capture mid-range correlations.
        After processing all 8 layers, a final global entanglement stage is applied using complete pairwise CZ gates
        to integrate all qubit interactions.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features} (n_layers * n_qubits), but got {x.shape[0]}.")
        
        # Process each layer sequentially
        for l in range(1, self.n_layers + 1):
            # Extract the block of features for this layer
            start_idx = (l - 1) * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block_features = x[start_idx:end_idx]
            
            # Apply the fixed permutation operator P^(l)
            # The resulting vector may be complex; take its real part for rotation encoding
            permuted = np.dot(self.P_matrices[l - 1], block_features)
            permuted = np.real(permuted)
            
            # Embed features using single-qubit rotations
            # Odd layers use RX rotations; even layers use RY rotations
            if l % 2 == 1:
                for q in range(self.n_qubits):
                    angle = 2 * np.pi * float(permuted[q])
                    qml.RX(phi=angle, wires=[q])
            else:
                for q in range(self.n_qubits):
                    angle = 2 * np.pi * float(permuted[q])
                    qml.RY(phi=angle, wires=[q])
            
            # Apply fixed RZ rotation with angle α_l on all qubits
            for q in range(self.n_qubits):
                qml.RZ(phi=self.rz_angles[l - 1], wires=[q])
            
            # Intermediate entanglement block U_int^(l)
            # 1. Nearest-neighbor ring entanglement: CZ between each qubit and its immediate neighbor (with cyclic boundary)
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])
            # 2. Next-nearest-neighbor entanglement: CZ between each qubit and the qubit two positions ahead
            for q in range(self.n_qubits):
                next2_q = (q + 2) % self.n_qubits
                qml.CZ(wires=[q, next2_q])
        
        # Final global entanglement: complete pairwise CZ connectivity across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Circuit construction is complete. No measurement operations are included.