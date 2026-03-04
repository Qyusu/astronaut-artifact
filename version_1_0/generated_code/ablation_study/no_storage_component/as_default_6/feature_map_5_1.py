import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridSequentialPermutationMultiConnectivityFeatureMap(BaseFeatureMap):
    """
    Hybrid Sequential Permutation and Multi-Connectivity Feature Map.

    This feature map embeds a normalized 80-dimensional PCA-reduced input into a 10-qubit quantum state by partitioning
    the input into 8 segments (layers), each corresponding to a 10-qubit register. For each layer l (1 ≤ l ≤ 8), a composite
    permutation operator H^(l) = C^(l)F^(l) is applied to the 10 features, where F^(l) is a Fourier-based permutation operator
    and C^(l) is a circulant transformation (implemented as a circulant permutation matrix with cyclic shift equal to l).
    The permuted features are then encoded into the quantum state using single-qubit rotations:
      - RX rotations are used for odd-numbered layers.
      - RY rotations are used for even-numbered layers.
    The rotation angles are given by 2π times the corresponding (real part of the) permuted feature value.
    Following the primary rotation block, a fixed RZ rotation with a predetermined angle α_l is applied to each qubit
    (with a default sequence: [π/16, π/12, π/10, π/8, π/8, π/10, π/12, π/16]).
    Next, an intermediate entanglement block enforces subgraph connectivity by grouping the 10 qubits into two sets of
    five (qubits 0–4 and 5–9) and applying complete intra-group CZ connections. Finally, a global entanglement stage
    using full pairwise CZ gates aggregates all qubit interactions.

    Args:
        n_qubits (int, optional): Number of qubits to use. Defaults to 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Total number of layers is fixed to 8 (80 features / n_qubits)
        self.n_layers: int = 8
        
        # Define fixed RZ rotation angles for each layer (αₗ) as a list of length 8
        self.alpha_list = [np.pi/16, np.pi/12, np.pi/10, np.pi/8, np.pi/8, np.pi/10, np.pi/12, np.pi/16]
        
        # Precompute the base normalized Fourier matrix (F_base) of dimension n_qubits x n_qubits
        self.F_base = np.empty((self.n_qubits, self.n_qubits), dtype=complex)
        for i in range(self.n_qubits):
            for j in range(self.n_qubits):
                self.F_base[i, j] = np.exp(2j * np.pi * i * j / self.n_qubits) / np.sqrt(self.n_qubits)
        
        # Precompute the composite permutation operators H^(l) = C^(l) F^(l) for each layer l (1-indexed)
        self.H_matrices = []
        for l in range(1, self.n_layers + 1):
            # Fourier-based permutation: F^(l) = (F_base)^l
            F_l = np.linalg.matrix_power(self.F_base, l)
            # Circulant transformation: C^(l) is a circulant permutation matrix with cyclic shift equal to l
            C_l = self._circulant_permutation_matrix(self.n_qubits, shift=l)
            # Composite operator H^(l) = C^(l) * F^(l)
            H_l = np.dot(C_l, F_l)
            self.H_matrices.append(H_l)

    def _circulant_permutation_matrix(self, n: int, shift: int) -> np.ndarray:
        """
        Constructs an n x n circulant permutation matrix with a given cyclic shift.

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

    def _apply_intra_group_entanglement(self) -> None:
        """
        Applies intra-group entanglement by grouping the qubits into two sets (0-4 and 5-9) and applying complete
        pairwise CZ gates within each group.
        """
        group1 = list(range(0, self.n_qubits // 2))
        group2 = list(range(self.n_qubits // 2, self.n_qubits))
        # Intra-group entanglement for group1
        for i in range(len(group1)):
            for j in range(i + 1, len(group1)):
                qml.CZ(wires=[group1[i], group1[j]])
        # Intra-group entanglement for group2
        for i in range(len(group2)):
            for j in range(i + 1, len(group2)):
                qml.CZ(wires=[group2[i], group2[j]])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the Hybrid Sequential Permutation and Multi-Connectivity Feature Map.

        The 80-dimensional input x (assumed to be normalized to [0, 1]) is divided into 8 segments (each with 10 features).
        For each layer l (1-indexed):
          1. Extract the block of 10 features and apply the composite permutation operator H^(l) to obtain a permuted
             feature vector. The real part of the result is used for encoding.
          2. Encode the permuted features onto the 10-qubit register using single-qubit rotations:
                 - RX rotations for odd layers (l odd).
                 - RY rotations for even layers (l even).
             The rotation angle for qubit q is computed as 2π times the q-th element of the permuted feature vector.
          3. Apply a fixed RZ rotation with angle αₗ (from self.alpha_list) on each qubit.
          4. Apply an intermediate entanglement block that enforces subgraph connectivity by grouping the qubits into
             two sets (0–4 and 5–9) with complete intra-group CZ connections.
        After processing all 8 layers, a final global entanglement stage is applied using complete pairwise CZ gates across
        all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features} (8 layers * {self.n_qubits} qubits), but got {x.shape[0]}.")
        
        # Process each of the 8 layers sequentially
        for l in range(1, self.n_layers + 1):
            # Extract the block of features for layer l
            start_idx = (l - 1) * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block_features = x[start_idx:end_idx]
            
            # Apply the composite permutation operator H^(l)
            # The result may be complex; take the real part for rotation encoding
            permuted_features = np.dot(self.H_matrices[l - 1], block_features)
            permuted_features = np.real(permuted_features)
            
            # Apply single-qubit rotations based on layer parity
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(permuted_features[q])
                if l % 2 == 1:
                    # Odd layer: RX rotation
                    qml.RX(phi=angle, wires=[q])
                else:
                    # Even layer: RY rotation
                    qml.RY(phi=angle, wires=[q])
            
            # Apply a fixed RZ rotation with predetermined angle αₗ on all qubits
            for q in range(self.n_qubits):
                qml.RZ(phi=self.alpha_list[l - 1], wires=[q])
            
            # Apply the intermediate entanglement block: intra-group connectivity
            self._apply_intra_group_entanglement()
        
        # Apply final global entanglement: complete pairwise CZ connectivity across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Circuit construction complete. No measurement operations are included.