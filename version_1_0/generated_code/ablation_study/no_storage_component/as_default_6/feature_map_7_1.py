import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridNormalizedLayeredFeatureMapWithLadderEntanglement(BaseFeatureMap):
    """
    Hybrid Normalized Layered Feature Map with Ladder Entanglement.

    This feature map embeds an 80-dimensional PCA-reduced input (normalized to [0,1]) into a 10-qubit quantum state by
    partitioning the input into 8 layers (each handling 10 features). For each layer l (1 ≤ l ≤ 8):
      1. A fixed linear normalization operator N (implemented as a scaling factor) is applied to the features to
         optimize the 2π rotation angles.
      2. A hybrid permutation operator P^(l) = R^(l) · H is applied to the 10-feature block, where H is a fixed Hadamard
         matrix and R^(l) is a fixed random orthogonal matrix (approximating a unitary 2-design).
      3. The permuted and normalized features are encoded via single-qubit rotations:
             - RX rotations for odd layers
             - RY rotations for even layers
         with rotation angles given by 2π · [N(P^(l)x)]_q for each qubit q.
      4. A fixed RZ rotation with an angle of π/16 is applied to each qubit to enrich phase information.
      5. Entanglement is applied in three stages:
             (a) Local ring-based entanglement: CZ gates between nearest-neighbor qubits (cyclic).
             (b) Intermediate ladder entanglement: CZ gates between qubit pairs (0,1), (2,3), (4,5), (6,7), (8,9).
             (c) Final global entanglement: complete pairwise CZ connectivity.

    Args:
        n_qubits (int, optional): Number of qubits. Defaults to 10.
        normalization_factor (float, optional): Scaling factor for the linear normalization operator N. Defaults to 1.0.
        random_seed (int, optional): Seed for reproducibility. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, normalization_factor: float = 1.0, random_seed: int = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = 8  # 80 features partitioned into 8 layers of 10 features each
        self.norm_factor = normalization_factor

        if random_seed is not None:
            np.random.seed(random_seed)

        # Obtain a fixed Hadamard matrix H of dimension n_qubits.
        # Note: A true Hadamard matrix exists for orders 1,2 or multiples of 4. For other sizes (e.g. 10), we use the identity
        # as a surrogate to maintain linearity.
        if int(np.log2(n_qubits)) == np.log2(n_qubits):
            self.fixed_H = self._hadamard(n_qubits)  # Use Sylvester construction if possible
        else:
            self.fixed_H = np.eye(n_qubits)

        # Precompute a fixed random orthogonal matrix R^(l) for each layer using QR decomposition
        self.R_matrices = []
        for _ in range(self.n_layers):
            A = np.random.randn(n_qubits, n_qubits)
            Q, _ = np.linalg.qr(A)
            self.R_matrices.append(Q)

        # Define the hybrid permutation operators P^(l) = R^(l) * H for each layer
        self.P_matrices = []
        for l in range(self.n_layers):
            P_l = np.dot(self.R_matrices[l], self.fixed_H)
            self.P_matrices.append(P_l)

    def _hadamard(self, n: int) -> np.ndarray:
        """
        Generates a Hadamard matrix of order n using Sylvester's construction when possible.
        This function assumes that n is a power of 2. For other n, this method is not applicable.

        Args:
            n (int): Dimension of the Hadamard matrix.

        Returns:
            np.ndarray: An n x n Hadamard matrix normalized by 1/sqrt(n).
        """
        if n == 1:
            return np.array([[1]])
        else:
            H = np.array([[1, 1], [1, -1]])
            while H.shape[0] < n:
                H = np.kron(H, np.array([[1, 1], [1, -1]]))
            # Trim to n x n if necessary
            H = H[:n, :n]
            return H / np.sqrt(n)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hybrid Normalized Layered Feature Map with Ladder Entanglement.

        The 80-dimensional input x (normalized to [0,1]) is partitioned into 8 layers of 10 features each. For each layer l:
          1. Extract the 10-feature block from x.
          2. Apply the hybrid permutation operator P^(l) = R^(l) * H and then the fixed linear normalization N (scaling by norm_factor).
          3. Encode the resulting features onto the 10 qubits using single-qubit rotations:
              - RX rotations for odd layers (l odd)
              - RY rotations for even layers (l even)
             with rotation angles = 2π * [normalized feature]_q.
          4. Apply a fixed RZ rotation of π/16 to each qubit.
          5. Apply local ring entanglement: CZ gates between each qubit and its nearest neighbor in a cyclic topology.
          6. Apply intermediate ladder entanglement: CZ gates between qubit pairs (0,1), (2,3), (4,5), (6,7), (8,9).
        After processing all layers, apply global entanglement using complete pairwise CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for l in range(1, self.n_layers + 1):
            # Extract the block of 10 features for the current layer
            start_idx = (l - 1) * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block_features = x[start_idx:end_idx]
            
            # Apply hybrid permutation and normalization: N(P^(l)x)
            transformed = np.dot(self.P_matrices[l - 1], block_features)
            # Take real part and apply linear normalization
            norm_features = self.norm_factor * np.real(transformed)
            
            # Encode features using single-qubit rotations with 2π scaling
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(norm_features[q])
                if l % 2 == 1:
                    qml.RX(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])
            
            # Apply fixed RZ rotation of π/16 to each qubit
            for q in range(self.n_qubits):
                qml.RZ(phi=np.pi/16, wires=[q])
            
            # Stage 1: Local ring entanglement (nearest-neighbor entanglement in a circle)
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])
            
            # Stage 2: Intermediate ladder entanglement (link qubit pairs: (0,1), (2,3), ... , (8,9))
            for q in range(0, self.n_qubits, 2):
                if q+1 < self.n_qubits:
                    qml.CZ(wires=[q, q+1])
            
        # Stage 3: Final global entanglement (complete pairwise CZ gates)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Circuit construction complete. No measurement operations are included.
