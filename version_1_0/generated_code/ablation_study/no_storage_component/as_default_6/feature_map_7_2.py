import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridNormalizedLayeredFeatureMapWithLadderEntanglement(BaseFeatureMap):
    """
    Hybrid Normalized Layered Feature Map with Ladder Entanglement.

    This feature map embeds an 80-dimensional PCA-reduced input (normalized to [0,1]) into a 10-qubit quantum state by
    partitioning the input into 8 layers (10 features per layer). For each layer l (1 ≤ l ≤ 8):
      1. A fixed linear normalization operator N (implemented as a scaling factor) is applied to the features, ensuring
         that the 2π rotation angles are well-scaled.
      2. A layer-dependent hybrid permutation operator P^(l) is applied to the 10-feature block:
             - For odd layers, P^(l) is a Fourier-based permutation (F), capturing inherent frequency representations.
             - For even layers, P^(l) is a random orthogonal permutation (R) that preserves geometric distances.
      3. The normalized, permuted features are encoded via single-qubit rotations:
             - RX rotations are used for odd layers
             - RY rotations are used for even layers
         with rotation angles given by 2π times the corresponding feature value.
      4. A fixed RZ rotation of π/16 is applied to each qubit to impart a uniform phase shift.
      5. Entanglement is applied in three stages:
             (a) Local ring-based entanglement using nearest-neighbor CZ gates (cyclic connectivity).
             (b) Intermediate binary tree–like (ladder) entanglement that hierarchically fuses paired qubits.
             (c) Final global entanglement using complete pairwise CZ connectivity.

    Args:
        n_qubits (int, optional): Number of qubits to use. Defaults to 10.
        normalization_factor (float, optional): Scaling factor for the normalization operator N. Defaults to 1.0.
        random_seed (int, optional): Seed for reproducibility. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, normalization_factor: float = 1.0, random_seed: int = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = 8  # 80 features partitioned into 8 layers of 10 features each
        self.norm_factor = normalization_factor

        if random_seed is not None:
            np.random.seed(random_seed)

        # Precompute the base normalized Fourier matrix (F_base) of dimension n_qubits x n_qubits
        # F_base[j, k] = (1/sqrt(n_qubits)) * exp(2π i * j * k / n_qubits)
        self.F_base = np.empty((self.n_qubits, self.n_qubits), dtype=complex)
        for j in range(self.n_qubits):
            for k in range(self.n_qubits):
                self.F_base[j, k] = np.exp(2j * np.pi * j * k / self.n_qubits) / np.sqrt(self.n_qubits)

        # Precompute the hybrid permutation operators P^(l) for each layer
        # For odd layers, use a Fourier-based permutation: P = (F_base)^(l) (we raise F_base to the l-th power)
        # For even layers, use a random orthogonal permutation (using QR decomposition)
        self.P_matrices = []
        for l in range(1, self.n_layers + 1):
            if l % 2 == 1:
                # Odd layer: Fourier-based permutation operator
                P_l = np.linalg.matrix_power(self.F_base, l)
            else:
                # Even layer: generate a random orthogonal matrix
                A = np.random.randn(self.n_qubits, self.n_qubits)
                Q, _ = np.linalg.qr(A)
                P_l = Q
            self.P_matrices.append(P_l)

    def _apply_ring_entanglement(self) -> None:
        """Apply local ring-based entanglement using CZ gates between adjacent qubits (with cyclic boundary conditions)."""
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

    def _apply_tree_entanglement(self, wires: list) -> None:
        """
        Apply binary tree–like (ladder) entanglement by recursively pairing adjacent qubits.

        Args:
            wires (list): List of qubit indices to entangle in a tree structure.
        """
        current_wires = wires.copy()
        while len(current_wires) > 1:
            # Pair adjacent qubits and apply a CZ gate
            paired = []
            for i in range(0, len(current_wires) - 1, 2):
                qml.CZ(wires=[current_wires[i], current_wires[i+1]])
                paired.append(current_wires[i])
            # If there's an odd qubit out, carry it to the next level
            if len(current_wires) % 2 == 1:
                paired.append(current_wires[-1])
            current_wires = paired

    def _apply_global_entanglement(self) -> None:
        """Apply global entanglement: complete pairwise CZ connectivity across all qubits."""
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Tree-Structured Hybrid Normalized Feature Map.

        The 80-dimensional input x (normalized to [0,1]) is divided into 8 layers (each with 10 features).
        For each layer l (1-indexed):
          1. Extract the 10-feature block from x.
          2. Apply the hybrid permutation operator P^(l) to scramble the block, then apply the fixed linear normalization N
             (by scaling with norm_factor).
          3. Encode the resulting features onto the 10-qubit register using single-qubit rotations:
                 - If l is odd: RX rotations
                 - If l is even: RY rotations
             with rotation angles = 2π * [N(P^(l)x)]_q.
          4. Apply a fixed RZ rotation of π/16 to each qubit.
          5. Apply local ring-based entanglement (nearest-neighbor CZ gates in a ring).
          6. Apply intermediate tree (binary ladder) entanglement using a recursive pairing of qubits.
        After all layers, apply a final global entanglement stage using complete pairwise CZ connectivity.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for l in range(1, self.n_layers + 1):
            # Extract the block of 10 features for layer l
            start_idx = (l - 1) * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block_features = x[start_idx:end_idx]

            # Apply the hybrid permutation operator P^(l) and linear normalization N
            transformed = np.dot(self.P_matrices[l - 1], block_features)
            norm_features = self.norm_factor * np.real(transformed)

            # Encode the normalized features using single-qubit rotations with 2π scaling
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(norm_features[q])
                if l % 2 == 1:
                    qml.RX(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

            # Apply a fixed RZ rotation of π/16 to each qubit
            for q in range(self.n_qubits):
                qml.RZ(phi=np.pi/16, wires=[q])

            # Apply local ring-based entanglement
            self._apply_ring_entanglement()

            # Apply intermediate tree (binary ladder) entanglement
            self._apply_tree_entanglement(list(range(self.n_qubits)))

        # Apply final global entanglement: complete pairwise CZ connectivity
        self._apply_global_entanglement()

        # Circuit construction complete. No measurement operations are included.
