import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedFourierNormalizedFeatureMapWithTreeEntanglement(BaseFeatureMap):
    """
    Simplified Fourier Normalized Feature Map with Tree Entanglement.

    This feature map embeds an 80-dimensional PCA-reduced input (with values normalized to [0, 1]) into a 10-qubit quantum state.
    The input is partitioned into 8 layers, each containing 10 features. For each layer l (1 ≤ l ≤ 8):
      1. A fixed linear normalization operator N (implemented as a scaling by a fixed normalization_factor) is applied to the
         10-feature block, ensuring that subsequent 2π scaling produces meaningful rotation angles.
      2. A fixed Fourier-based permutation operator F^(l) is applied to scramble the ordering of the features. This operator
         is derived from a normalized discrete Fourier transform (DFT) matrix raised to the l-th power.
      3. The permuted (and normalized) features are encoded via single-qubit rotations:
             - RX rotations are used if l is odd,
             - RY rotations if l is even,
         with rotation angles given by 2π times the corresponding real part of the permuted feature value.
      4. A fixed RZ rotation of π/16 is applied on each qubit to uniformly enrich the phase.
      5. Intermediate entanglement is introduced via a binary tree (or ladder) structure that fuses neighboring qubits
         hierarchically, capturing local correlations.
    After processing all layers sequentially, a final global entanglement stage with complete pairwise CZ connectivity
    is applied to integrate all qubit interactions.

    Args:
        n_qubits (int, optional): Number of qubits. Defaults to 10.
        normalization_factor (float, optional): Scaling factor for the normalization operator N. Defaults to 1.0.
    """

    def __init__(self, n_qubits: int = 10, normalization_factor: float = 1.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = 8  # 80 features / 10 qubits per layer
        self.norm_factor = normalization_factor

        # Precompute the base normalized Fourier matrix (F_base)
        # F_base[j, k] = (1/sqrt(n_qubits)) * exp(2π i * j * k / n_qubits)
        self.F_base = np.empty((self.n_qubits, self.n_qubits), dtype=complex)
        for j in range(self.n_qubits):
            for k in range(self.n_qubits):
                self.F_base[j, k] = np.exp(2j * np.pi * j * k / self.n_qubits) / np.sqrt(self.n_qubits)

        # Precompute the Fourier-based permutation operators for each layer
        # For layer l (1-indexed), F^(l) = (F_base)^l
        self.F_matrices = []
        for l in range(1, self.n_layers + 1):
            F_l = np.linalg.matrix_power(self.F_base, l)
            self.F_matrices.append(F_l)

    def _apply_tree_entanglement(self, wires: list) -> None:
        """
        Apply binary tree (hierarchical) entanglement by recursively pairing adjacent qubits.

        Args:
            wires (list): List of qubit indices to entangle in a tree structure.
        """
        current_wires = wires.copy()
        while len(current_wires) > 1:
            paired = []
            for i in range(0, len(current_wires) - 1, 2):
                qml.CZ(wires=[current_wires[i], current_wires[i + 1]])
                paired.append(current_wires[i])
            if len(current_wires) % 2 == 1:
                paired.append(current_wires[-1])
            current_wires = paired

    def _apply_global_entanglement(self) -> None:
        """
        Apply global entanglement using complete pairwise CZ gates across all qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Simplified Fourier Normalized Feature Map with Tree Entanglement.

        The 80-dimensional input x (normalized to [0, 1]) is divided into 8 layers of 10 features each. For each layer l:
          1. Extract the 10-feature block from x.
          2. Apply the fixed normalization operator N by scaling the block with norm_factor.
          3. Apply the fixed Fourier-based permutation operator F^(l) to scramble the normalized features.
          4. Encode the resulting features onto the 10-qubit register using single-qubit rotations:
                - Use RX rotations if l is odd.
                - Use RY rotations if l is even.
             Each rotation angle is computed as 2π multiplied by the corresponding feature value (taken as the real part).
          5. Apply a fixed RZ rotation of π/16 to each qubit.
          6. Apply intermediate tree (binary) entanglement to fuse local qubit pairs hierarchically.
        After all layers are processed, apply a final global entanglement stage with complete pairwise CZ connectivity.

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

            # Apply normalization: multiply by the fixed normalization factor
            normalized_features = self.norm_factor * block_features

            # Apply Fourier-based permutation: F^(l) x normalized_features
            permuted = np.dot(self.F_matrices[l - 1], normalized_features)
            # Use the real part for rotation angle encoding
            permuted = np.real(permuted)

            # Encode the features using single-qubit rotations with 2π scaling
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(permuted[q])
                if l % 2 == 1:
                    qml.RX(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

            # Apply fixed RZ rotation of π/16 on each qubit
            for q in range(self.n_qubits):
                qml.RZ(phi=np.pi/16, wires=[q])

            # Apply intermediate tree (binary) entanglement for the current layer
            self._apply_tree_entanglement(list(range(self.n_qubits)))

        # Apply final global entanglement: complete pairwise CZ connectivity across all qubits
        self._apply_global_entanglement()

        # Circuit construction complete. No measurement operations are included.
