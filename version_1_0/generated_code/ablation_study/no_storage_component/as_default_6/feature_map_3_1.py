import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalFourierPermutationFeatureMap(BaseFeatureMap):
    """
    Hierarchical Fourier Permutation Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input (with values in [0, 1]) into a 10-qubit circuit
    through 8 sequential layers organized into 4 blocks. In each layer, a fixed Fourier-based permutation operator
    (implemented as a normalized discrete Fourier transform raised to an integer power) is applied to a block of 10
    features, which mixes the features while preserving amplitude. In odd-numbered layers (1, 3, 5, 7) the permuted
    features parameterize RY rotations on each qubit, and in even-numbered layers (2, 4, 6, 8) they parameterize RX
    rotations. A small fixed RZ rotation with angle π/8 is applied immediately after each rotation and local ring
    entanglement (implemented via CZ gates on neighboring qubits in a cyclic topology) to diversify the phase profile.
    Finally, a global entanglement layer is implemented using complete pairwise CZ gates to fuse local and global
    correlations, thereby enhancing the expressiveness of quantum kernels for QSVM classification.

    The Fourier-based permutation operator for a given layer is defined as the normalized DFT matrix raised
    to the power corresponding to the (1-indexed) layer number, i.e.
        F^(l) = (F)^l, where F[j, k] = (1/sqrt(n_qubits)) * exp(2π i j k / n_qubits).

    Args:
        n_qubits (int, optional): Number of qubits to use. Defaults to 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # The total number of layers is fixed to 8 (80 features / n_qubits)
        self.n_layers: int = 8
        # Number of blocks (each block contains 2 layers)
        self.n_blocks: int = self.n_layers // 2
        # Fixed RZ rotation angle used after each rotation-entanglement step
        self.rz_angle: float = np.pi / 8

        # Precompute the base normalized Fourier matrix F of dimension n_qubits
        # F[j, k] = (1/sqrt(n_qubits)) * exp(2π i * j * k / n_qubits)
        self.base_F: np.ndarray = np.empty((n_qubits, n_qubits), dtype=complex)
        for j in range(n_qubits):
            for k in range(n_qubits):
                self.base_F[j, k] = np.exp(2j * np.pi * j * k / n_qubits) / np.sqrt(n_qubits)

    def _fourier_transform(self, layer: int, features: np.ndarray) -> np.ndarray:
        """
        Apply the Fourier-based permutation operator for a given layer to the input feature vector.

        Args:
            layer (int): The (1-indexed) layer number. The operator used is F^(layer), with F being the normalized DFT.
            features (np.ndarray): A 1D array of features of length n_qubits.

        Returns:
            np.ndarray: The real part of the permuted feature vector.
        """
        # Compute the Fourier operator for this layer: F^(layer) using matrix power
        F_layer = np.linalg.matrix_power(self.base_F, layer)
        transformed = np.dot(F_layer, features)
        # Return only the real component for rotation angle encoding
        return np.real(transformed)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hierarchical Fourier Permutation Feature Map.

        The input x (of shape (80,)) is divided into 8 layers (each of 10 features).
        For each block (of 2 layers):
          1. Odd layer (1-indexed):
             - Extract 10 features and apply the Fourier-based permutation operator F^(l) with l = (2k-1).
             - Apply RY rotations on each qubit with angle = 2π times the resulting feature component.
             - Apply local ring entanglement using CZ gates between neighboring qubits (periodic boundary conditions).
             - Apply a fixed RZ rotation of π/8 on all qubits.
          2. Even layer (1-indexed):
             - Extract the next 10 features and apply the Fourier-based permutation operator F^(l) with l = (2k).
             - Apply RX rotations on each qubit with angle = 2π times the resulting feature component.
             - Apply local ring entanglement (ring of CZ gates).
             - Apply a fixed RZ rotation of π/8 on all qubits.
        After all 8 layers, global entanglement is applied via complete pairwise CZ gates across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features: int = self.n_layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features} (n_layers * n_qubits), but got {x.shape[0]}.")

        # Process the circuit in blocks; each block consists of 2 layers
        for block in range(self.n_blocks):
            # --- Odd layer (1-indexed layer number = 2*block + 1) ---
            odd_layer_num = 2 * block + 1  # 1, 3, 5, 7
            start_idx = (odd_layer_num - 1) * self.n_qubits  # index in x for odd layer
            features_odd = x[start_idx: start_idx + self.n_qubits]
            # Apply the Fourier-based permutation: F^(odd_layer_num)
            permuted_features_odd = self._fourier_transform(odd_layer_num, features_odd)
            # Apply RY rotations on each qubit using the permuted features
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(permuted_features_odd[q])
                qml.RY(phi=angle, wires=[q])
            
            # Apply local ring entanglement: CZ between each qubit and its neighbor (cyclic)
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])
            
            # Apply fixed RZ rotation (π/8) on all qubits
            for q in range(self.n_qubits):
                qml.RZ(phi=self.rz_angle, wires=[q])
            
            # --- Even layer (1-indexed layer number = 2*block + 2) ---
            even_layer_num = 2 * block + 2  # 2, 4, 6, 8
            start_idx = (even_layer_num - 1) * self.n_qubits  # index in x for even layer
            features_even = x[start_idx: start_idx + self.n_qubits]
            # Apply the Fourier-based permutation: F^(even_layer_num)
            permuted_features_even = self._fourier_transform(even_layer_num, features_even)
            # Apply RX rotations on each qubit using the permuted features
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(permuted_features_even[q])
                qml.RX(phi=angle, wires=[q])
            
            # Apply local ring entanglement
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])
            
            # Apply fixed RZ rotation (π/8) after the even layer
            for q in range(self.n_qubits):
                qml.RZ(phi=self.rz_angle, wires=[q])
        
        # --- Global entanglement ---
        # Apply complete pairwise CZ gates to entangle all qubits globally
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # End of circuit construction. No measurement operations are included.