import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Cyclic Data-Driven Adaptive Layers Map (Reduced Depth)

    This feature map processes an 80-dimensional PCA-reduced input using robust covariance analysis
    coupled with advanced statistical estimators to build overlapping feature windows that are resilient to outliers.
    Fixed eigenvalue weights are computed and normalized using skewness, kurtosis, and a robust median absolute deviation measure.
    The quantum register is initialized with Hadamard gates, followed by a fixed PCA-derived reorientation unitary.
    The circuit is built in 5 layers. In each layer the qubits undergo fixed rotations (RX, RY, and RZ with scaling factors
    π/3, π, and π/2 respectively) whose order is cyclically permuted in a data-driven manner. Following each rotation block,
    a fixed hybrid entanglement layer is applied consisting solely of controlled-Z (CZ) gates arranged in a nearest-neighbor ring
    topology and additional long-range connections. An extra connectivity enhancement is introduced in one of the layers to further
    blend local and global features. This non-trainable, linear encoding is designed for execution on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, reps: int = 5, window_size: int = 16, pca_unitary: np.ndarray = None) -> None:
        """Initialize the Cyclic Data-Driven Adaptive Layers Map (Reduced Depth) feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            reps (int, optional): Number of layers in the circuit. Default is 5.
            window_size (int, optional): Size of the overlapping window for feature segmentation. Default is 16.
            pca_unitary (np.ndarray, optional): The fixed PCA-derived reorientation unitary. Defaults to the identity.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        self.feature_dim: int = 80

        # Set PCA-derived unitary; default to identity if not provided
        if pca_unitary is None:
            self.pca_unitary = np.eye(2 ** n_qubits, dtype=complex)
        else:
            self.pca_unitary = pca_unitary

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Data-Driven Adaptive Layers Map (Reduced Depth) feature map.

        The circuit performs the following steps:
        1. Partition the 80-dimensional input into overlapping windows for each qubit and compute robust eigenvalue weights
           using variance, skewness, kurtosis, and the median absolute deviation as a robust measure.
        2. Extract three representative features from each window as surrogates for the input data in that segment.
        3. Initialize the qubits uniformly using Hadamard gates, then reorient the state with a fixed PCA-derived unitary.
        4. For 5 sequential layers, apply a cyclically permuted block of fixed rotations (RX, RY, RZ) with angles determined by
           scaling factors (π/3, π, π/2), the robustly normalized eigenvalue weights, and the corresponding representative features.
        5. After each rotation block, apply a fixed hybrid entanglement layer using controlled-Z (CZ) gates in both a
           nearest-neighbor ring topology and designated long-range patterns. In one layer, extra connectivity is added to
           further blend local and global features.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        eps = 1e-8  # Small constant to avoid division by zero
        robust_weights = []  # List to hold robust eigenvalue weights for each qubit
        features_list = []   # List to hold representative features (3 per qubit)

        # Determine the stride for partitioning the 80 features into overlapping windows
        if self.n_qubits > 1:
            stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            stride = 0

        # Compute robust eigenvalue weights and extract representative features for each qubit
        for qubit in range(self.n_qubits):
            start_idx = min(qubit * stride, self.feature_dim - self.window_size)
            window = x[start_idx:start_idx + self.window_size]
            mean_val = np.mean(window)
            std_val = np.std(window) + eps
            var_val = np.var(window)
            skew_val = np.mean((window - mean_val) ** 3) / (std_val ** 3 + eps)
            kurtosis = np.mean((window - mean_val) ** 4) / (std_val ** 4 + eps)
            mad = np.median(np.abs(window - np.median(window)))  # Median Absolute Deviation as a robust measure
            robust = var_val * (1 + np.abs(skew_val) + kurtosis + mad)
            robust_weights.append(robust)

            # Select three representative features at fixed positions within the window
            idx1 = self.window_size // 4
            idx2 = self.window_size // 2
            idx3 = (3 * self.window_size) // 4
            feats = [window[idx1], window[idx2], window[idx3]]
            features_list.append(feats)

        # Normalize the robust weights
        max_weight = max(robust_weights) if max(robust_weights) > 0 else eps
        normalized_weights = [w / max_weight for w in robust_weights]

        # Step 1: Initialize each qubit with the Hadamard gate
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Step 2: Apply the fixed PCA-derived reorientation unitary
        qml.QubitUnitary(U=self.pca_unitary, wires=list(range(self.n_qubits)))

        # Define the fixed rotation scaling factors and corresponding rotation functions
        scaling_factors = [np.pi / 3, np.pi, np.pi / 2]
        rotation_gates = [qml.RX, qml.RY, qml.RZ]

        # Step 3: Apply 5 layers of cyclic rotation blocks followed by hybrid entanglement blocks
        for layer in range(self.reps):
            # Determine cyclic permutation shift for this layer
            shift = layer % 3
            # Rotate the rotation gates and scaling factors accordingly
            rotated_rotations = rotation_gates[shift:] + rotation_gates[:shift]
            rotated_factors = scaling_factors[shift:] + scaling_factors[:shift]

            # Apply rotation blocks for each qubit
            for qubit in range(self.n_qubits):
                feats = features_list[qubit]
                # Cyclically permute the representative features
                rotated_feats = feats[shift:] + feats[:shift]
                for i in range(3):
                    angle = rotated_factors[i] * normalized_weights[qubit] * rotated_feats[i]
                    rotated_rotations[i](phi=angle, wires=[qubit])

            # Apply the fixed hybrid entanglement block
            # Nearest-neighbor CZ connections in a ring topology
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            qml.CZ(wires=[self.n_qubits - 1, 0])

            # Long-range CZ connections (designed for a 10-qubit system)
            if self.n_qubits == 10:
                long_range_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
                for pair in long_range_pairs:
                    qml.CZ(wires=[pair[0], pair[1]])

            # Extra connectivity enhancement in one layer (e.g., layer index 2)
            if layer == 2 and self.n_qubits == 10:
                # Additional long-range connection to further blend global features
                qml.CZ(wires=[0, 6])

        # End of feature_map. The circuit is constructed without explicit measurements.
        return
