import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Dynamic Global Fourier Mixed Hybrid Map

    This feature map processes an 80-dimensional PCA-reduced input by segmenting it into overlapping windows,
    and extracting eigenvalue weights that are refined using variance, skewness, and kurtosis. These refined weights
    calibrate the rotation angles applied to the qubits. The qubit register is initialized using Hadamard gates, then
    reoriented with a fixed PCA-derived unitary and diversified using a fixed discrete Fourier transform (DFT) unitary.
    The circuit is constructed in 4 layers. In each layer, a cyclic permutation determines the order of fixed
    rotations (RX, RY, RZ) with scaling factors (π/3, π, π/2) that modulate the input features and refined weights.
    Each rotation block is followed by a fixed hybrid entanglement layer employing controlled-Z gates in both
    a nearest-neighbor ring and a set of long-range connections, tailored for a 10-qubit architecture.
    """

    def __init__(self, n_qubits: int, reps: int = 4, window_size: int = 16, 
                 pca_unitary: np.ndarray = None, dft_unitary: np.ndarray = None) -> None:
        """Initialize the Dynamic Global Fourier Mixed Hybrid Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            reps (int, optional): Number of layers in the circuit. Default is 4.
            window_size (int, optional): Size of the overlapping window for feature segmentation. Default is 16.
            pca_unitary (np.ndarray, optional): The fixed PCA-derived reorientation unitary. Defaults to the identity.
            dft_unitary (np.ndarray, optional): The fixed discrete Fourier transform unitary. Defaults to the identity.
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

        # Set DFT unitary; default to identity if not provided
        if dft_unitary is None:
            self.dft_unitary = np.eye(2 ** n_qubits, dtype=complex)
        else:
            self.dft_unitary = dft_unitary

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dynamic Global Fourier Mixed Hybrid Map feature map.

        The circuit performs the following steps:
        1. Segment the 80-dimensional input into overlapping windows, for each qubit, and compute refined
           eigenvalue weights using variance, skewness, and kurtosis. Three representative features are extracted
           from each window.
        2. Initialize the qubit register with Hadamard gates.
        3. Reorient the state using a fixed PCA-derived unitary, followed by a fixed DFT unitary to diversify the
           global quantum state.
        4. Apply 4 layers of rotation blocks, where each layer applies cyclically permuted fixed rotations (RX,
           RY, RZ) with scaling factors (π/3, π, π/2) modulated by the refined weights and input features.
        5. After each rotation block, apply a fixed hybrid entanglement layer using controlled-Z gates that
           combine nearest-neighbor and long-range connectivity.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        eps = 1e-8  # small constant to avoid division by zero
        refined_weights = []
        features_list = []  # stores three representative features per qubit

        # Calculate stride for partitioning the 80 features into overlapping windows
        if self.n_qubits > 1:
            stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            stride = 0

        # Compute refined eigenvalue weights and extract representative features for each qubit
        for qubit in range(self.n_qubits):
            start_idx = min(qubit * stride, self.feature_dim - self.window_size)
            window = x[start_idx:start_idx + self.window_size]
            mean_val = np.mean(window)
            std_val = np.std(window) + eps
            variance = np.var(window)
            skewness = np.mean((window - mean_val) ** 3) / (std_val ** 3 + eps)
            kurtosis = np.mean((window - mean_val) ** 4) / (std_val ** 4 + eps)
            refined = variance * (1 + abs(skewness) + kurtosis)
            refined_weights.append(refined)

            # Select three representative features at fixed positions within the window
            idx1 = self.window_size // 4
            idx2 = self.window_size // 2
            idx3 = (3 * self.window_size) // 4
            feats = [window[idx1], window[idx2], window[idx3]]
            features_list.append(feats)

        # Normalize the refined eigenvalue weights
        max_weight = max(refined_weights) if max(refined_weights) > 0 else eps
        normalized_weights = [w / max_weight for w in refined_weights]

        # Step 1: Uniformly initialize the qubits with Hadamard gates
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=qubit)

        # Step 2: Apply the fixed PCA reorientation unitary
        qml.QubitUnitary(self.pca_unitary, wires=list(range(self.n_qubits)))

        # Step 3: Apply the fixed DFT unitary
        qml.QubitUnitary(self.dft_unitary, wires=list(range(self.n_qubits)))

        # Define the base rotation scaling factors and corresponding rotation functions
        base_factors = [np.pi / 3, np.pi, np.pi / 2]
        base_rotations = [qml.RX, qml.RY, qml.RZ]

        # Define the fixed hybrid entanglement layer
        def fixed_hybrid_entanglement() -> None:
            # Nearest-neighbor CZ connections in a ring topology
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            qml.CZ(wires=[self.n_qubits - 1, 0])
            
            # Additional long-range CZ connections for a 10-qubit system
            if self.n_qubits == 10:
                long_range_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
                for pair in long_range_pairs:
                    qml.CZ(wires=[pair[0], pair[1]])

        # Step 4: Apply 4 layers of rotation blocks and entanglement layers
        for layer in range(self.reps):
            # Determine cyclic permutation shift based on the current layer
            shift = layer % 3
            # Rotate the base rotation operations and scaling factors
            rotated_rotations = base_rotations[shift:] + base_rotations[:shift]
            rotated_factors = base_factors[shift:] + base_factors[:shift]

            # For each qubit, apply the rotation block with cyclically permuted features
            for qubit in range(self.n_qubits):
                feats = features_list[qubit]
                # Rotate the feature list for dynamic ordering
                rotated_feats = feats[shift:] + feats[:shift]
                for i in range(3):
                    angle = rotated_factors[i] * normalized_weights[qubit] * rotated_feats[i]
                    rotated_rotations[i](angle, wires=qubit)
            
            # Apply the fixed hybrid entanglement layer
            fixed_hybrid_entanglement()

        # End of feature_map. The circuit is constructed without explicit measurements.
        return