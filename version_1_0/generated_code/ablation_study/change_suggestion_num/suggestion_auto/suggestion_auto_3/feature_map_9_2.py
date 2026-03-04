import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Cyclic Reoriented Fixed Hybrid Map (Reduced Depth)

    This quantum feature map processes an 80-dimensional PCA-reduced input by partitioning it into overlapping windows.
    Each window is analyzed to extract three representative feature values and a fixed eigenvalue weight via a robust
    covariance method. The eigenvalue weights are normalized to preserve critical amplitude differences.

    The qubit register (intended to be 10-qubit) is uniformly prepared using Hadamard gates and then reoriented with a
    fixed PCA-derived unitary. The circuit features 4 layers. In each layer, every qubit receives a block of three
    fixed rotations (chosen cyclically among RX, RY, and RZ) with rotation angles scaled by (π/3, π, π/2) respectively,
    further modulated by the qubit-specific normalized weight and the corresponding representative feature from its window.

    After the rotation block in each layer, a fixed fully-connected entanglement block is applied, consisting of
    two-qubit CZ gates arranged in a hybrid pattern of nearest-neighbor (in a ring) and predetermined long-range
    connections. This low-depth, fixed circuit design minimizes over-entanglement and error propagation for NISQ devices.

    The overall mapping is given by:
    Φ(x) = (∏ₗ₌₁⁴ U_FC^(ℓ) [ ⨂ⱼ₌₁¹⁰ ∏ᵢ₌₁³ R_{ρ^(ℓ)(i)} (θᵢ δⱼ x_{j,i}) ]) U_PCA H^(⊗10)|0⟩^(⊗10),
    where H^(⊗10) is the Hadamard initialization, U_PCA is the PCA reorientation unitary, δⱼ are the normalized eigenvalue weights,
    θᵢ are fixed rotation scaling factors, R_{ρ^(ℓ)(i)} are rotations applied in a cyclic order per layer, and U_FC^(ℓ)
    is the fixed fully-connected entanglement layer.
    """

    def __init__(self, n_qubits: int, reps: int = 4, window_size: int = 16, pca_unitary: np.ndarray = None) -> None:
        """Initialize the Cyclic Reoriented Fixed Hybrid Map (Reduced Depth) feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            reps (int, optional): Number of layers in the circuit. Default is 4.
            window_size (int, optional): Size of the overlapping window to extract from the 80 features. Default is 16.
            pca_unitary (np.ndarray, optional): The fixed PCA-derived reorientation unitary; if None, the identity is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        self.feature_dim: int = 80

        # Use provided PCA-derived unitary. If not provided, default to the identity matrix.
        if pca_unitary is None:
            self.pca_unitary = np.eye(2 ** n_qubits, dtype=complex)
        else:
            self.pca_unitary = pca_unitary

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Reoriented Fixed Hybrid Map (Reduced Depth).

        This method partitions the 80-dimensional input into overlapping windows for each qubit,
        extracts three representative features along with a weight from each window, and then applies
        cyclically permuted rotation blocks followed by a fixed entanglement layer at each of 4 layers.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        eps = 1e-8  # small constant to avoid division by zero
        weights = []
        features_list = []  # holds a list of 3 representative features for each qubit

        # Calculate stride to partition the 80 features into overlapping windows for each qubit
        if self.n_qubits > 1:
            stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            stride = 0

        # For each qubit, extract its window and compute a representative weight and 3 features
        for qubit in range(self.n_qubits):
            start_idx = min(qubit * stride, self.feature_dim - self.window_size)
            window = x[start_idx:start_idx + self.window_size]
            # Compute weight as variance of the window (robust indicator of feature spread)
            weight = float(np.var(window))
            weights.append(weight)
            
            # Select three representative features from the window using fixed indices
            idx1 = int(self.window_size // 4)
            idx2 = int(self.window_size // 2)
            idx3 = int(3 * self.window_size // 4)
            features = [window[idx1], window[idx2], window[idx3]]
            features_list.append(features)

        # Normalize the eigenvalue weights by dividing each by the maximum weight
        max_weight = max(weights) if max(weights) != 0 else eps
        normalized_weights = [w / max_weight for w in weights]

        # Step 1: Uniform initialization of the qubit register using Hadamard gates
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Step 2: Reorient the state using the fixed PCA-derived unitary
        qml.QubitUnitary(U=self.pca_unitary, wires=list(range(self.n_qubits)))

        # Define the fixed rotation scaling factors and corresponding rotation gate functions
        base_factors = [np.pi / 3, np.pi, np.pi / 2]  # for first, second, third rotations respectively
        base_rotations = [qml.RX, qml.RY, qml.RZ]

        # Define the fixed fully-connected entanglement layer as an inner function
        def fixed_fully_connected_entanglement() -> None:
            # Nearest-neighbor CZ connections in a ring
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            qml.CZ(wires=[self.n_qubits - 1, 0])
            
            # Fixed long-range CZ connections for a 10-qubit system
            if self.n_qubits == 10:
                long_range_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
                for pair in long_range_pairs:
                    qml.CZ(wires=[pair[0], pair[1]])

        # Step 3: Apply 4 layers of rotation blocks followed by fixed fully-connected entanglement layers
        for layer in range(self.reps):
            # Determine the cyclic permutation for rotation order based on the current layer index
            shift = layer % 3
            rotated_order = base_rotations[shift:] + base_rotations[:shift]
            rotated_factors = base_factors[shift:] + base_factors[:shift]

            # Apply the rotation block: each qubit gets 3 rotations based on its representative features and weight
            for qubit in range(self.n_qubits):
                for i in range(3):
                    angle = rotated_factors[i] * normalized_weights[qubit] * features_list[qubit][i]
                    rotated_order[i](phi=angle, wires=[qubit])
            
            # Apply the fixed fully-connected entanglement layer
            fixed_fully_connected_entanglement()

        # End of feature_map. No quantum state measurement is performed.
        return
