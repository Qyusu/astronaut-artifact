import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Data-Driven Cyclic Permutation with Adaptive Entanglement Depth Map

    This feature map uses robust median-based estimators to extract overlapping feature windows
    from an 80-dimensional PCA-reduced classical input, and computes eigenvalue weights that capture
    the influence and variance distribution of each feature. These weights are normalized to ensure
    consistent scaling across rotation angles. The qubit register is initialized uniformly via Hadamard
    gates and reoriented using a fixed PCA-derived unitary. The circuit consists of L = 5 layers. In each
    layer, a cyclic permutation of fixed-parameter rotation gates (RX, RY, RZ) is applied with scaling
    factors (π/3, π, π/2) multiplied by the normalized eigenvalue weights and the representative feature
    obtained from the overlapping window. Each rotation is immediately followed by an adaptive entanglement
    sublayer whose depth is increased in a controlled, linear manner when the inter-feature correlation
    (approximated via differences between medians) exceeds a specified threshold.

    The overall circuit is given by:
    Φ(x) = (∏ₗ₌₁⁵ U_AEnt^(ℓ) [ ⨂ⱼ₌₁¹⁰ ( R_{π^(ℓ)(1)}((π/3) · ˜η_j x̃_j) ; U_ent^(ℓ,1) ;
                                         R_{π^(ℓ)(2)}(π · ˜η_j x̃_j) ; U_ent^(ℓ,2) ;
                                         R_{π^(ℓ)(3)}((π/2) · ˜η_j x̃_j) ; U_ent^(ℓ,3) ) ] )
             • U_PCA • H^(⊗10)|0⟩^(⊗10)
    where x̃_j is the representative feature for qubit j, ˜η_j is the normalized eigenvalue weight, U_PCA is the
    fixed PCA reorientation and the rotation order is cyclically permuted in each layer.
    """

    def __init__(self, n_qubits: int, reps: int = 5, window_size: int = 16, skew_factor: float = 0.1,
                 rescale_factor: float = 1.0, cov_threshold: float = 0.5, pca_unitary: np.ndarray = None) -> None:
        """Initialize the Data-Driven Cyclic Permutation with Adaptive Entanglement Depth Map feature map.

        Args:
            n_qubits (int): Number of qubits (will be 10 for the simulator).
            reps (int, optional): Number of layers (L). Default is 5.
            window_size (int, optional): Size of the overlapping feature window for each qubit. Default is 16.
            skew_factor (float, optional): Factor to augment the weight with the absolute skewness. Default is 0.1.
            rescale_factor (float, optional): Multiplicative factor for dynamic rescaling of weights. Default is 1.0.
            cov_threshold (float, optional): Threshold for inter-feature correlation beyond which adaptive entanglement deepens. Default is 0.5.
            pca_unitary (np.ndarray, optional): Fixed PCA-derived reorientation unitary. If None, defaults to the identity matrix.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        self.skew_factor: float = skew_factor
        self.rescale_factor: float = rescale_factor
        self.cov_threshold: float = cov_threshold
        self.feature_dim: int = 80

        # Set the PCA reorientation unitary; if not provided, use the identity matrix
        if pca_unitary is None:
            self.pca_unitary = np.eye(2 ** n_qubits, dtype=complex)
        else:
            self.pca_unitary = pca_unitary

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Data-Driven Cyclic Permutation with Adaptive Entanglement Depth Map.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        eps = 1e-8  # small constant to avoid division by zero
        representatives = []
        weights = []

        # Determine stride for overlapping windows
        if self.n_qubits > 1:
            stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            stride = 0

        # Robust feature extraction using median and variance metrics
        for qubit in range(self.n_qubits):
            start_idx = min(qubit * stride, self.feature_dim - self.window_size)
            window = x[start_idx:start_idx + self.window_size]
            rep = float(np.median(window))
            var_val = float(np.var(window))
            mean_val = np.mean(window)
            std_val = np.std(window)
            if std_val != 0:
                skew = np.mean((window - mean_val) ** 3) / (std_val ** 3)
            else:
                skew = 0.0
            weight = var_val + self.skew_factor * abs(skew)
            representatives.append(rep)
            weights.append(weight)

        # Normalize the eigenvalue weights to obtain ˜η
        min_weight = min(weights)
        max_weight = max(weights)
        normalized_weights = [((w - min_weight) / (max_weight - min_weight + eps)) * self.rescale_factor for w in weights]

        # Approximate an inter-feature correlation metric using adjacent representative differences
        if self.n_qubits > 1:
            differences = [abs(representatives[i + 1] - representatives[i]) for i in range(self.n_qubits - 1)]
            avg_diff = np.mean(differences)
            covariance_metric = 1 - avg_diff  # higher value indicates higher similarity (correlation)
        else:
            covariance_metric = 0

        # Step 1: Initialize the quantum state with Hadamard and fixed PCA reorientation
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        qml.QubitUnitary(U=self.pca_unitary, wires=list(range(self.n_qubits)))

        # Step 2: Define helper functions for adaptive entanglement
        def adaptive_entanglement(extra_layers: int) -> None:
            """Apply additional entangling CZ gates in a ring topology based on the extra_layers count."""
            for _ in range(extra_layers):
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])

        def basic_entanglement() -> None:
            """Apply a single round of ring entanglement using CZ gates."""
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

        # Define rotation gates and their corresponding scaling factors
        base_rotations = [qml.RX, qml.RY, qml.RZ]
        angle_factors = [np.pi / 3, np.pi, np.pi / 2]

        # Step 3: Apply L = 5 layers of encoding
        for layer in range(self.reps):
            # Determine cyclic permutation for rotation gates based on layer index
            rotation_order = [base_rotations[(layer + i) % 3] for i in range(3)]

            # Adaptive entanglement layer U_AEnt^(ℓ): extra depth increases linearly with layer index
            extra_layer = int(np.ceil(max(0, covariance_metric - self.cov_threshold) * (layer + 1)))
            if extra_layer > 0:
                adaptive_entanglement(extra_layer)

            # For each rotation block in the layer
            for k in range(3):
                # Apply rotation R_{π^(ℓ)(k+1)} on each qubit
                for qubit in range(self.n_qubits):
                    angle = angle_factors[k] * normalized_weights[qubit] * representatives[qubit]
                    rotation_order[k](phi=angle, wires=[qubit])

                # Adaptive entanglement sublayer U_ent^(ℓ, k+1): depth increases with block index
                extra_sub = int(np.ceil(max(0, covariance_metric - self.cov_threshold) * (k + 1)))
                if extra_sub > 0:
                    adaptive_entanglement(extra_sub)
                else:
                    basic_entanglement()

        # End of feature_map. No measurement operations are included.
        return