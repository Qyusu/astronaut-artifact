import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Adaptive Entanglement with Tuned Thresholds and Dynamic Rotation Permutation feature map.

    This feature map divides an 80-dimensional, PCA-reduced input into 10 non-overlapping groups of 8 features each, with each
    group assigned to a distinct qubit. Prior to encoding, the features within each group are normalized (via min-max
    normalization) to ensure a consistent scale. Each qubit is then encoded by applying a series of rotation gates, where
    the rotation angles are computed as the product of a fixed, group-specific scaling constant (λ₍q,j₎) and the
    normalized feature value. The order of the R_y and R_z rotations is determined dynamically by a layer-specific,
    reproducible permutation schedule (σₗ), which helps break symmetry and mitigate saturation effects.

    After the local rotations, a baseline cyclic entanglement (E_cyclic) is applied by connecting each qubit to its
    immediate neighbor using CNOT gates. In addition, an adaptive selective entanglement block (E_adaptive^(l)) is
    implemented: if a precomputed feature correlation matrix is provided, extra CNOT gates are added between qubit pairs
    whose correlation exceeds a dynamically tuned threshold (T_adaptive), which can be further adjusted using noise
    calibration estimates.

    Overall, for L layers the circuit is constructed as:

      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E_cyclic · E_adaptive^(l) · (⊗₍q₌₁₀₎ ∏₍j₌₁₈₎ R_{σₗ(q,j)}(λ₍q,j₎ · x_{8(q-1)+j}) ) ] |0⟩^(⊗10)

    where E_cyclic = ∏₍q₌₁₀₎ CNOT(q, (q+1) mod 10) and
          E_adaptive^(l) = ∏_{(i,j) ∈ Sₗ} CNOT(i, j), with Sₗ = {(i,j) : C_{ij} > T_adaptive}.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 1,
                 lambda_factors: np.ndarray = None,
                 correlation_matrix: np.ndarray = None,
                 T_adaptive: float = None,
                 noise_calibration: float = 0.0,
                 permutation_schedule: np.ndarray = None) -> None:
        """Initialize the Adaptive Entanglement with Tuned Thresholds and Dynamic Rotation Permutation feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers (repetitions) of the encoding and entanglement blocks. Default is 1.
            lambda_factors (np.ndarray, optional): Fixed scaling factors for the rotations, an array of shape (n_qubits, 8).
                These factors (λ₍q,j₎) are typically derived from robust statistical measures (variance, skewness, kurtosis).
                If None, a default matrix with all entries set to π is used.
            correlation_matrix (np.ndarray, optional): A precomputed feature correlation matrix of shape (n_qubits, n_qubits) used
                to guide the adaptive selective entanglement. Extra CNOT gates will be applied between qubit pairs whose
                correlation exceeds the adaptive threshold. If not provided, only the cyclic entanglement is applied.
            T_adaptive (float, optional): An adaptive threshold for extra entanglement. If None and a correlation_matrix is
                provided, it is computed as the mean plus (noise_calibration × standard deviation) of the off-diagonal
                correlation values.
            noise_calibration (float, optional): A noise calibration factor to adjust the adaptive threshold. Default is 0.0.
            permutation_schedule (np.ndarray, optional): A predetermined permutation schedule of shape (n_layers, n_qubits, 8)
                that dictates the rotation ordering for each qubit and each feature in every layer. Each element should be 0 or 1,
                where 0 means apply R_y then R_z, and 1 means apply R_z then R_y. If None, a default schedule is generated
                with a fixed seed for reproducibility.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Initialize lambda factors
        if lambda_factors is None:
            self.lambda_factors = np.pi * np.ones((n_qubits, 8))
        else:
            if lambda_factors.shape != (n_qubits, 8):
                raise ValueError(f"lambda_factors must have shape ({n_qubits}, 8), got {lambda_factors.shape}")
            self.lambda_factors = lambda_factors

        # Set the correlation matrix if provided
        if correlation_matrix is not None:
            if correlation_matrix.shape != (n_qubits, n_qubits):
                raise ValueError(f"correlation_matrix must have shape ({n_qubits}, {n_qubits}), got {correlation_matrix.shape}")
        self.correlation_matrix = correlation_matrix

        # Determine the adaptive threshold T_adaptive
        if T_adaptive is None and self.correlation_matrix is not None:
            # Use off-diagonal elements (upper triangular, k=1) to compute mean and std
            triu_indices = np.triu_indices(n_qubits, k=1)
            corr_values = self.correlation_matrix[triu_indices]
            self.T_adaptive = np.mean(corr_values) + noise_calibration * np.std(corr_values)
        else:
            self.T_adaptive = T_adaptive

        self.noise_calibration = noise_calibration

        # Initialize the permutation schedule
        if permutation_schedule is None:
            rng = np.random.RandomState(42)  # fixed seed for reproducibility
            self.permutation_schedule = rng.randint(0, 2, size=(n_layers, n_qubits, 8))
        else:
            if permutation_schedule.shape != (n_layers, n_qubits, 8):
                raise ValueError(f"permutation_schedule must have shape ({n_layers}, {n_qubits}, 8), got {permutation_schedule.shape}")
            self.permutation_schedule = permutation_schedule

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map using adaptive entanglement and dynamic rotation ordering.
        
        The 80-dimensional input vector is divided into 10 groups of 8 features. For each qubit q, the features in its group are
        normalized using min-max normalization, and then encoded using rotation gates. The rotation angle for feature j in group q
        is computed as: angle = lambda_factors[q, j] * normalized_feature. The order of rotations (R_y and R_z) is determined by
        the permutation schedule for the current layer. After the local rotations, a baseline cyclic entanglement is applied across all
        qubits, followed by an adaptive selective entanglement block that applies extra CNOT gates between qubit pairs with correlation
        values exceeding the adaptive threshold.
        
        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}")

        # Loop over each layer
        for l in range(self.n_layers):
            # Local rotations for each qubit
            for q in range(self.n_qubits):
                # Extract the 8 features for qubit q
                group_features = x[8 * q: 8 * q + 8]
                # Normalize the features using min-max normalization
                min_val = np.min(group_features)
                max_val = np.max(group_features)
                if max_val > min_val:
                    normalized_features = (group_features - min_val) / (max_val - min_val)
                else:
                    normalized_features = group_features

                # Apply rotations for each feature in the group
                for j in range(8):
                    angle = self.lambda_factors[q, j] * normalized_features[j]
                    # Determine the rotation order based on the permutation schedule for layer l
                    if self.permutation_schedule[l, q, j] == 0:
                        # Order: R_y then R_z
                        qml.RY(phi=angle, wires=[q])
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        # Order: R_z then R_y
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])

            # Apply baseline cyclic entanglement: connect each qubit q to (q+1) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])

            # Apply adaptive selective entanglement if a correlation matrix is provided and a threshold is set
            if self.correlation_matrix is not None and self.T_adaptive is not None:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        if self.correlation_matrix[i, j] > self.T_adaptive:
                            qml.CNOT(wires=[i, j])

            # Optional: Calibration or error mitigation steps can be inserted between layers if needed
