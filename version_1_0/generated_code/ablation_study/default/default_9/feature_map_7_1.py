import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Adaptive Entanglement and Hybrid Rotation with Enhanced Global-Local Normalization feature map.

    This feature map processes an 80-dimensional input vector by partitioning it into 10 groups of 8 features, each assigned
    to one qubit. For each group q (q = 0,...,9), the features are normalized locally using precomputed means (mu_q) and
    standard deviations (sigma_q), and then scaled by a global normalization factor G. The normalized value is given by
        tilde_x(q,j) = ((x[8*q + j] - mu_q) / sigma_q) * G
    The resulting value is then scaled by a fixed scaling factor lambda_{q,j} (derived from robust statistical measures)
    to determine a rotation angle. Qubit encoding is achieved via a sequence of alternating R_y and R_z rotations.
    The order in which these rotations are applied in each layer is specified by a layer-dependent permutation schedule
    sigma'_l, where an entry of 0 indicates applying R_y then R_z, and an entry of 1 indicates applying R_z then R_y.

    In every layer, a baseline cyclic entanglement is applied via CNOT gates connecting each qubit to its neighbor. In addition,
    for early layers (l <= L0), a selective entanglement module applies extra CNOT gates between qubit pairs (i, j) whose
    robust inter-group correlation (from a provided correlation matrix) exceeds an adaptive threshold T_adaptive.

    The overall circuit for L layers is constructed as follows:

      |Φ(x)⟩ = ∏(l=1 to L) [ E_cyclic ⋅ E_selective^(l) ⋅ (⊗(q=1 to 10) ∏(j=1 to 8) R_{sigma'_l(q,j)}(lambda_{q,j} * tilde_x(q,j)) ) ] |0⟩^(⊗10),

    where
      E_cyclic = ∏(q=1 to 10) CNOT(q, (q+1) mod 10), and
      E_selective^(l) = ∏_{(i,j) in S_l} CNOT(i, j) with S_l = { (i,j) such that C_{ij} > T_adaptive } for layers l <= L0.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 1,
                 group_means: np.ndarray = None, group_stds: np.ndarray = None,
                 global_norm: float = 1.0,
                 scaling_factors: np.ndarray = None,
                 permutation_schedule: np.ndarray = None,
                 correlation_matrix: np.ndarray = None,
                 T_adaptive: float = None,
                 L0: int = None) -> None:
        """Initialize the Adaptive Entanglement and Hybrid Rotation feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers in the circuit. Default is 1.
            group_means (np.ndarray, optional): Array of shape (n_qubits,) with precomputed means for each group.
                If None, defaults to a zero vector.
            group_stds (np.ndarray, optional): Array of shape (n_qubits,) with precomputed standard deviations for each group.
                If None, defaults to a ones vector.
            global_norm (float, optional): Global normalization factor (G) applied to each normalized feature. Default is 1.0.
            scaling_factors (np.ndarray, optional): Array of shape (n_qubits, 8) with fixed scaling factors lambda_{q,j}.
                If None, defaults to a matrix with all entries equal to π.
            permutation_schedule (np.ndarray, optional): Array of shape (n_layers, n_qubits, 8) defining the rotation order for
                each layer. Entries should be 0 (R_y then R_z) or 1 (R_z then R_y). If None, a default schedule is generated
                using a fixed random seed.
            correlation_matrix (np.ndarray, optional): Precomputed robust correlation matrix of shape (n_qubits, n_qubits).
                Determines extra entanglement between groups. If not provided, only cyclic entanglement is applied.
            T_adaptive (float, optional): Adaptive threshold for extra selective entanglement. If None and correlation_matrix
                is provided, it is computed as mean plus standard deviation of the off-diagonal correlation values.
            L0 (int, optional): Layer threshold; for layers l <= L0 extra selective entanglement is applied, while for layers l > L0
                only cyclic entanglement is used. If None, defaults to max(1, n_layers // 2).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Initialize group means and standard deviations
        if group_means is None:
            self.group_means = np.zeros(n_qubits)
        else:
            if group_means.shape != (n_qubits,):
                raise ValueError(f"group_means must have shape ({n_qubits},), got {group_means.shape}")
            self.group_means = group_means

        if group_stds is None:
            self.group_stds = np.ones(n_qubits)
        else:
            if group_stds.shape != (n_qubits,):
                raise ValueError(f"group_stds must have shape ({n_qubits},), got {group_stds.shape}")
            self.group_stds = group_stds

        self.global_norm = global_norm

        # Initialize scaling factors lambda_{q,j}
        if scaling_factors is None:
            self.scaling_factors = np.pi * np.ones((n_qubits, 8))
        else:
            if scaling_factors.shape != (n_qubits, 8):
                raise ValueError(f"scaling_factors must have shape ({n_qubits}, 8), got {scaling_factors.shape}")
            self.scaling_factors = scaling_factors

        # Initialize permutation schedule sigma'_l
        if permutation_schedule is None:
            rng = np.random.RandomState(42)  # fixed seed for reproducibility
            self.permutation_schedule = rng.randint(0, 2, size=(n_layers, n_qubits, 8))
        else:
            if permutation_schedule.shape != (n_layers, n_qubits, 8):
                raise ValueError(f"permutation_schedule must have shape ({n_layers}, {n_qubits}, 8), got {permutation_schedule.shape}")
            self.permutation_schedule = permutation_schedule

        # Store the correlation matrix
        if correlation_matrix is not None:
            if correlation_matrix.shape != (n_qubits, n_qubits):
                raise ValueError(f"correlation_matrix must have shape ({n_qubits}, {n_qubits}), got {correlation_matrix.shape}")
        self.correlation_matrix = correlation_matrix

        # Set adaptive threshold T_adaptive
        if T_adaptive is None and self.correlation_matrix is not None:
            # Use off-diagonal elements to compute threshold
            triu_indices = np.triu_indices(n_qubits, k=1)
            corr_values = self.correlation_matrix[triu_indices]
            self.T_adaptive = np.mean(corr_values) + np.std(corr_values)
        else:
            self.T_adaptive = T_adaptive

        # Set layer threshold L0
        if L0 is None:
            self.L0 = max(1, n_layers // 2)
        else:
            self.L0 = L0

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map.
        
        The 80-dimensional input vector is partitioned into 10 groups of 8 features. For each group q, the features are normalized
        using precomputed mean and standard deviation, scaled by the global normalization factor, and then mapped to rotation
        angles via fixed scaling factors. The rotation order is determined by a per-layer permutation schedule. After local
        rotations, a cyclic entanglement is applied. In early layers (l <= L0), additional selective entanglement is added
        between qubit pairs whose correlation exceeds the adaptive threshold.
        
        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}")

        # Process each layer
        for l in range(self.n_layers):
            # Local rotations with enhanced global-local normalization
            for q in range(self.n_qubits):
                # Extract features for qubit q (indices 8*q to 8*q+7)
                group_features = x[8 * q : 8 * q + 8]
                mu = self.group_means[q]
                sigma = self.group_stds[q]
                # Normalize features: if sigma==0, use raw values
                if sigma == 0:
                    normalized = group_features
                else:
                    normalized = (group_features - mu) / sigma
                # Apply global normalization factor G
                normalized *= self.global_norm

                # Apply rotation gates for each feature in group q using the permutation schedule
                for j in range(8):
                    angle = self.scaling_factors[q, j] * normalized[j]
                    if self.permutation_schedule[l, q, j] == 0:
                        # Order: R_y then R_z
                        qml.RY(phi=angle, wires=[q])
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        # Order: R_z then R_y
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])

            # Apply baseline cyclic entanglement: for each qubit q, apply CNOT from q to (q+1) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # For early layers, apply additional selective entanglement if a correlation matrix is provided
            if (l + 1) <= self.L0 and self.correlation_matrix is not None and self.T_adaptive is not None:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        if self.correlation_matrix[i, j] > self.T_adaptive:
                            qml.CNOT(wires=[i, j])
            
            # (Optional: calibration or error mitigation steps can be inserted here between layers)
