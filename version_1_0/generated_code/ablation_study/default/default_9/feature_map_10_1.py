import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Optimized Next‐Nearest Entanglement with Minimal Rotation Perturbation feature map.

    This feature map partitions an 80-dimensional input into 10 non-overlapping groups of 8 features each.
    For each group q, the features are normalized using the precomputed mean (μ_q) and standard deviation (σ_q):

        x̂_(q,j) = ( x[8*q + j] - μ_q ) / σ_q

    Then fixed scaling factors λ_(q,j) (typically derived from robust statistics such as variance, skewness, and kurtosis)
    map these normalized values to rotation angles. Qubit encoding is performed via alternating R_y and R_z rotations applied in a
    fixed, pre-optimized order. A minimal, layer-dependent perturbation (ηₗ) is added to the base permutation to yield an
    effective rotation ordering:

        π'_l(q,j) = π_fixed(q,j) + ηₗ(q,j)  (mod 2),

    where an outcome of 0 denotes applying R_y then R_z, and 1 denotes R_z then R_y.

    In each layer, the entanglement structure is defined as follows:
      - All layers apply a baseline cyclic entanglement: CNOT from qubit q to qubit (q+1) mod 10.
      - In early layers (l ≤ L0), additional selective entanglement is introduced via next‐nearest neighbor connections.
        For each qubit q, if the precomputed correlation coefficient between qubit q and its next‐nearest neighbor (q+2 mod 10)
        exceeds a given threshold T_hybrid, a CNOT gate is applied between them.
      - For layers l > L0, only the baseline cyclic entanglement is used.

    This design enforces a fixed Lipschitz constant via the non‐trainable scaling factors and introduces only slight per-layer
    perturbations to break symmetry, thereby avoiding barren plateaus while preserving overall circuit structure.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 n_layers: int = 1,
                 group_means: np.ndarray = None,
                 group_stds: np.ndarray = None,
                 scaling_factors: np.ndarray = None,
                 permutation_order: np.ndarray = None,
                 perturbation_schedule: np.ndarray = None,
                 correlation_matrix: np.ndarray = None,
                 T_hybrid: float = 0.8,
                 L0: int = None) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers in the circuit. Default is 1.
            group_means (np.ndarray, optional): Array of shape (n_qubits,) with the precomputed mean for each group.
                If None, defaults to a zero vector.
            group_stds (np.ndarray, optional): Array of shape (n_qubits,) with the precomputed standard deviation for each group.
                If None, defaults to a ones vector.
            scaling_factors (np.ndarray, optional): Array of shape (n_qubits, 8) with fixed scaling factors λ_(q,j).
                If None, defaults to an array with all entries equal to π.
            permutation_order (np.ndarray, optional): Fixed base rotation ordering of shape (n_qubits, 8).
                Each entry should be 0 (denoting R_y then R_z) or 1 (R_z then R_y). If None, defaults to all zeros.
            perturbation_schedule (np.ndarray, optional): Array of shape (n_layers, n_qubits, 8) representing the minimal per-layer
                perturbation to be added to the base ordering. Each entry is 0 or 1. If None, a default schedule is generated
                where each element is flipped with probability 0.1.
            correlation_matrix (np.ndarray, optional): Array of shape (n_qubits, n_qubits) with precomputed correlation coefficients
                between groups. Used to decide extra entanglement. If None, selective extra entanglement is skipped.
            T_hybrid (float, optional): Threshold for adding next-nearest neighbor entanglement. Default is 0.8.
            L0 (int, optional): Layer threshold such that for layers l ≤ L0 extra entanglement is applied. If None, defaults to
                max(1, n_layers // 2).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Set group means
        if group_means is None:
            self.group_means = np.zeros(n_qubits)
        else:
            if group_means.shape != (n_qubits,):
                raise ValueError(f"group_means must have shape ({n_qubits},), got {group_means.shape}")
            self.group_means = group_means

        # Set group standard deviations
        if group_stds is None:
            self.group_stds = np.ones(n_qubits)
        else:
            if group_stds.shape != (n_qubits,):
                raise ValueError(f"group_stds must have shape ({n_qubits},), got {group_stds.shape}")
            self.group_stds = group_stds

        # Set fixed scaling factors λ_(q,j)
        if scaling_factors is None:
            self.scaling_factors = np.pi * np.ones((n_qubits, 8))
        else:
            if scaling_factors.shape != (n_qubits, 8):
                raise ValueError(f"scaling_factors must have shape ({n_qubits}, 8), got {scaling_factors.shape}")
            self.scaling_factors = scaling_factors

        # Set fixed base rotation ordering
        if permutation_order is None:
            self.permutation_order = np.zeros((n_qubits, 8), dtype=int)  # default: always 0 (R_y then R_z)
        else:
            if permutation_order.shape != (n_qubits, 8):
                raise ValueError(f"permutation_order must have shape ({n_qubits}, 8), got {permutation_order.shape}")
            self.permutation_order = permutation_order

        # Set per-layer minimal perturbation
        if perturbation_schedule is None:
            rng = np.random.RandomState(42)  # for reproducibility
            # Generate a random binary matrix with shape (n_layers, n_qubits, 8) with flip probability 0.1
            self.perturbation_schedule = (rng.rand(n_layers, n_qubits, 8) < 0.1).astype(int)
        else:
            if perturbation_schedule.shape != (n_layers, n_qubits, 8):
                raise ValueError(f"perturbation_schedule must have shape ({n_layers}, {n_qubits}, 8), got {perturbation_schedule.shape}")
            self.perturbation_schedule = perturbation_schedule

        # Store the correlation matrix if provided
        if correlation_matrix is not None:
            if correlation_matrix.shape != (n_qubits, n_qubits):
                raise ValueError(f"correlation_matrix must have shape ({n_qubits}, {n_qubits}), got {correlation_matrix.shape}")
        self.correlation_matrix = correlation_matrix

        self.T_hybrid = T_hybrid

        if L0 is None:
            self.L0 = max(1, n_layers // 2)
        else:
            self.L0 = L0

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The 80-dimensional input vector is split into 10 groups of 8 features. For each group q, the features are normalized
        using the corresponding mean and standard deviation, yielding:
            x̂_(q,j) = ( x[8*q + j] - μ_q ) / σ_q
        Each normalized feature is then multiplied by a fixed scaling factor λ_(q,j) to obtain a rotation angle.
        The effective rotation ordering for layer l is determined by adding the fixed base ordering and the minimal
        perturbation from the perturbation_schedule (mod 2).
        After local rotations, a cyclic entanglement is applied in all layers. In layers where (l+1) ≤ L0 and a correlation
        matrix is provided, extra next-nearest neighbor entanglement is applied if the correlation between qubit q and qubit
        (q+2) mod n_qubits exceeds T_hybrid.
        
        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}")
        
        # Process each layer
        for l in range(self.n_layers):
            # Local rotations for each qubit
            for q in range(self.n_qubits):
                # Normalize the 8 features for qubit q
                group_feats = x[8 * q : 8 * q + 8]
                mu = self.group_means[q]
                sigma = self.group_stds[q]
                if sigma == 0:
                    normalized = group_feats
                else:
                    normalized = (group_feats - mu) / sigma
                
                # For each feature j in group q, apply rotation gates
                for j in range(8):
                    angle = self.scaling_factors[q, j] * normalized[j]
                    # Effective rotation ordering: (base + perturbation) mod 2
                    effective_order = (self.permutation_order[q, j] + self.perturbation_schedule[l, q, j]) % 2
                    if effective_order == 0:
                        qml.RY(phi=angle, wires=[q])
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])
            
            # Baseline cyclic entanglement: CNOT from qubit q to qubit (q+1) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # For layers with index (l+1) ≤ L0, apply additional selective entanglement
            if (l + 1) <= self.L0 and self.correlation_matrix is not None:
                # Apply next-nearest neighbor entanglement selectively
                for q in range(self.n_qubits):
                    target_nn = (q + 2) % self.n_qubits
                    # Check if the correlation between qubit q and its next-nearest neighbor exceeds the threshold
                    if self.correlation_matrix[q, target_nn] > self.T_hybrid:
                        qml.CNOT(wires=[q, target_nn])
            # End of layer l
            # (Optional: Insert additional error mitigation techniques here if desired)
