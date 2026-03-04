import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Locally Normalized Encoding with Adaptive Depth and Variable Ordering feature map.
    
    This feature map partitions an 80-dimensional PCA-reduced input into 10 groups of 8 features each.
    For each qubit q, the 8 features are first normalized using precomputed mean (μ₍q₎) and standard deviation (σ₍q₎) values, 
    i.e., for j = 1,...,8, the normalized feature is
        \( \tilde{x}_{8(q-1)+j} = (x_{8(q-1)+j} - \mu_q) / \sigma_q \).
    These normalized features are then linearly mapped into rotation angles via fixed scaling factors \(\lambda_q\) (derived from robust
    statistical measures such as variance). The rotations are implemented by alternating R_y and R_z gates, and the ordering for
    each layer is determined by a layer-dependent permutation schedule \(\pi_l\) (with entries 0 or 1, where 0 means applying R_y then R_z,
    and 1 means applying R_z then R_y).
    
    The circuit is built in layers. For each layer l (1-indexed):
      - In early layers (l \(\leq\) L_0), a composite entanglement block \(E_{var}^{(l)}\) is applied, which consists of:
            1. A fixed cyclic entanglement connecting each qubit to its neighbor via CNOT(q, (q+1) mod 10), and
            2. Additional selective entanglement via extra CNOT gates between qubit pairs whose precomputed correlation exceeds
               a predefined threshold.
      - In later layers (l > L_0), only the cyclic entanglement is applied.
    
    The overall circuit is given by:
    
        |Φ(x)⟩ = \( \prod_{l=1}^{L} \Bigl( E_{var}^{(l)} \cdot \bigotimes_{q=1}^{10} \prod_{j=1}^{8} R_{\pi_l(q,j)}(\lambda_q\, \tilde{x}_{8(q-1)+j}) \Bigr) |0\rangle^{\otimes 10} \)
    
    where L_0 and the correlation threshold are determined via classical pre-analysis and remain fixed during quantum processing.
    """
    
    def __init__(self, n_qubits: int = 10, n_layers: int = 1,
                 group_means: np.ndarray = None, group_stds: np.ndarray = None,
                 scaling_factors: np.ndarray = None,
                 permutation_schedule: np.ndarray = None,
                 corr_threshold: float = 0.5,
                 correlation_matrix: np.ndarray = None,
                 L0: int = None) -> None:
        """Initialize the Locally Normalized Encoding with Adaptive Depth and Variable Ordering feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers in the circuit. Default is 1.
            group_means (np.ndarray, optional): Array of shape (n_qubits,) containing the precomputed mean for each group.
                If not provided, defaults to zeros.
            group_stds (np.ndarray, optional): Array of shape (n_qubits,) containing the precomputed standard deviation for
                each group. If not provided, defaults to ones.
            scaling_factors (np.ndarray, optional): Array of shape (n_qubits,) with fixed scaling constants \(\lambda_q\)
                derived from feature variances. If None, defaults to π for each qubit.
            permutation_schedule (np.ndarray, optional): Array of shape (n_layers, n_qubits, 8) specifying the rotation 
                ordering for each layer. Each element should be 0 (R_y then R_z) or 1 (R_z then R_y). If None, a default
                schedule is generated using a fixed random seed.
            corr_threshold (float, optional): Predefined correlation threshold for selective entanglement. Default is 0.5.
            correlation_matrix (np.ndarray, optional): A precomputed feature correlation matrix of shape (n_qubits, n_qubits).
                Extra CNOT gates will be applied between qubit pairs (i, j) with correlation greater than corr_threshold in
                early layers (l ≤ L0).
            L0 (int, optional): The layer threshold such that for layers l ≤ L0 the extra selective entanglement is applied,
                and for layers l > L0, only cyclic entanglement is applied. If None, defaults to max(1, n_layers // 2).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Initialize group means and standard deviations for local normalization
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

        # Initialize scaling factors (lambda_q) for each qubit
        if scaling_factors is None:
            self.scaling_factors = np.pi * np.ones(n_qubits)
        else:
            if scaling_factors.shape != (n_qubits,):
                raise ValueError(f"scaling_factors must have shape ({n_qubits},), got {scaling_factors.shape}")
            self.scaling_factors = scaling_factors

        # Initialize permutation schedule (shape: (n_layers, n_qubits, 8))
        if permutation_schedule is None:
            rng = np.random.RandomState(42)  # fixed seed for reproducibility
            self.permutation_schedule = rng.randint(0, 2, size=(n_layers, n_qubits, 8))
        else:
            if permutation_schedule.shape != (n_layers, n_qubits, 8):
                raise ValueError(f"permutation_schedule must have shape ({n_layers}, {n_qubits}, 8), got {permutation_schedule.shape}")
            self.permutation_schedule = permutation_schedule

        # Set the correlation threshold for selective entanglement
        self.corr_threshold = corr_threshold
        
        # Store the correlation matrix (if provided) to guide selective entanglement
        if correlation_matrix is not None:
            if correlation_matrix.shape != (n_qubits, n_qubits):
                raise ValueError(f"correlation_matrix must have shape ({n_qubits}, {n_qubits}), got {correlation_matrix.shape}")
        self.correlation_matrix = correlation_matrix
        
        # Set L0: layers <= L0 get extra selective entanglement; layers > L0 get only cyclic entanglement
        if L0 is None:
            self.L0 = max(1, n_layers // 2)
        else:
            self.L0 = L0

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map using locally normalized encoding,
        adaptive entanglement depth, and variable rotation ordering.
        
        The input vector x (80-dimensional) is partitioned into 10 groups of 8 features. For each group q:
          - The features are normalized using the precomputed group mean and standard deviation:
                \( \tilde{x}_{8(q-1)+j} = (x_{8(q-1)+j} - \mu_q) / \sigma_q \).
          - Each normalized feature is scaled by the fixed scaling factor \(\lambda_q\) to obtain a rotation angle.
          - The rotation order (R_y and R_z) is determined by the permutation schedule for the current layer.
        
        For each layer l:
          - If l \(\leq\) L0, a composite entanglement block is applied, including:
             1. A cyclic entanglement connecting qubit q to (q+1) mod n_qubits,
             2. Additional selective entanglement: extra CNOT gates are applied between qubit pairs (i, j) with
                correlation greater than corr_threshold (as per the correlation_matrix).
          - If l > L0, only the cyclic entanglement is applied.
        
        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}")
        
        for l in range(self.n_layers):
            # Apply local rotations for each qubit
            for q in range(self.n_qubits):
                # Extract group features for qubit q
                group_features = x[8 * q : 8 * q + 8]
                # Normalize using precomputed group mean and std
                mu = self.group_means[q]
                sigma = self.group_stds[q]
                if sigma == 0:
                    normalized_features = group_features
                else:
                    normalized_features = (group_features - mu) / sigma
                
                # Apply rotations for each feature in the group
                for j in range(8):
                    angle = self.scaling_factors[q] * normalized_features[j]
                    # Determine rotation order from the permutation schedule for layer l
                    if self.permutation_schedule[l, q, j] == 0:
                        # Order: R_y then R_z
                        qml.RY(phi=angle, wires=[q])
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        # Order: R_z then R_y
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])
            
            # Entanglement block for layer l (1-indexed layer: use l+1)
            # Apply base cyclic entanglement: connect each qubit q with (q+1) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # For layers l < L0 (1-indexed l <= L0), apply additional selective entanglement if correlation_matrix is provided
            if (l + 1) <= self.L0 and self.correlation_matrix is not None:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        if self.correlation_matrix[i, j] > self.corr_threshold:
                            qml.CNOT(wires=[i, j])
            
            # (Optional: insert calibration or error mitigation steps between layers if needed)
