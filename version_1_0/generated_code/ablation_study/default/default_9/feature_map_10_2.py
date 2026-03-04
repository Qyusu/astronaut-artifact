import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Optimized Next‐Nearest Entanglement with Minimal Rotation Perturbation feature map.
    
    This feature map partitions an 80-dimensional PCA-reduced input into 10 non-overlapping groups of 8 features each.
    For each group q, the features are locally normalized using its precomputed mean (μ₍q₎) and standard deviation (σ₍q₎):

        x̂₍q,j₎ = ( x[8*q + j] - μ₍q₎ ) / σ₍q₎

    These normalized values are then scaled with fixed scaling factors λ₍q,j₎—derived from robust statistics—to obtain rotation angles.
    Qubit encoding is achieved via alternating R_y and R_z rotations applied in a fixed, pre-optimized order. A minimal layer-dependent
    perturbation, given by ηₗ, is added to the base rotation ordering so that the effective ordering for layer l is

        π'ₗ(q,j) = π_fixed(q,j) + ηₗ(q,j)  (mod 2),

    where an outcome of 0 indicates applying R_y then R_z, and 1 indicates R_z then R_y.
    
    In every layer, a baseline cyclic entanglement is applied via CNOT gates connecting each qubit to its neighbor.
    For early layers (l ≤ L₀), additional selective entanglement is incorporated: next-nearest neighbor (offset +2)
    CNOT connections are added between qubits q and (q+2) mod 10 if the precomputed correlation coefficient between these groups
    exceeds a tuned threshold T_hybrid.
    
    Overall, the state is prepared as follows:

        |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E^(l) ⊗ ( ⨂₍q=0₎⁹ ∏₍j=0₎⁷ R_{π_fixed(q,j)+ηₗ(q,j)}(λ₍q,j₎ · x̂₍q,j₎) ) ] |0⟩^(⊗10),

    where
        E^(l) = { E_cyclic ⋅ E_select^(l)  for l ≤ L₀,
                  E_cyclic                for l > L₀ },
        E_cyclic = ∏₍q=0₎⁹ CNOT(q, (q+1) mod 10), and
        E_select^(l) = ∏₍q=0₎⁹ [ CNOT(q, (q+2) mod 10) ] if the correlation between qubit q and qubit (q+2) exceeds T_hybrid.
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
                 T_hybrid: float = 0.9,
                 L0: int = None) -> None:
        """Initialize the feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers in the circuit. Default is 1.
            group_means (np.ndarray, optional): Array of shape (n_qubits,) with the precomputed mean for each group.
                If None, defaults to a zero vector.
            group_stds (np.ndarray, optional): Array of shape (n_qubits,) with the precomputed standard deviation for each group.
                If None, defaults to a ones vector.
            scaling_factors (np.ndarray, optional): Array of shape (n_qubits, 8) with fixed scaling factors λ₍q,j₎.
                If None, defaults to π for every entry.
            permutation_order (np.ndarray, optional): Fixed base rotation ordering of shape (n_qubits, 8).
                Each element should be 0 (denoting R_y then R_z) or 1 (denoting R_z then R_y). If None, defaults to all zeros.
            perturbation_schedule (np.ndarray, optional): Array of shape (n_layers, n_qubits, 8) indicating the minimal per-layer
                perturbation ηₗ to be added to the base ordering. Each element is 0 or 1. If None, a default schedule is generated
                with a 10% flip probability.
            correlation_matrix (np.ndarray, optional): Array of shape (n_qubits, n_qubits) with precomputed correlation coefficients
                between groups. Used for selective extra entanglement. If None, selective entanglement is skipped.
            T_hybrid (float, optional): Tuned threshold for next-nearest neighbor entanglement. Default is 0.9.
            L0 (int, optional): Layer threshold such that for layers l ≤ L0 extra entanglement is applied. If None, defaults to max(1, n_layers // 2).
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
        
        # Set fixed scaling factors (λ₍q,j₎)
        if scaling_factors is None:
            self.scaling_factors = np.pi * np.ones((n_qubits, 8))
        else:
            if scaling_factors.shape != (n_qubits, 8):
                raise ValueError(f"scaling_factors must have shape ({n_qubits}, 8), got {scaling_factors.shape}")
            self.scaling_factors = scaling_factors
        
        # Set fixed base rotation ordering
        if permutation_order is None:
            self.permutation_order = np.zeros((n_qubits, 8), dtype=int)  # default ordering: always R_y then R_z
        else:
            if permutation_order.shape != (n_qubits, 8):
                raise ValueError(f"permutation_order must have shape ({n_qubits}, 8), got {permutation_order.shape}")
            self.permutation_order = permutation_order
        
        # Set per-layer perturbation schedule
        if perturbation_schedule is None:
            rng = np.random.RandomState(42)  # for reproducibility
            self.perturbation_schedule = (rng.rand(n_layers, n_qubits, 8) < 0.1).astype(int)
        else:
            if perturbation_schedule.shape != (n_layers, n_qubits, 8):
                raise ValueError(f"perturbation_schedule must have shape ({n_layers}, {n_qubits}, 8), got {perturbation_schedule.shape}")
            self.perturbation_schedule = perturbation_schedule
        
        # Set correlation matrix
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

        The 80-dimensional input is partitioned into 10 groups of 8 features. For each group q, normalize the features using
        the precomputed mean and standard deviation, and multiply by the fixed scaling factors to obtain rotation angles.
        The effective rotation ordering for layer l is given by the fixed base ordering plus the minimal perturbation
        (mod 2). After the local rotations, a baseline cyclic entanglement is applied in every layer. For layers with index
        (l+1) ≤ L0, if a correlation matrix is provided, next-nearest neighbor entanglement (offset +2) is selectively added
        when the correlation between qubit q and qubit (q+2) mod n_qubits exceeds the threshold T_hybrid.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}")
        
        # Loop over layers
        for l in range(self.n_layers):
            # For each qubit, encode its group of 8 features
            for q in range(self.n_qubits):
                start_idx = 8 * q
                group_feats = x[start_idx : start_idx + 8]
                mu = self.group_means[q]
                sigma = self.group_stds[q]
                if sigma == 0:
                    norm_feats = group_feats
                else:
                    norm_feats = (group_feats - mu) / sigma
                
                # Apply rotation gates for each feature
                for j in range(8):
                    angle = self.scaling_factors[q, j] * norm_feats[j]
                    # Effective ordering: base permutation plus perturbation modulo 2
                    effective_order = (self.permutation_order[q, j] + self.perturbation_schedule[l, q, j]) % 2
                    if effective_order == 0:
                        qml.RY(phi=angle, wires=[q])
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])
            
            # Baseline cyclic entanglement: apply CNOT from each qubit to its neighbor
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # For early layers (l+1 ≤ L0), apply selective next-nearest neighbor entanglement
            if (l + 1) <= self.L0 and self.correlation_matrix is not None:
                for q in range(self.n_qubits):
                    target_nn = (q + 2) % self.n_qubits
                    # Check if the correlation between qubit q and its next-nearest neighbor exceeds T_hybrid
                    if self.correlation_matrix[q, target_nn] > self.T_hybrid:
                        qml.CNOT(wires=[q, target_nn])
            # End of layer loop
            # (Optional: additional error mitigation can be inserted here)
