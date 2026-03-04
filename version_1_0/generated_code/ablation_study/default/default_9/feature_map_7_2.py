import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Adaptive Entanglement and Hybrid Rotation with Enhanced Global-Local Normalization feature map.
    
    This feature map processes an 80-dimensional PCA-reduced input by partitioning it into 10 groups of 8 features,
    each corresponding to one qubit. For each group q, the features are first normalized locally using precomputed
    means (μ_q) and standard deviations (σ_q), and then scaled by a global normalization factor G (e.g., derived from the
    overall interquartile range). The normalized value is computed as:

        𝚡̂₍q,j₎ = ((x[8*q + j] - μ_q) / σ_q) × G

    Each 𝚡̂₍q,j₎ is then converted into a rotation angle by multiplying with a fixed scaling factor λ_q (which is
    determined via robust metrics such as variance, skewness, and kurtosis). Qubit encoding is achieved using a sequence
    of alternating R_y and R_z rotations. The ordering of these rotations in each layer is determined by a perturbed
    permutation schedule defined as:

        π'_l(q,j) = π_base(q,j) + δ_l(q,j)  (mod 2),

    where an entry of 0 indicates applying R_y then R_z, and 1 indicates applying R_z then R_y.
    
    The circuit is built in layers. Every layer applies a baseline cyclic entanglement (E_cyclic) via CNOT gates
    linking each qubit to its neighbor (i.e. CNOT(q, (q+1) mod 10)). For early layers (l ≤ L0), an additional
    selective entanglement module is applied where extra CNOT gates are added between qubit pairs whose robust
    correlation exceeds an adaptive threshold T_adaptive. This adaptive entanglement helps capture significant
    global inter-group correlations while controlling circuit depth and noise.
    
    Overall, the state is prepared as:

      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E_var^(l) · (⊗₍q=1₎¹⁰ ∏₍j=1₎⁸ R_{π'_l(q,j)}(λ_q · 𝚡̂₍q,j₎)) ] |0⟩^(⊗10),

    where for layer l:
      E_var^(l) = E_cyclic · E_selective^(l)   if l ≤ L0,
                 = E_cyclic                    if l > L0,
    with E_cyclic = ∏₍q=1₎¹⁰ CNOT(q, (q+1) mod 10) and
         E_selective^(l) = ∏_{(i,j) ∈ S'_l} CNOT(i,j),  where S'_l = {(i,j) : C₍ij₎ > T_adaptive}.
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
            global_norm (float, optional): Global normalization factor G. Default is 1.0.
            scaling_factors (np.ndarray, optional): Array of shape (n_qubits,) with fixed scaling factors λ_q.
                If None, defaults to an array with all entries equal to π.
            permutation_schedule (np.ndarray, optional): Array of shape (n_layers, n_qubits, 8) defining the rotation ordering.
                Each element is 0 (R_y then R_z) or 1 (R_z then R_y). If None, a default base permutation (all zeros) is
                perturbed by flipping each bit with a 10% probability.
            correlation_matrix (np.ndarray, optional): Array of shape (n_qubits, n_qubits) representing robust correlation
                measures between groups. Used to determine extra entanglement.
            T_adaptive (float, optional): Adaptive threshold for selective entanglement. If None and correlation_matrix is
                provided, it is computed as the mean plus the standard deviation of the off-diagonal correlation values.
            L0 (int, optional): Layer threshold such that for layers l ≤ L0, extra selective entanglement is applied; for
                layers l > L0, only cyclic entanglement is used. If None, defaults to max(1, n_layers // 2).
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

        # Initialize scaling factors λ_q for each qubit
        if scaling_factors is None:
            self.scaling_factors = np.pi * np.ones(n_qubits)
        else:
            if scaling_factors.shape != (n_qubits,):
                raise ValueError(f"scaling_factors must have shape ({n_qubits},), got {scaling_factors.shape}")
            self.scaling_factors = scaling_factors

        # Initialize permutation schedule: shape (n_layers, n_qubits, 8)
        if permutation_schedule is None:
            base_perm = np.zeros((n_layers, n_qubits, 8), dtype=int)  # base permutation (all zeros)
            rng = np.random.RandomState(42)  # fixed seed for reproducibility
            # Perturbation: flip each bit with probability 10%
            delta = (rng.rand(n_layers, n_qubits, 8) < 0.1).astype(int)
            self.permutation_schedule = (base_perm + delta) % 2
        else:
            if permutation_schedule.shape != (n_layers, n_qubits, 8):
                raise ValueError(f"permutation_schedule must have shape ({n_layers}, {n_qubits}, 8), got {permutation_schedule.shape}")
            self.permutation_schedule = permutation_schedule

        # Store the correlation matrix if provided
        if correlation_matrix is not None:
            if correlation_matrix.shape != (n_qubits, n_qubits):
                raise ValueError(f"correlation_matrix must have shape ({n_qubits}, {n_qubits}), got {correlation_matrix.shape}")
        self.correlation_matrix = correlation_matrix

        # Set the adaptive threshold T_adaptive
        if T_adaptive is None and self.correlation_matrix is not None:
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
        """Construct the quantum circuit for the feature map.
        
        The 80-dimensional input is partitioned into 10 groups of 8 features. For each group q, the features are normalized using
        the precomputed mean and standard deviation, then scaled by the global normalization factor. The resulting value is
        multiplied by the fixed scaling factor λ_q to yield a rotation angle. The order of applying R_y and R_z gates is
        determined by the perturbed permutation schedule for the current layer.
        After local rotations, a cyclic entanglement is applied via CNOT gates connecting qubit q to (q+1) mod n_qubits.
        In layers l ≤ L0, if a correlation matrix is provided, additional selective entanglement is applied between
        qubit pairs whose correlation exceeds T_adaptive.
        
        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}")
        
        for l in range(self.n_layers):
            # Local rotations for each qubit
            for q in range(self.n_qubits):
                # Extract features for qubit q (indices 8*q to 8*q+7)
                group_features = x[8 * q : 8 * q + 8]
                mu = self.group_means[q]
                sigma = self.group_stds[q]
                if sigma == 0:
                    normalized = group_features
                else:
                    normalized = (group_features - mu) / sigma
                # Apply global normalization factor G
                normalized = normalized * self.global_norm
                
                for j in range(8):
                    angle = self.scaling_factors[q] * normalized[j]
                    # Determine rotation order: 0 -> R_y then R_z, 1 -> R_z then R_y
                    if self.permutation_schedule[l, q, j] == 0:
                        qml.RY(phi=angle, wires=[q])
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])
            
            # Apply baseline cyclic entanglement: for each qubit q, apply CNOT from q to (q+1) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # For early layers (l+1 <= L0), apply additional selective entanglement if correlation_matrix is provided
            if (l + 1) <= self.L0 and self.correlation_matrix is not None and self.T_adaptive is not None:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        if self.correlation_matrix[i, j] > self.T_adaptive:
                            qml.CNOT(wires=[i, j])
            
            # Optional: Insert non-trainable error mitigation techniques (e.g., Bit Flip Tolerance) here if needed
