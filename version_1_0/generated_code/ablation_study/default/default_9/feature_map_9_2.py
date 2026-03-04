import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Hybrid Minimal Perturbation with Extended Connectivity feature map.

    This feature map partitions an 80-dimensional PCA-reduced input vector into 10 non-overlapping groups of 8 features each.
    For each group q, the features are normalized using its own mean (μ_q) and standard deviation (σ_q), yielding
      𝑥̂₍q,j₎ = ( x[8*q + j] - μ_q ) / σ_q
    These normalized values are then linearly scaled by fixed scaling factors λ₍q,j₎ (typically computed from robust statistics
    such as variance, skewness, and kurtosis) to yield rotation angles. The encoding on each qubit is performed via a sequence
    of alternating R_y and R_z gates applied in a fixed, pre-optimized rotation order. In addition, a minimal per-layer perturbation
    is introduced via a layer-dependent permutation schedule ηₗ, so that the effective rotation order in layer l is given by
      π'_l(q,j) = base_order(q,j) perturbed slightly.

    The entanglement is structured as follows:
      - Every layer applies a baseline cyclic entanglement E_cyclic, implemented by applying a CNOT from qubit q to qubit (q+1) mod 10.
      - For early layers (l ≤ L₀), the entanglement is augmented by two additional blocks:
            * A selective entanglement block E_select^(l) which applies extra CNOTs between qubit pairs (i, j) whose precomputed
              correlation coefficient C₍ij₎ exceeds a high threshold T_strict.
            * An additional tier block E_tier^(l) which applies extra CNOTs between qubit pairs (i, j) whose correlation falls in the
              intermediate range, i.e. T_lower < C₍ij₎ ≤ T_strict.
      - For layers l > L₀, only the baseline cyclic entanglement is used.

    Overall, the circuit is defined as:

         |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E_ext^(l) ⊗ ( ⨂₍q=0₎⁹ ∏₍j=0₎⁷ R_{ηₗ(q,j)}(λ₍q,j₎ * 𝑥̂₍q,j₎) ) ] |0⟩^(⊗10)

    where E_ext^(l) = E_cyclic ⋅ E_select^(l) ⋅ E_tier^(l) for l ≤ L₀ and E_ext^(l) = E_cyclic for l > L₀.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 n_layers: int = 1,
                 group_means: np.ndarray = None,
                 group_stds: np.ndarray = None,
                 scaling_factors: np.ndarray = None,
                 permutation_schedule: np.ndarray = None,
                 correlation_matrix: np.ndarray = None,
                 T_strict: float = 0.9,
                 T_lower: float = 0.7,
                 L0: int = None) -> None:
        """Initialize the feature map with all required hyperparameters.
        
        Args:
            n_qubits (int, optional): Number of qubits. For 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers in the circuit. Default is 1.
            group_means (np.ndarray, optional): Array of shape (n_qubits,) with the precomputed mean for each group.
                If None, defaults to a zero vector.
            group_stds (np.ndarray, optional): Array of shape (n_qubits,) with the precomputed standard deviation for each group.
                If None, defaults to a ones vector.
            scaling_factors (np.ndarray, optional): Array of shape (n_qubits, 8) with fixed scaling factors λ₍q,j₎.
                If None, defaults to π for each entry.
            permutation_schedule (np.ndarray, optional): Array of shape (n_layers, n_qubits, 8) specifying the rotation ordering
                for each layer. Each element should be 0 (apply R_y then R_z) or 1 (apply R_z then R_y). If None, a base permutation
                (all zeros) is generated and perturbed minimally by flipping each bit with probability 0.1.
            correlation_matrix (np.ndarray, optional): Array of shape (n_qubits, n_qubits) with robust correlation coefficients C₍ij₎.
                If provided, it is used to guide additional entanglement; otherwise, extra entanglement is skipped.
            T_strict (float, optional): High threshold for selective entanglement. Default is 0.9.
            T_lower (float, optional): Lower threshold for tier entanglement such that extra entanglement is applied if
                T_lower < C₍ij₎ ≤ T_strict. Default is 0.7.
            L0 (int, optional): Layer threshold such that for layers l ≤ L0 extra entanglement (both selective and tier) is applied,
                while layers l > L0 use only the baseline cyclic entanglement. If None, defaults to max(1, n_layers // 2).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        # Initialize group means
        if group_means is None:
            self.group_means = np.zeros(n_qubits)
        else:
            if group_means.shape != (n_qubits,):
                raise ValueError(f"group_means must have shape ({n_qubits},), got {group_means.shape}")
            self.group_means = group_means
        
        # Initialize group standard deviations
        if group_stds is None:
            self.group_stds = np.ones(n_qubits)
        else:
            if group_stds.shape != (n_qubits,):
                raise ValueError(f"group_stds must have shape ({n_qubits},), got {group_stds.shape}")
            self.group_stds = group_stds
        
        # Initialize fixed scaling factors λ₍q,j₎
        if scaling_factors is None:
            self.scaling_factors = np.pi * np.ones((n_qubits, 8))
        else:
            if scaling_factors.shape != (n_qubits, 8):
                raise ValueError(f"scaling_factors must have shape ({n_qubits}, 8), got {scaling_factors.shape}")
            self.scaling_factors = scaling_factors
        
        # Initialize permutation schedule ηₗ
        if permutation_schedule is None:
            base_perm = np.zeros((n_layers, n_qubits, 8), dtype=int)  # base: fixed ordering (e.g., always R_y then R_z)
            rng = np.random.RandomState(42)  # fixed seed for reproducibility
            perturb = (rng.rand(n_layers, n_qubits, 8) < 0.1).astype(int)  # flip with probability 0.1
            self.permutation_schedule = (base_perm + perturb) % 2
        else:
            if permutation_schedule.shape != (n_layers, n_qubits, 8):
                raise ValueError(f"permutation_schedule must have shape ({n_layers}, {n_qubits}, 8), got {permutation_schedule.shape}")
            self.permutation_schedule = permutation_schedule
        
        # Store correlation matrix if provided
        if correlation_matrix is not None:
            if correlation_matrix.shape != (n_qubits, n_qubits):
                raise ValueError(f"correlation_matrix must have shape ({n_qubits}, {n_qubits}), got {correlation_matrix.shape}")
        self.correlation_matrix = correlation_matrix
        
        self.T_strict = T_strict
        self.T_lower = T_lower
        
        if L0 is None:
            self.L0 = max(1, n_layers // 2)
        else:
            self.L0 = L0

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.
        
        The 80-dimensional input vector is split into 10 groups of 8 features. For each group q, the features are normalized
        using the precomputed mean μ_q and standard deviation σ_q, resulting in
                𝑥̂₍q,j₎ = ( x[8*q + j] - μ_q ) / σ_q,
        and then these normalized features are used to set rotation angles by multiplying with fixed scaling factors λ₍q,j₎.
        The rotation ordering for each qubit and each feature is determined by the permutation schedule for the current layer
        (with minimal perturbation applied per layer). After local rotations, a baseline cyclic entanglement is applied via
        CNOT gates. For layers with index (l+1) ≤ L0 and if a correlation matrix is provided, additional selective entanglement
        is applied: 
          - E_select^(l): extra CNOTs between qubit pairs (i,j) with C₍ij₎ > T_strict,
          - E_tier^(l): extra CNOTs between qubit pairs (i,j) with T_lower < C₍ij₎ ≤ T_strict.
        For layers l > L0, only the cyclic entanglement is applied.
        
        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}")
        
        # Process each layer
        for l in range(self.n_layers):
            # Local encoding: for each qubit q
            for q in range(self.n_qubits):
                # Get the 8 features for qubit q
                features = x[8 * q : 8 * q + 8]
                mu = self.group_means[q]
                sigma = self.group_stds[q]
                if sigma == 0:
                    normalized = features
                else:
                    normalized = (features - mu) / sigma
                
                # For each feature, compute the rotation angle and apply rotations
                for j in range(8):
                    angle = self.scaling_factors[q, j] * normalized[j]
                    # Determine rotation order from the permutation schedule of layer l for qubit q, feature j
                    if self.permutation_schedule[l, q, j] == 0:
                        qml.RY(phi=angle, wires=[q])
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])
            
            # Baseline cyclic entanglement: connect each qubit q to (q+1) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # For early layers (l+1 <= L0), apply extra entanglement if a correlation matrix is provided
            if (l + 1) <= self.L0 and self.correlation_matrix is not None:
                # Selective entanglement: for pairs (i, j) with correlation > T_strict
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        if self.correlation_matrix[i, j] > self.T_strict:
                            qml.CNOT(wires=[i, j])
                # Tier entanglement: for pairs (i, j) with T_lower < correlation <= T_strict
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        if self.correlation_matrix[i, j] > self.T_lower and self.correlation_matrix[i, j] <= self.T_strict:
                            qml.CNOT(wires=[i, j])
            # End of layer l
            # (Optional: Insert light error mitigation techniques here if needed)
