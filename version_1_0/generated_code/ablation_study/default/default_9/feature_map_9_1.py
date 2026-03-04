import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Perturbed Fixed-Permutation with Hybrid Entanglement feature map.

    This feature map partitions an 80-dimensional input into 10 non-overlapping groups of 8 features each.
    For each group q, the features are normalized using the precomputed mean (μ₍q₎) and standard deviation (σ₍q₎),
    and then scaled by fixed factors (λ₍q,j₎), which are typically derived from robust statistics (variance, skewness, kurtosis).
    The resulting normalized values, \(\hat{x}_{q,j}\), are mapped to rotation angles that are applied to qubits
    using alternating R_y and R_z gates. A fixed, pre-optimized rotation ordering is used, which is slightly perturbed per
    layer via a layer-dependent permutation function, \(\eta_l(q,j)\), to break symmetry.

    In each layer, a baseline cyclic entanglement is applied by performing CNOT gates from each qubit q to qubit (q+1) mod 10.
    In early layers (l ≤ L₀), this cyclic entanglement is augmented with selective extra entanglement. In these layers,
    selective CNOT gates are added between qubit pairs (i,j) whose precomputed correlation coefficient C₍ij₎ exceeds a
    hybrid threshold T_hybrid, and extra entanglement is applied in a fixed pattern using next-nearest neighbor (offset +2)
    and diametrical (offset +5) connections.

    The overall circuit is given by:

      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E^(l) ⊗ (⊗₍q=1₎¹⁰ ∏₍j=1₎⁸ R_{ηₗ(q,j)}(λ₍q,j₎ · \hat{x}_{q,j}) ) ] |0⟩^(⊗10),

    with
      \(\hat{x}_{q,j} = \frac{x_{8*q + j} - μ₍q₎}{σ₍q₎}\),
      E^(l) = { E_cyclic ⋅ E_selective^(l) ⋅ E_extra^(l)  for l ≤ L₀,
                 E_cyclic                              for l >  L₀ },
      E_cyclic = ∏₍q=0₎⁹ CNOT(q, (q+1) mod 10),
      E_selective^(l) = ∏_{(i,j) ∈ S^h_l} CNOT(i,j) with S^h_l = { (i,j) : C₍ij₎ > T_hybrid },
      E_extra^(l) = (∏₍q=0₎⁹ CNOT(q, (q+2) mod 10)) ⋅ (∏₍q=0₎⁹ CNOT(q, (q+5) mod 10)).
    """

    def __init__(self,
                 n_qubits: int = 10,
                 n_layers: int = 1,
                 group_means: np.ndarray = None,
                 group_stds: np.ndarray = None,
                 scaling_factors: np.ndarray = None,
                 permutation_schedule: np.ndarray = None,
                 correlation_matrix: np.ndarray = None,
                 T_hybrid: float = 0.8,
                 L0: int = None) -> None:
        """Initialize the feature map with all required hyperparameters.
        
        Args:
            n_qubits (int): Number of qubits (default 10, corresponding to an 80-dimensional input).
            n_layers (int): Number of layers in the circuit (default 1).
            group_means (np.ndarray): Array of shape (n_qubits,) with precomputed means for each group. Defaults to zeros.
            group_stds (np.ndarray): Array of shape (n_qubits,) with precomputed standard deviations for each group. Defaults to ones.
            scaling_factors (np.ndarray): Array of shape (n_qubits, 8) with fixed scaling factors λ₍q,j₎. Defaults to π.
            permutation_schedule (np.ndarray): Array of shape (n_layers, n_qubits, 8) specifying the rotation ordering.
                Each element is 0 (apply R_y then R_z) or 1 (apply R_z then R_y). If None, a base permutation of all zeros is
                slightly perturbed (with 10% probability of flipping) to introduce minimal per-layer variation.
            correlation_matrix (np.ndarray): Array of shape (n_qubits, n_qubits) with precomputed correlation coefficients C₍ij₎.
                Used for selective entanglement. If None, selective entanglement is skipped.
            T_hybrid (float): Hybrid threshold for selective entanglement (default 0.8).
            L0 (int): Layer threshold: layers with index (l+1) ≤ L0 have extra entanglement applied; defaults to max(1, n_layers//2).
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

        # Set scaling factors (λ₍q,j₎)
        if scaling_factors is None:
            self.scaling_factors = np.pi * np.ones((n_qubits, 8))
        else:
            if scaling_factors.shape != (n_qubits, 8):
                raise ValueError(f"scaling_factors must have shape ({n_qubits}, 8), got {scaling_factors.shape}")
            self.scaling_factors = scaling_factors

        # Set permutation schedule (ηₗ) with slight per-layer perturbation
        if permutation_schedule is None:
            # Base permutation: all zeros (fixed ordering, e.g., always R_y then R_z)
            base_perm = np.zeros((n_layers, n_qubits, 8), dtype=int)
            rng = np.random.RandomState(42)  # for reproducibility
            # Perturbation: flip each bit with probability 0.1
            perturb = (rng.rand(n_layers, n_qubits, 8) < 0.1).astype(int)
            self.permutation_schedule = (base_perm + perturb) % 2
        else:
            if permutation_schedule.shape != (n_layers, n_qubits, 8):
                raise ValueError(f"permutation_schedule must have shape ({n_layers}, {n_qubits}, 8), got {permutation_schedule.shape}")
            self.permutation_schedule = permutation_schedule

        # Set the correlation matrix if provided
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
        
        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}")

        # Loop over layers
        for l in range(self.n_layers):
            # Local encoding for each qubit
            for q in range(self.n_qubits):
                # Extract group q features
                group_feats = x[8 * q : 8 * q + 8]
                mu = self.group_means[q]
                sigma = self.group_stds[q]
                if sigma == 0:
                    normalized = group_feats
                else:
                    normalized = (group_feats - mu) / sigma
                
                # Apply fixed scaling factors to get rotation angles
                for j in range(8):
                    angle = self.scaling_factors[q, j] * normalized[j]
                    # Determine rotation ordering according to the perturbed permutation for layer l
                    if self.permutation_schedule[l, q, j] == 0:
                        qml.RY(phi=angle, wires=[q])
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])
            
            # Apply baseline cyclic entanglement: CNOT between qubit q and (q+1) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # For early layers, add additional selective and extra entanglement
            if (l + 1) <= self.L0:
                # Apply selective entanglement: for pairs (i,j) where correlation > T_hybrid
                if self.correlation_matrix is not None:
                    for i in range(self.n_qubits):
                        for j in range(i + 1, self.n_qubits):
                            if self.correlation_matrix[i, j] > self.T_hybrid:
                                qml.CNOT(wires=[i, j])
                # Apply extra entanglement: next-nearest neighbors (offset +2) and diametrical partners (offset +5)
                for q in range(self.n_qubits):
                    target_extra1 = (q + 2) % self.n_qubits
                    qml.CNOT(wires=[q, target_extra1])
                for q in range(self.n_qubits):
                    target_extra2 = (q + 5) % self.n_qubits
                    qml.CNOT(wires=[q, target_extra2])
            # End of layer loop
            # (Optional: Insert any light error mitigation techniques here if desired)
