import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Refined Fixed-Permutation Normalization with Conservative Entanglement feature map.
    
    This feature map processes an 80-dimensional PCA input by dividing it into 10 groups of 8 features each.
    For each group q (q = 0,...,9), the features are normalized using a precomputed mean (μ_q) and standard deviation (σ_q),
    and then scaled by a small global normalization factor γ (derived from robust dataset statistics). The normalized values
    are then multiplied by fixed scaling factors λ₍q,j₎ to yield rotation angles. These angles are encoded using a sequence
    of alternating R_y and R_z gates applied in a fixed, pre-optimized order σ(q,j).
    
    The circuit is organized in layers. In every layer, a baseline cyclic (ring) entanglement is applied by executing
    CNOT gates from each qubit to its neighbor. In early layers (l ≤ L₀), additional selective entanglement is incorporated
    by adding extra CNOT gates between qubit pairs (i, j) whose robust correlation (C₍ij₎) exceeds a conservatively high
    threshold T_strict. This static and conservative strategy aims to preserve signal fidelity while enhancing kernel
    expressivity.
    
    Overall, the state is prepared as follows:

      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E_ent^(l) ⊗₍q=1₎¹⁰ ∏₍j=1₎⁸ R_{σ(q,j)}(λ₍q,j₎ ⋅ ĥx₍q,j₎) ] |0⟩^(⊗10),

    where
      ĥx₍q,j₎ = ((x[8*q + j] - μ_q) / σ_q) × γ,
      E_ent^(l) = { E_cyclic ⋅ E_selective^(l)  for l ≤ L₀,  E_cyclic  for l > L₀ },
      E_cyclic = ∏₍q=0₎⁹ CNOT(q, (q+1) mod 10), and
      E_selective^(l) = ∏_{(i,j) ∈ Sₗ} CNOT(i, j),  with Sₗ = { (i,j) : C₍ij₎ > T_strict }.
    """

    def __init__(self, 
                 n_qubits: int = 10, 
                 n_layers: int = 1,
                 group_means: np.ndarray = None, 
                 group_stds: np.ndarray = None, 
                 gamma: float = 1.0, 
                 scaling_factors: np.ndarray = None, 
                 permutation_order: np.ndarray = None, 
                 correlation_matrix: np.ndarray = None, 
                 T_strict: float = 0.9, 
                 L0: int = None) -> None:
        """Initialize the feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers in the circuit. Default is 1.
            group_means (np.ndarray, optional): Array of shape (n_qubits,) containing the precomputed mean for each group.
                If None, defaults to a zero vector.
            group_stds (np.ndarray, optional): Array of shape (n_qubits,) containing the precomputed standard deviation for each group.
                If None, defaults to a ones vector.
            gamma (float, optional): Global normalization factor to adjust the dynamic range. Default is 1.0.
            scaling_factors (np.ndarray, optional): Array of shape (n_qubits, 8) with fixed scaling factors λ₍q,j₎.
                If None, defaults to an array with all entries set to π.
            permutation_order (np.ndarray, optional): Fixed rotation ordering of shape (n_qubits, 8).
                Each element should be 0 (apply R_y then R_z) or 1 (apply R_z then R_y). If None, defaults to all zeros.
            correlation_matrix (np.ndarray, optional): Array of shape (n_qubits, n_qubits) with robust correlation measures between groups.
                This is used to trigger selective entanglement. If None, only the cyclic entanglement is applied.
            T_strict (float, optional): Conservatively high threshold for selective entanglement. Default is 0.9.
            L0 (int, optional): Layer threshold such that for layers l ≤ L0 extra selective entanglement is applied.
                If None, defaults to max(1, n_layers // 2).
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

        self.gamma = gamma

        # Set scaling factors λ₍q,j₎
        if scaling_factors is None:
            self.scaling_factors = np.pi * np.ones((n_qubits, 8))
        else:
            if scaling_factors.shape != (n_qubits, 8):
                raise ValueError(f"scaling_factors must have shape ({n_qubits}, 8), got {scaling_factors.shape}")
            self.scaling_factors = scaling_factors

        # Set fixed rotation ordering
        if permutation_order is None:
            # Default: all zeros -> always apply R_y then R_z
            self.permutation_order = np.zeros((n_qubits, 8), dtype=int)
        else:
            if permutation_order.shape != (n_qubits, 8):
                raise ValueError(f"permutation_order must have shape ({n_qubits}, 8), got {permutation_order.shape}")
            self.permutation_order = permutation_order

        # Set correlation matrix if provided
        if correlation_matrix is not None:
            if correlation_matrix.shape != (n_qubits, n_qubits):
                raise ValueError(f"correlation_matrix must have shape ({n_qubits}, {n_qubits}), got {correlation_matrix.shape}")
        self.correlation_matrix = correlation_matrix

        self.T_strict = T_strict

        if L0 is None:
            self.L0 = max(1, n_layers // 2)
        else:
            self.L0 = L0

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The input vector x (of length 80) is split into 10 groups of 8 features. For each group q, the features are normalized using
        the precomputed mean and standard deviation, then scaled by the global factor γ, and finally multiplied by fixed scaling
        factors to yield rotation angles. The rotations are applied in a fixed order (R_y then R_z if permutation_order[q,j] = 0,
        else R_z then R_y). After local rotations, a cyclic entanglement is applied via CNOT gates. For layers l ≤ L0, if a
        correlation matrix is provided, additional selective entanglement is applied between qubit pairs (i, j) where the correlation
        exceeds T_strict.
        
        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}")

        for l in range(self.n_layers):
            # Local encoding: for each qubit, process its group of 8 features
            for q in range(self.n_qubits):
                # Extract the features for group q
                group_features = x[8 * q : 8 * q + 8]
                mu = self.group_means[q]
                sigma = self.group_stds[q]
                if sigma == 0:
                    normalized = group_features
                else:
                    normalized = (group_features - mu) / sigma
                # Apply global normalization factor γ
                normalized = normalized * self.gamma

                for j in range(8):
                    # Compute the rotation angle using fixed scaling factor
                    angle = self.scaling_factors[q, j] * normalized[j]
                    if self.permutation_order[q, j] == 0:
                        qml.RY(phi=angle, wires=[q])
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])
            
            # Apply baseline cyclic entanglement across all qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # For early layers (l+1 <= L0), apply additional selective entanglement if a correlation matrix is provided
            if (l + 1) <= self.L0 and self.correlation_matrix is not None:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        if self.correlation_matrix[i, j] > self.T_strict:
                            qml.CNOT(wires=[i, j])
            
            # Optional: light error mitigation (e.g., dynamical decoupling, measurement error correction) can be inserted here
