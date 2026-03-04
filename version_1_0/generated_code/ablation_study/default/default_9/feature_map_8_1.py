import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Refined Fixed-Permutation Normalization with Conservative Entanglement feature map.

    This feature map divides an 80-dimensional PCA input into 10 groups of 8 features each.
    Each group is normalized using its own mean (μ_q) and standard deviation (σ_q) so that for each group q
    and feature index j, the normalized feature is computed as:

        𝑥̂₍q,j₎ = (x[8*q + j] - μ_q) / σ_q

    Fixed scaling factors λ₍q,j₎ (typically derived from robust statistical measures) are then used to linearly map
    the normalized features to rotation angles. Qubit encoding is performed using a fixed pre-optimized rotation ordering
    σ(q,j) that applies alternating R_y and R_z gates consistently in every layer—if σ(q,j) = 0, then R_y is applied
    followed by R_z, and if σ(q,j) = 1, the order is reversed.

    The circuit is arranged in layers. In every layer a baseline cyclic entanglement is applied with CNOT gates connecting
    each qubit to its neighbor (i.e. CNOT(q, (q+1) mod 10)). In early layers (l ≤ L0), a composite entanglement block
    is added by applying additional selective CNOT gates between qubit pairs (i, j) for which a precomputed
    correlation measure C₍ij₎ exceeds a conservatively high threshold T_high.

    The overall state is therefore prepared as:

      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E_var^(l) ⊗₍q=1₎¹⁰ ∏₍j=1₎⁸ R_{σ(q,j)}(λ₍q,j₎ · 𝑥̂₍q,j₎) ] |0⟩^(⊗10),

    where
      E_var^(l) = { E_cyclic · E_selective^(l),  for l ≤ L0
                     E_cyclic,                for l > L0 }
      with E_cyclic = ∏₍q=1₎¹⁰ CNOT(q, (q+1) mod 10) and
           E_selective^(l) = ∏_{(i,j) ∈ S_l} CNOT(i,j),  S_l = { (i,j) : C₍ij₎ > T_high }.
    """
    
    def __init__(self,
                 n_qubits: int = 10,
                 n_layers: int = 1,
                 group_means: np.ndarray = None,
                 group_stds: np.ndarray = None,
                 scaling_factors: np.ndarray = None,
                 permutation_order: np.ndarray = None,
                 correlation_matrix: np.ndarray = None,
                 T_high: float = 0.9,
                 L0: int = None) -> None:
        """Initialize the feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers in the circuit. Default is 1.
            group_means (np.ndarray, optional): Array of shape (n_qubits,) with precomputed means for each group.
                If None, defaults to a zero vector.
            group_stds (np.ndarray, optional): Array of shape (n_qubits,) with precomputed standard deviations for each group.
                If None, defaults to a ones vector.
            scaling_factors (np.ndarray, optional): Array of shape (n_qubits, 8) with fixed scaling factors λ₍q,j₎.
                If None, defaults to π for each entry.
            permutation_order (np.ndarray, optional): Array of shape (n_qubits, 8) specifying the fixed rotation ordering.
                Each element should be 0 (apply R_y then R_z) or 1 (apply R_z then R_y). If None, defaults to all zeros.
            correlation_matrix (np.ndarray, optional): Array of shape (n_qubits, n_qubits) representing robust
                correlation measures between groups. Extra entanglement will be applied for pairs (i, j) with C₍ij₎ > T_high.
            T_high (float, optional): Conservatively high correlation threshold for selective entanglement. Default is 0.9.
            L0 (int, optional): Layer threshold such that for layers l ≤ L0 extra selective entanglement is applied.
                If None, defaults to max(1, n_layers // 2).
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
        
        # Initialize fixed rotation ordering (permutation)
        if permutation_order is None:
            # Default to all zeros: always apply R_y then R_z
            self.permutation_order = np.zeros((n_qubits, 8), dtype=int)
        else:
            if permutation_order.shape != (n_qubits, 8):
                raise ValueError(f"permutation_order must have shape ({n_qubits}, 8), got {permutation_order.shape}")
            self.permutation_order = permutation_order
        
        # Store the correlation matrix if provided
        if correlation_matrix is not None:
            if correlation_matrix.shape != (n_qubits, n_qubits):
                raise ValueError(f"correlation_matrix must have shape ({n_qubits}, {n_qubits}), got {correlation_matrix.shape}")
        self.correlation_matrix = correlation_matrix
        
        self.T_high = T_high
        
        # Set L0: if not provided, use half the layers (at least 1)
        if L0 is None:
            self.L0 = max(1, n_layers // 2)
        else:
            self.L0 = L0

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The input vector x (80-dimensional) is split into 10 groups of 8 features. For each group q, the features are normalized
        using the precomputed mean and standard deviation, then linearly scaled using the fixed scaling factors to yield
        rotation angles. The rotation ordering is fixed according to the pre-optimized permutation.

        After the local rotations, a baseline cyclic entanglement is applied via CNOT gates (connecting each qubit to its neighbor).
        For layers l ≤ L0, if a correlation matrix is provided, extra selective entanglement is applied between qubit pairs
        whose correlation exceeds T_high.
        
        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}")
        
        # Loop over each layer
        for l in range(self.n_layers):
            # Apply local rotations for each qubit
            for q in range(self.n_qubits):
                # Extract the 8 features for group q
                group_features = x[8 * q : 8 * q + 8]
                mu = self.group_means[q]
                sigma = self.group_stds[q]
                if sigma == 0:
                    normalized = group_features
                else:
                    normalized = (group_features - mu) / sigma
                
                # Apply rotation gates for each feature j in group q
                for j in range(8):
                    angle = self.scaling_factors[q, j] * normalized[j]
                    if self.permutation_order[q, j] == 0:
                        qml.RY(phi=angle, wires=[q])
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])
            
            # Apply baseline cyclic entanglement: for each qubit q, apply CNOT from q to (q+1) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # For early layers, apply additional selective entanglement if a correlation matrix is provided
            if (l + 1) <= self.L0 and self.correlation_matrix is not None:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        if self.correlation_matrix[i, j] > self.T_high:
                            qml.CNOT(wires=[i, j])
            
            # Optional: Insert light error mitigation techniques here (e.g., dynamical decoupling, measurement error correction)
