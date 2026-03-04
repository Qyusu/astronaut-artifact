import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Dynamic Rotation Ordering with Correlation-Driven Selective Entanglement feature map.

    This feature map splits an 80-dimensional input into 10 non-overlapping groups of 8 features, assigning each group
    to a specific qubit so as to preserve local feature details. Prior to encoding, each group's features are normalized
    (using min-max normalization) to ensure a consistent scale, which complements the fixed scaling factors derived from
    variance computations. Each qubit is then encoded via a series of rotation gates, where the order of R_y and R_z rotations
    is dynamically varied across layers according to a predetermined pseudo-random permutation schedule (denoted by
    πₗ(q,j)). In this scheme, the rotation angle for a given feature is computed as the product of a fixed scaling constant
    (λ₍q₎) for the q-th group and the normalized feature value.

    After the local rotations, a base cyclic entanglement (E_cyclic) is applied by connecting each qubit to its immediate
    neighbor via CNOT gates. In addition, if a precomputed feature correlation matrix is provided, an extra selective entanglement
    block (E_selective) is implemented. Here, an adaptive, percentile-based threshold is computed and extra CNOT gates are
    applied between qubit pairs whose correlation exceeds this threshold. This selective entanglement is designed to
    capture statistically significant global feature correlations.

    Overall, for L layers, the circuit is constructed as follows:

      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E_selective · E_cyclic · (⊗₍q₌₁₀₎ ∏₍j₌₁₈₎ R_{πₗ(q,j)}(λ₍q₎ · normalized(x₍8q+j₎)) ) ] |0⟩^(⊗10)

    where E_cyclic = ∏₍q₌₁₀₎ CNOT(q, (q+1) mod 10) and
          E_selective = ∏_{(i,j)∈S'} CNOT(i, j) with S' being the set of qubit pairs having correlation above an adaptive threshold.
    """
    
    def __init__(self, n_qubits: int = 10, n_layers: int = 1,
                 lambda_factors: np.ndarray = None,
                 correlation_matrix: np.ndarray = None,
                 permutation_schedule: np.ndarray = None) -> None:
        """Initialize the feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers of the encoding and entanglement blocks. Default is 1.
            lambda_factors (np.ndarray, optional): Fixed scaling constants for each qubit (shape (n_qubits,)).
                These are derived from variance computations of the feature groups. If None, defaults to π for each qubit.
            correlation_matrix (np.ndarray, optional): A precomputed feature correlation matrix (shape (n_qubits, n_qubits))
                that guides the selective entanglement. Extra CNOT gates are added for qubit pairs with correlation
                exceeding an adaptive threshold. If not provided, only the base cyclic entanglement is applied.
            permutation_schedule (np.ndarray, optional): A predetermined permutation schedule (shape (n_layers, n_qubits, 8))
                that dictates the rotation ordering for each qubit and each feature in every layer. Each entry should be 0 or 1,
                where 0 indicates the order R_y then R_z, and 1 indicates R_z then R_y. If None, a default pseudo-random
                schedule is generated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        # Initialize lambda_factors: one scaling constant per qubit
        if lambda_factors is None:
            self.lambda_factors = np.pi * np.ones(n_qubits)
        else:
            if lambda_factors.shape != (n_qubits,):
                raise ValueError(f"lambda_factors must have shape ({n_qubits},), got {lambda_factors.shape}")
            self.lambda_factors = lambda_factors
        
        # Store the correlation matrix if provided (expected shape: (n_qubits, n_qubits))
        if correlation_matrix is not None:
            if correlation_matrix.shape != (n_qubits, n_qubits):
                raise ValueError(f"correlation_matrix must have shape ({n_qubits}, {n_qubits}), got {correlation_matrix.shape}")
        self.correlation_matrix = correlation_matrix
        
        # Initialize the permutation schedule: shape (n_layers, n_qubits, 8)
        if permutation_schedule is None:
            rng = np.random.RandomState(42)  # fixed seed for reproducibility
            self.permutation_schedule = rng.randint(0, 2, size=(n_layers, n_qubits, 8))
        else:
            if permutation_schedule.shape != (n_layers, n_qubits, 8):
                raise ValueError(f"permutation_schedule must have shape ({n_layers}, {n_qubits}, 8), got {permutation_schedule.shape}")
            self.permutation_schedule = permutation_schedule
    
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
            # Local rotations on each qubit using normalized feature groups
            for q in range(self.n_qubits):
                # Extract the 8 features for qubit q
                group_features = x[8 * q : 8 * q + 8]
                # Normalize the group using min-max normalization
                min_val = np.min(group_features)
                max_val = np.max(group_features)
                if max_val > min_val:
                    normalized_features = (group_features - min_val) / (max_val - min_val)
                else:
                    normalized_features = group_features
                
                # Apply rotations for each feature in the group
                for j in range(8):
                    angle = self.lambda_factors[q] * normalized_features[j]
                    # Determine rotation order from the permutation schedule
                    if self.permutation_schedule[l, q, j] == 0:
                        # Order: R_y then R_z
                        qml.RY(phi=angle, wires=[q])
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        # Order: R_z then R_y
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])
            
            # Apply base cyclic entanglement: connect each qubit q to (q+1) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # Apply selective entanglement if a correlation matrix is provided
            if self.correlation_matrix is not None:
                # Compute adaptive threshold based on a chosen percentile (e.g., 75th percentile)
                upper_indices = np.triu_indices(self.n_qubits, k=1)
                correlations = self.correlation_matrix[upper_indices]
                theta = np.percentile(correlations, 75)
                
                # For each qubit pair (i, j) with i < j, apply a CNOT if the correlation exceeds the threshold
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        if self.correlation_matrix[i, j] > theta:
                            qml.CNOT(wires=[i, j])
            
            # Optional: Insert additional calibration or error mitigation steps between layers if needed
