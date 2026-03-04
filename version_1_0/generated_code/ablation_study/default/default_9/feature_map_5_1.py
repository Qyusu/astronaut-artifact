import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Data-Driven Adaptive Entanglement with Extended Statistical Scaling feature map.

    This feature map divides an 80-dimensional PCA-reduced input into 10 groups of 8 features each, assigning each group to a
    distinct qubit. Each qubit encodes its feature group using a sequence of R_y and R_z rotations, where the rotation angles
    are computed as a fixed linear function of the input features multiplied by group-specific scaling factors
    (λ_{q,j}). These scaling factors are assumed to be precomputed from extended statistical measures (variance, skewness,
    and kurtosis) and normalized to prevent over-rotation.

    In addition to an always-applied base cyclic entanglement (E_cyclic) via CNOT gates connecting adjacent qubits, a
    data-driven entanglement layer (E_data) is introduced. If a feature correlation matrix is provided, a dynamic threshold
    (Θ) is computed (e.g., as mean plus one standard deviation of the correlation values) and extra CNOT gates are
    added between qubit pairs (i, j) whose correlation exceeds Θ.

    Finally, a fixed precomputed permutation schedule is used to vary the order of the R_y and R_z rotations across layers,
    thus breaking circuit symmetries. That is, for each layer l, qubit q and feature index j the rotation order is determined
    by a permutation function σ(l, q, j): if σ(l, q, j) = 0 the rotations are applied in the order R_y followed by R_z,
    otherwise they are applied in the order R_z followed by R_y.

    The overall circuit for L layers is:

      |Φ(x)⟩ = (∏ₗ₌₁ᴸ [ E_cyclic · E_data · (⊗₍q₌₁₎¹⁰ ∏₍j₌₁₎⁸ R_{σ(l,q,j)}(λ_{q,j}·x_{8(q-1)+j}) ) ]) |0⟩^(⊗10),

    where E_cyclic = ∏₍q₌₁₎¹⁰ CNOT(q, (q+1) mod 10) and
          E_data = ∏_{(i,j)∈S} CNOT(i, j), with S = {(i, j) : Corr(i,j) > Θ}.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 1,
                 lambda_factors: np.ndarray = None,
                 correlation_matrix: np.ndarray = None,
                 permutation_schedule: np.ndarray = None) -> None:
        """Initialize the Data-Driven Adaptive Entanglement with Extended Statistical Scaling feature map.

        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers (repetitions) of the encoding and entanglement blocks. Default is 1.
            lambda_factors (np.ndarray, optional): A fixed scaling factor matrix (λ) for the rotations with shape (n_qubits, 8).
                                                   These factors are derived from extended statistical measures of the data.
                                                   If None, a default matrix with all entries set to π is used.
            correlation_matrix (np.ndarray, optional): A precomputed feature correlation matrix with shape (n_qubits, n_qubits)
                                                       guiding extra data-driven entanglement. If provided, extra CNOT gates will be applied
                                                       between qubit pairs with correlation exceeding a dynamic threshold (Θ).
            permutation_schedule (np.ndarray, optional): A precomputed permutation schedule with shape (n_layers, n_qubits, 8)
                                                         that determines the ordering of rotations on each qubit in each layer.
                                                         Each entry should be 0 or 1, where 0 means apply R_y then R_z, and 1 means apply R_z then R_y.
                                                         If None, a default schedule is used: for odd-numbered layers (1-indexed), 0 is used; for even-numbered layers, 1 is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Initialize lambda factors for rotations; shape should be (n_qubits, 8)
        if lambda_factors is None:
            self.lambda_factors = np.pi * np.ones((n_qubits, 8))
        else:
            if lambda_factors.shape != (n_qubits, 8):
                raise ValueError(f"lambda_factors must have shape ({n_qubits}, 8), got {lambda_factors.shape}")
            self.lambda_factors = lambda_factors

        # Store the correlation matrix if provided; expected shape is (n_qubits, n_qubits)
        if correlation_matrix is not None and correlation_matrix.shape != (n_qubits, n_qubits):
            raise ValueError(f"correlation_matrix must have shape ({n_qubits}, {n_qubits}), got {correlation_matrix.shape}")
        self.correlation_matrix = correlation_matrix

        # Initialize the permutation schedule
        # If not provided, use a default: for layer l (0-indexed), if (l+1) is odd, use 0 (R_y then R_z), else use 1 (R_z then R_y)
        if permutation_schedule is None:
            self.permutation_schedule = np.zeros((n_layers, n_qubits, 8), dtype=int)
            for l in range(n_layers):
                if (l + 1) % 2 == 1:
                    self.permutation_schedule[l, :, :] = 0  # odd layers: R_y then R_z
                else:
                    self.permutation_schedule[l, :, :] = 1  # even layers: R_z then R_y
        else:
            if permutation_schedule.shape != (n_layers, n_qubits, 8):
                raise ValueError(f"permutation_schedule must have shape ({n_layers}, {n_qubits}, 8), got {permutation_schedule.shape}")
            self.permutation_schedule = permutation_schedule

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map using a data-driven adaptive entanglement strategy
        with extended statistical scaling.
        
        The input vector x must be 80-dimensional. It is divided into 10 groups of 8 features, each mapped to a qubit.
        For each qubit q, and for each feature index j (0 to 7), a rotation angle is computed as:
            angle = lambda_factors[q, j] * x[8*q + j]
        The order in which the R_y and R_z rotations are applied is determined by the permutation schedule for the current layer:
            if permutation_schedule[l, q, j] == 0: apply R_y then R_z
            if permutation_schedule[l, q, j] == 1: apply R_z then R_y
        
        After the local rotations, two entanglement blocks are applied sequentially:
          1. E_cyclic: a base cyclic entanglement connecting each qubit to its neighbor via CNOT gates.
          2. E_data: if a correlation matrix is provided, a dynamic threshold Θ is computed as (mean + std) of its values; then,
                     for each qubit pair (i, j) with i < j, if correlation_matrix[i, j] > Θ, a CNOT gate is applied between them.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}.")

        # Loop over layers
        for l in range(self.n_layers):
            # Local rotations for each qubit
            for q in range(self.n_qubits):
                base_idx = 8 * q
                for j in range(8):
                    feature_value = x[base_idx + j]
                    angle = self.lambda_factors[q, j] * feature_value
                    # Determine rotation order from the permutation schedule
                    if self.permutation_schedule[l, q, j] == 0:
                        # Order: R_y then R_z
                        qml.RY(phi=angle, wires=[q])
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        # Order: R_z then R_y
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])

            # Base cyclic entanglement: E_cyclic
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])

            # Data-driven entanglement: E_data (if correlation_matrix is provided)
            if self.correlation_matrix is not None:
                # Compute dynamic threshold Θ as mean + std of the correlation matrix entries (excluding diagonal)
                # Gather the upper triangular (excluding diagonal) entries
                upper_tri_indices = np.triu_indices(self.n_qubits, k=1)
                correlations = self.correlation_matrix[upper_tri_indices]
                theta = np.mean(correlations) + np.std(correlations)

                # Apply extra CNOT gates for pairs with correlation > theta
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        if self.correlation_matrix[i, j] > theta:
                            qml.CNOT(wires=[i, j])

            # Optional: Calibration or error mitigation steps could be inserted here between layers
