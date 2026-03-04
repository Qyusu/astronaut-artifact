import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveRotationWithEnhancedOrderAndSkip3EntanglementFeatureMap(BaseFeatureMap):
    """
    Adaptive Rotation with Enhanced Order and Skip-3 Entanglement Feature Map.

    This feature map first applies a preliminary normalization to the 80-dimensional input features to ensure
    zero mean and unit variance. If precomputed feature means and standard deviations are provided, they are used;
    otherwise a global normalization is applied.

    The normalized features are then reordered according to a permutation vector that is designed using a composite
    metric (combining PCA eigenvalue magnitudes with pairwise correlation information) to spread the most significant
    features uniformly. The reordered features are allocated to qubits via a modulo-based assignment so that each of the
    10 qubits receives 8 distinct features.

    An adaptive rotation strategy is employed: based on the aggregated variance of the normalized features assigned to each
    qubit (computed offline and supplied via the 'high_variance' flag), one of two fixed rotation orders is used:
      - For high-variance qubits, the rotation sequence (R_Y, R_Z, R_X) is applied.
      - For low-variance qubits, the rotation sequence (R_Z, R_X, R_Y) is applied.
    The rotation angles are computed as a fixed linear function of the normalized features using scaling factors (gamma).

    Finally, the circuit entangles the qubits using a primary cyclic chain of CZ gates connecting adjacent qubits (U_chain)
    along with additional skip-3 CZ gates (U_skip3) that connect qubits separated by three positions modulo the qubit count.

    The overall quantum state is given by:
      |Φ(x)⟩ = U_skip3 U_chain ⨂₍ⱼ₌₀₎⁹ [∏₍ₖ₌₁₎⁸ R_{Pⱼ(k)} (γ₍ⱼ,ₖ₎ · x̃₍σ(j+10·(k-1))₎)] |0⟩^(⊗10),
    where x̃ denotes the normalized input.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 gamma: np.ndarray = None,
                 permutation: np.ndarray = None,
                 feature_means: np.ndarray = None,
                 feature_stds: np.ndarray = None,
                 high_variance: np.ndarray = None) -> None:
        """
        Initialize the Adaptive Rotation with Enhanced Order and Skip-3 Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10. Must evenly divide 80 features.
            gamma (np.ndarray, optional): A 2D array of shape (n_qubits, group_size) containing the scaling factors for
                the rotation angles. If None, defaults to an array of ones.
            permutation (np.ndarray, optional): A 1D array of length 80 representing a permutation of feature indices
                used to reorder the input features based on a composite metric. If None, a default interleaved
                permutation is used.
            feature_means (np.ndarray, optional): Precomputed means for each of the 80 features. If provided, these are used
                for normalization.
            feature_stds (np.ndarray, optional): Precomputed standard deviations for each of the 80 features. If provided,
                these are used for normalization.
            high_variance (np.ndarray, optional): A boolean array of length n_qubits indicating the aggregated variance profile
                of the features assigned to each qubit. For a given qubit j, if high_variance[j] is True, the rotation
                sequence (R_Y, R_Z, R_X) is used; otherwise, (R_Z, R_X, R_Y) is applied. Defaults to all True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # This will be 8 for a 10-qubit system

        # Initialize the scaling factors for rotations
        if gamma is None:
            self.gamma = np.ones((self.n_qubits, self.group_size))
        else:
            if gamma.shape != (self.n_qubits, self.group_size):
                raise ValueError(f"gamma must have shape ({self.n_qubits}, {self.group_size}).")
            self.gamma = gamma

        # Initialize the permutation vector for reordering features
        if permutation is None:
            # Default: interleaved permutation; reshape [0,...,79] into (group_size, n_qubits) then transpose & flatten
            self.permutation = np.arange(total_features).reshape(self.group_size, self.n_qubits).T.flatten()
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"permutation must have length {total_features}.")
            self.permutation = permutation

        # Store feature-wise normalization parameters
        self.feature_means = feature_means
        self.feature_stds = feature_stds

        # Initialize adaptive rotation order flags
        if high_variance is None:
            # Default: consider all qubits as high-variance
            self.high_variance = np.full((self.n_qubits,), True)
        else:
            if len(high_variance) != self.n_qubits:
                raise ValueError(f"high_variance must have length {self.n_qubits}.")
            self.high_variance = np.array(high_variance, dtype=bool)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Adaptive Rotation with Enhanced Order and Skip-3 Entanglement Feature Map.

        The 80-dimensional input vector x is first normalized. If precomputed feature means and standard deviations
        are provided, they are used; otherwise, global normalization is applied. The normalized features are then
        reordered according to a permutation vector. Each qubit j is assigned 8 features in an interleaved manner
        and undergoes an adaptive rotation sequence determined by its high_variance flag:
          - If high_variance[j] is True, the rotations follow (R_Y, R_Z, R_X) cyclically.
          - Otherwise, they follow (R_Z, R_X, R_Y) cyclically.
        The rotation angle for each feature is computed as gamma[j, k] * normalized_feature.

        Finally, entanglement is added via a cyclic chain of CZ gates linking adjacent qubits and additional CZ gates
        that connect qubits separated by three positions (modulo n_qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Normalize the input features
        if self.feature_means is not None and self.feature_stds is not None:
            x_normalized = (x - self.feature_means) / (self.feature_stds + 1e-8)
        else:
            # Global normalization if per-feature stats are not provided
            x_normalized = (x - np.mean(x)) / (np.std(x) + 1e-8)

        # Reorder features using the permutation vector
        x_normalized = x_normalized[self.permutation]

        # Apply adaptive rotations on each qubit
        for j in range(self.n_qubits):
            # Select rotation order based on the high_variance flag for qubit j
            if self.high_variance[j]:
                # High variance: use rotation order R_Y, R_Z, R_X
                rotation_order = [qml.RY, qml.RZ, qml.RX]
            else:
                # Low variance: use rotation order R_Z, R_X, R_Y
                rotation_order = [qml.RZ, qml.RX, qml.RY]
            
            for k in range(self.group_size):
                feature_index = j + self.n_qubits * k
                angle = self.gamma[j, k] * x_normalized[feature_index]
                # Select rotation gate cyclically from the chosen order
                rotation_gate = rotation_order[k % 3]
                rotation_gate(phi=angle, wires=[j])

        # Entanglement stage
        # Primary cyclic chain entanglement: CZ gates between adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Skip-3 entanglement: CZ gates between qubits separated by 3 positions (modulo n_qubits)
        for j in range(self.n_qubits):
            skip3_qubit = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3_qubit])
