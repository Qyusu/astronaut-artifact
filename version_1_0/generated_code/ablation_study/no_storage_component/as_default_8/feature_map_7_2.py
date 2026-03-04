import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedCompositeWeightWithTunedNormalizationAndSkip2EntanglementFeatureMap(BaseFeatureMap):
    """
    Optimized Composite Weight with Tuned Normalization and Skip-2 Entanglement Feature Map.

    This feature map directly encodes 80 normalized PCA-reduced features, preserving their discriminative power.
    The features are first reordered using a composite metric that linearly combines normalized PCA eigenvalues with
    pairwise feature correlations. The balance between these factors is controlled by a tunable parameter (alpha),
    and the resulting permutation (σ) ensures that the most informative features are uniformly distributed across
    the qubits via modulo assignment (10 qubits with 8 features each).

    Each qubit applies a uniform rotation sequence: RZ, RX, and RY. For a given feature, the rotation angle is
    computed as follows:
        angle = γ · (1 + β · w) · x
    where x is the normalized input feature, γ is a pre-calibrated scaling factor (specific to each gate and qubit),
    β is a fixed scaling constant, and w is the composite weight derived from the composite metric (normalized to [0,1]).

    The entanglement strategy consists of two layers:
      - U_chain: A cyclic chain of CZ gates connecting adjacent qubits.
      - U_skip2: Additional CZ gates connecting qubits with an offset of 2, capturing mid-range correlations.

    Overall, the circuit prepared is:
      |Φ(x)⟩ = U_skip2 U_chain ( ⨂_{j=0}^{9} ∏_{k=1}^{8} [
                  R_Z(γ^Z_{j,k} (1+β·w_{σ(j+10*(k-1))}) x_{σ(j+10*(k-1))})
                  R_X(γ^X_{j,k} (1+β·w_{σ(j+10*(k-1))}) x_{σ(j+10*(k-1))})
                  R_Y(γ^Y_{j,k} (1+β·w_{σ(j+10*(k-1))}) x_{σ(j+10*(k-1))})
                ] ) |0⟩^(⊗10)
    """

    def __init__(self,
                 n_qubits: int = 10,
                 gamma_z: np.ndarray = None,
                 gamma_x: np.ndarray = None,
                 gamma_y: np.ndarray = None,
                 permutation: np.ndarray = None,
                 w: np.ndarray = None,
                 beta: float = 1.0,
                 alpha: float = 0.5) -> None:
        """
        Initialize the Optimized Composite Weight with Tuned Normalization and Skip-2 Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10. The 80 features must be evenly divisible by n_qubits.
            gamma_z (np.ndarray): A 2D array of shape (n_qubits, group_size) with scaling factors for RZ rotations.
                                  If None, defaults to an array of ones.
            gamma_x (np.ndarray): A 2D array of shape (n_qubits, group_size) with scaling factors for RX rotations.
                                  If None, defaults to an array of ones.
            gamma_y (np.ndarray): A 2D array of shape (n_qubits, group_size) with scaling factors for RY rotations.
                                  If None, defaults to an array of ones.
            permutation (np.ndarray): A 1D array of length 80 representing the feature reordering permutation (σ).
                                      If None, a default interleaved permutation is used.
            w (np.ndarray): A 1D array of length 80 with composite weights (derived from the composite metric) normalized
                            to [0, 1]. If None, defaults to an array with all values equal to 0.5.
            beta (float): Scaling constant applied to the composite weight. Default is 1.0.
            alpha (float): Tunable parameter balancing the PCA eigenvalues and Pearson correlations in the composite metric.
                           (Used offline for permutation computation.) Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # For 10 qubits, group_size is 8

        # Initialize scaling factors for rotations
        if gamma_z is None:
            self.gamma_z = np.ones((n_qubits, self.group_size))
        else:
            if gamma_z.shape != (n_qubits, self.group_size):
                raise ValueError(f"gamma_z must have shape ({n_qubits}, {self.group_size}).")
            self.gamma_z = gamma_z

        if gamma_x is None:
            self.gamma_x = np.ones((n_qubits, self.group_size))
        else:
            if gamma_x.shape != (n_qubits, self.group_size):
                raise ValueError(f"gamma_x must have shape ({n_qubits}, {self.group_size}).")
            self.gamma_x = gamma_x

        if gamma_y is None:
            self.gamma_y = np.ones((n_qubits, self.group_size))
        else:
            if gamma_y.shape != (n_qubits, self.group_size):
                raise ValueError(f"gamma_y must have shape ({n_qubits}, {self.group_size}).")
            self.gamma_y = gamma_y

        # Set the permutation vector for reordering features
        if permutation is None:
            # Default interleaved permutation: reshape range(80) into (group_size, n_qubits), then transpose and flatten
            self.permutation = np.arange(total_features).reshape(self.group_size, n_qubits).T.flatten()
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"permutation must have length {total_features}.")
            self.permutation = permutation

        # Set the composite weights vector
        if w is None:
            self.w = 0.5 * np.ones(total_features)
        else:
            if w.shape[0] != total_features:
                raise ValueError(f"w must have length {total_features}.")
            # Normalize w to [0, 1] using min-max normalization
            w_min, w_max = np.min(w), np.max(w)
            if w_max - w_min > 0:
                self.w = (w - w_min) / (w_max - w_min)
            else:
                self.w = np.zeros_like(w)

        self.beta = beta
        self.alpha = alpha  # Used offline for composite metric computation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Optimized Composite Weight with Tuned Normalization and Skip-2 Entanglement Feature Map.

        The process is as follows:
          1. Reorder the input feature vector x (shape (80,)) using the permutation vector σ.
          2. For each qubit j, assign 8 features via modulo assignment. For each assigned feature (with global index = j + n_qubits * k),
             compute the rotation angle for each gate as:
                 angle = γ^(Gate)_{j,k} * (1 + β * w_feature) * x_feature
             where w_feature is the composite weight corresponding to the feature after reordering.
          3. Apply the rotation gates on each qubit in a fixed sequence: RZ, then RX, then RY.
          4. Apply the entanglement layers:
                 - U_chain: A cyclic chain of CZ gates connecting adjacent qubits.
                 - U_skip2: CZ gates connecting qubits separated by 2 (modulo n_qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Reorder the input features and composite weights using the permutation vector
        x_reordered = x[self.permutation]
        w_reordered = self.w[self.permutation]

        # Apply the uniform rotation sequence on each qubit
        for j in range(self.n_qubits):
            for k in range(self.group_size):
                index = j + self.n_qubits * k
                angle_z = self.gamma_z[j, k] * (1 + self.beta * w_reordered[index]) * x_reordered[index]
                angle_x = self.gamma_x[j, k] * (1 + self.beta * w_reordered[index]) * x_reordered[index]
                angle_y = self.gamma_y[j, k] * (1 + self.beta * w_reordered[index]) * x_reordered[index]
                qml.RZ(phi=angle_z, wires=[j])
                qml.RX(phi=angle_x, wires=[j])
                qml.RY(phi=angle_y, wires=[j])

        # Entanglement layer: U_chain (cyclic chain of CZ gates connecting adjacent qubits)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Entanglement layer: U_skip2 (CZ gates connecting qubits separated by 2)
        for j in range(self.n_qubits):
            skip2_qubit = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, skip2_qubit])
