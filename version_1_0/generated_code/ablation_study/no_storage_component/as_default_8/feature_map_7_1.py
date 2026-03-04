import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedHybridRotationWithSkip2AndSkip3EntanglementFeatureMap(BaseFeatureMap):
    """
    Enhanced Hybrid Rotation with Skip-2 and Skip-3 Entanglement Feature Map.

    This feature map directly encodes 80 normalized PCA-reduced features. The encoding process follows these steps:
      1. Reordering: The input features are reordered using a composite metric that linearly combines normalized PCA
         eigenvalues with pairwise feature correlations. A tunable parameter (alpha) balances these contributions.
         The resulting permutation (σ) rearranges the features so that when assigned via a modulo scheme, each qubit
         (default 10 qubits) receives a statistically balanced subset of 8 features.
      2. Aggregated Variance: For each qubit j, an aggregated variance V_j is computed from its assigned features using
         precomputed feature variances. This value is used to continuously scale the rotation angles.
      3. Continuous Hybrid Rotation: For each qubit j and for each assigned feature (indexed by k with global index
         σ(j + n_qubits*(k)) where n_qubits=10), a fixed rotation sequence of RZ, RX, and RY is applied. The rotation
         angle for each gate is computed as:
             angle = γ^(Gate)_{j,k} * (1 + β * w_{σ(j+n_qubits*k)}) * (1 + δ * V_j) * x_{σ(j+n_qubits*k)}
         where x is the normalized input feature, γ^(Gate)_{j,k} is a pre-calibrated scaling factor for each gate,
         w is a composite weight (derived from the composite metric and normalized to [0,1]), β and δ are fixed scaling
         constants, and V_j is the aggregated variance for qubit j.
      4. Entanglement: The circuit concludes with three entanglement layers:
             - U_chain: A cyclic chain of CZ gates connecting adjacent qubits.
             - U_skip2: CZ gates connecting qubits with an offset of 2 modulo the qubit count.
             - U_skip3: CZ gates connecting qubits with an offset of 3 modulo the qubit count.

    The overall circuit is given by:
      |Φ(x)⟩ = U_skip3 U_skip2 U_chain ⨂_{j=0}^{9} ∏_{k=1}^{8} [
                  R_Z(γ^Z_{j,k} (1+β·w_{σ(j+10·(k-1))}) (1+δ·V_j) x_{σ(j+10·(k-1))})
                  R_X(γ^X_{j,k} (1+β·w_{σ(j+10·(k-1))}) (1+δ·V_j) x_{σ(j+10·(k-1))})
                  R_Y(γ^Y_{j,k} (1+β·w_{σ(j+10·(k-1))}) (1+δ·V_j) x_{σ(j+10·(k-1))})
                ] |0⟩^(⊗10)

    Note: Here, the permutation σ reorders the input features based on the composite metric.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 gamma_z: np.ndarray = None,
                 gamma_x: np.ndarray = None,
                 gamma_y: np.ndarray = None,
                 permutation: np.ndarray = None,
                 w: np.ndarray = None,
                 feature_variances: np.ndarray = None,
                 beta: float = 1.0,
                 delta: float = 1.0,
                 alpha: float = 0.5) -> None:
        """
        Initialize the Enhanced Hybrid Rotation with Skip-2 and Skip-3 Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10. The 80 input features must be evenly divisible
                by n_qubits.
            gamma_z (np.ndarray, optional): A 2D numpy array of shape (n_qubits, group_size) containing fixed scaling
                factors for RZ rotations. If None, defaults to an array of ones.
            gamma_x (np.ndarray, optional): A 2D numpy array of shape (n_qubits, group_size) containing fixed scaling
                factors for RX rotations. If None, defaults to an array of ones.
            gamma_y (np.ndarray, optional): A 2D numpy array of shape (n_qubits, group_size) containing fixed scaling
                factors for RY rotations. If None, defaults to an array of ones.
            permutation (np.ndarray, optional): A 1D numpy array of length 80 that reorders the feature indices based on a
                composite metric. If None, a default interleaved permutation is used.
            w (np.ndarray, optional): A 1D numpy array of length 80 with composite weights for each feature (normalized
                to [0,1]). If None, defaults to an array with all values equal to 0.5.
            feature_variances (np.ndarray, optional): A 1D numpy array of length 80 containing precomputed variances for
                each feature. If None, defaults to an array of ones.
            beta (float, optional): Scaling constant applied to the composite weight. Default is 1.0.
            delta (float, optional): Scaling constant applied to the aggregated variance. Default is 1.0.
            alpha (float, optional): Tunable parameter balancing the PCA eigenvalues and Pearson correlations in the
                composite metric (used offline). Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # For 10 qubits, group_size is 8

        # Initialize rotation scaling factors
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

        # Set permutation vector for reordering features
        if permutation is None:
            # Default interleaved permutation: reshape range(80) into (group_size, n_qubits), transpose and flatten
            self.permutation = np.arange(total_features).reshape(self.group_size, n_qubits).T.flatten()
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"permutation must have length {total_features}.")
            self.permutation = permutation

        # Set composite weights vector w
        if w is None:
            self.w = 0.5 * np.ones(total_features)
        else:
            if w.shape[0] != total_features:
                raise ValueError(f"w must have length {total_features}.")
            # Normalize w to [0,1] using min-max normalization
            w_min, w_max = np.min(w), np.max(w)
            if w_max - w_min > 0:
                self.w = (w - w_min) / (w_max - w_min)
            else:
                self.w = np.zeros_like(w)

        # Set precomputed feature variances
        if feature_variances is None:
            self.feature_variances = np.ones(total_features)
        else:
            if feature_variances.shape[0] != total_features:
                raise ValueError(f"feature_variances must have length {total_features}.")
            self.feature_variances = feature_variances

        self.beta = beta
        self.delta = delta
        self.alpha = alpha  # used offline for computing the composite metric

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Enhanced Hybrid Rotation with Skip-2 and Skip-3 Entanglement Feature Map.

        Procedure:
          1. Reorder the input feature vector x (shape (80,)) using the permutation vector.
          2. For each qubit j, assign 8 features via modulo assignment. Compute the aggregated variance V_j from the
             reordered feature variances for the assigned features.
          3. For each assigned feature (indexed by k) on qubit j (global index = j + n_qubits*k), compute the rotation
             angles for RZ, RX, and RY as:
                 angle = γ^(Gate)_{j,k} * (1 + β * w_feature) * (1 + δ * V_j) * x_feature
             where w_feature is the composite weight for the feature and x_feature is the reordered input value.
          4. Apply the fixed rotation sequence: RZ, then RX, then RY on qubit j for the assigned feature.
          5. Apply entanglement layers:
                 - U_chain: CZ gates connecting adjacent qubits (j and (j+1) mod n_qubits).
                 - U_skip2: CZ gates connecting qubits separated by 2 (j and (j+2) mod n_qubits).
                 - U_skip3: CZ gates connecting qubits separated by 3 (j and (j+3) mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Reorder input features and composite weights and feature variances
        x_reordered = x[self.permutation]
        w_reordered = self.w[self.permutation]
        variances_reordered = self.feature_variances[self.permutation]

        # For each qubit, compute aggregated variance and apply rotations
        for j in range(self.n_qubits):
            # Indices for features assigned to qubit j (modulo assignment)
            indices = [j + self.n_qubits * k for k in range(self.group_size)]
            V_j = np.sum(variances_reordered[indices])
            for k in range(self.group_size):
                idx = j + self.n_qubits * k
                modifier = (1 + self.beta * w_reordered[idx]) * (1 + self.delta * V_j)
                # Compute rotation angles for each gate
                angle_z = self.gamma_z[j, k] * modifier * x_reordered[idx]
                angle_x = self.gamma_x[j, k] * modifier * x_reordered[idx]
                angle_y = self.gamma_y[j, k] * modifier * x_reordered[idx]
                qml.RZ(phi=angle_z, wires=[j])
                qml.RX(phi=angle_x, wires=[j])
                qml.RY(phi=angle_y, wires=[j])

        # Entanglement layers
        # U_chain: Cyclic chain of CZ gates connecting adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # U_skip2: CZ gates connecting qubits separated by 2
        for j in range(self.n_qubits):
            skip2_qubit = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, skip2_qubit])

        # U_skip3: CZ gates connecting qubits separated by 3
        for j in range(self.n_qubits):
            skip3_qubit = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3_qubit])
