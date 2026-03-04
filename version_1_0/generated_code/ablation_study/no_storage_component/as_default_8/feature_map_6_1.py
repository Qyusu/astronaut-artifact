import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UnifiedContinuousRotationWithLinearMixingAndSkip3EntanglementFeatureMap(BaseFeatureMap):
    """
    Unified Continuous Rotation with Linear Mixing and Skip-3 Entanglement Feature Map.

    This feature map performs the following steps:
      1. Linear Mixing: The 80-dimensional normalized input vector x is first mixed using a fixed linear
         mixing layer implemented via an offline-computed PCA loading matrix L. This operation decorrelates
         the input data and enhances its discriminative properties, yielding x_mixed = L @ x.
      2. Reordering: The mixed feature vector is then reordered based on a composite metric that linearly
         combines the normalized PCA eigenvalues with pairwise Pearson correlation coefficients. The balance
         between these two components is controlled by the tunable parameter α. The resulting permutation, σ,
         ensures that the statistically significant features are uniformly distributed.
      3. Modular Assignment: The reordered 80 features are distributed among n_qubits (default 10) via modulo
         assignment, allocating group_size = 8 features per qubit.
      4. Continuous Adaptive Rotation: For each qubit j, the aggregated variance V_j of its assigned features (from
         precomputed feature variances) is calculated. This aggregated variance is mapped through a linear scaling
         function f(V_j) = a * V_j + b, where a and b are fixed parameters. For each assigned feature k on qubit j,
         three rotations are applied sequentially in the order RZ, RX, and RY. The rotation angle for each gate is
         determined as follows:
             angle = (a * V_j + b) * γ^(Gate)_{j,k} * (x_mixed)_{σ(j + n_qubits * k)}
         where γ^(Gate)_{j,k} is a predetermined scaling factor for the corresponding rotation gate.
      5. Entanglement: Two entanglement layers finish the circuit:
             - U_chain: A cyclic chain of CZ gates connecting adjacent qubits.
             - U_skip3: Skip-3 connections via CZ gates linking qubits separated by 3 positions (modulo n_qubits).

    Overall, the quantum state is prepared as:
      |Φ(x)⟩ = U_skip3 U_chain ⨂_{j=0}^{n_qubits-1} \prod_{k=1}^{group_size} [
                 R_Z((aV_j+b)·γ^Z_{j,k}·(Lx)_{σ(j+n_qubits*(k-1))})
                 R_X((aV_j+b)·γ^X_{j,k}·(Lx)_{σ(j+n_qubits*(k-1))})
                 R_Y((aV_j+b)·γ^Y_{j,k}·(Lx)_{σ(j+n_qubits*(k-1))})
               ] |0⟩^(⊗n_qubits)
    """

    def __init__(self, 
                 n_qubits: int = 10,
                 gamma_z: np.ndarray = None, 
                 gamma_x: np.ndarray = None, 
                 gamma_y: np.ndarray = None, 
                 L: np.ndarray = None, 
                 permutation: np.ndarray = None, 
                 feature_variances: np.ndarray = None, 
                 a: float = 1.0, 
                 b: float = 0.0, 
                 alpha: float = 0.5) -> None:
        """
        Initialize the Unified Continuous Rotation with Linear Mixing and Skip-3 Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10. The 80 input features must be evenly divisible by n_qubits.
            gamma_z (np.ndarray, optional): A 2D array of shape (n_qubits, group_size) with fixed scaling factors for RZ rotations.
                If None, defaults to an array of ones.
            gamma_x (np.ndarray, optional): A 2D array of shape (n_qubits, group_size) with fixed scaling factors for RX rotations.
                If None, defaults to an array of ones.
            gamma_y (np.ndarray, optional): A 2D array of shape (n_qubits, group_size) with fixed scaling factors for RY rotations.
                If None, defaults to an array of ones.
            L (np.ndarray, optional): The fixed linear mixing (PCA loading) matrix of shape (80, 80). Defaults to the identity matrix.
            permutation (np.ndarray, optional): A 1D array of length 80 representing the feature reordering permutation σ.
                If None, a default interleaved permutation is used.
            feature_variances (np.ndarray, optional): A 1D array of length 80 with precomputed variances for each mixed feature.
                If None, defaults to an array of ones.
            a (float, optional): Slope parameter for the continuous linear scaling function f(V_j) = aV_j + b. Default is 1.0.
            b (float, optional): Intercept parameter for the scaling function. Default is 0.0.
            alpha (float, optional): Tunable parameter balancing PCA eigenvalues and Pearson correlations in the composite metric.
                Default is 0.5. (Note: This parameter affects the permutation computation which is assumed to be done offline.)
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # For 10 qubits, group_size is 8

        # Set fixed scaling factors for rotations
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

        # Set the fixed linear mixing (PCA loading) matrix L
        if L is None:
            self.L = np.eye(total_features)
        else:
            if L.shape != (total_features, total_features):
                raise ValueError(f"L must have shape ({total_features}, {total_features}).")
            self.L = L

        # Set the permutation vector for reordering mixed features
        if permutation is None:
            # Default interleaved permutation: reshape [0, 1, ..., 79] into (group_size, n_qubits), transpose, then flatten
            self.permutation = np.arange(total_features).reshape(self.group_size, n_qubits).T.flatten()
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"permutation must have length {total_features}.")
            self.permutation = permutation

        # Set the precomputed feature variances
        if feature_variances is None:
            self.feature_variances = np.ones(total_features)
        else:
            if feature_variances.shape[0] != total_features:
                raise ValueError(f"feature_variances must have length {total_features}.")
            self.feature_variances = feature_variances

        # Parameters for linear scaling function f(V_j) = a * V_j + b
        self.a = a
        self.b = b

        # Tunable parameter for the composite metric (used offline)
        self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Unified Continuous Rotation with Linear Mixing and Skip-3 Entanglement Feature Map.

        The procedure is as follows:
          1. Apply the fixed linear mixing: x_mixed = L @ x.
          2. Reorder the mixed features and their variances using the permutation vector σ.
          3. For each qubit j, assign 8 features via modulo assignment and compute the aggregated variance V_j
             from the reordered feature variances. Map V_j through the linear function f(V_j) = aV_j + b.
          4. For each assigned feature k on qubit j (with index = j + n_qubits * k), apply a fixed sequence of
             rotations in the order RZ, RX, and RY, with rotation angles computed as:
                 angle = (aV_j + b) * γ^(Gate)_{j,k} * (x_mixed)_{σ(j + n_qubits * k)}
          5. Apply two entanglement layers:
                 - U_chain: A cyclic chain of CZ gates coupling adjacent qubits.
                 - U_skip3: CZ gates connecting qubit j with (j+3) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Step 1: Linear mixing
        x_mixed = np.dot(self.L, x)  # x_mixed has shape (80,)

        # Step 2: Reorder the mixed features and feature variances
        x_mixed_reordered = x_mixed[self.permutation]
        variances_reordered = self.feature_variances[self.permutation]

        # Step 3: For each qubit, compute aggregated variance and corresponding scaling factor
        for j in range(self.n_qubits):
            # Determine the indices for features assigned to qubit j via modulo assignment
            indices = [j + self.n_qubits * k for k in range(self.group_size)]
            V_j = np.sum(variances_reordered[indices])
            scaling_factor = self.a * V_j + self.b

            # Step 4: For each assigned feature, apply the fixed sequence of rotations: RZ, then RX, then RY
            for k in range(self.group_size):
                idx = j + self.n_qubits * k
                # Compute rotation angles for each gate using the corresponding gamma scaling factors
                angle_z = scaling_factor * self.gamma_z[j, k] * x_mixed_reordered[idx]
                angle_x = scaling_factor * self.gamma_x[j, k] * x_mixed_reordered[idx]
                angle_y = scaling_factor * self.gamma_y[j, k] * x_mixed_reordered[idx]
                qml.RZ(phi=angle_z, wires=[j])
                qml.RX(phi=angle_x, wires=[j])
                qml.RY(phi=angle_y, wires=[j])

        # Step 5: Entanglement layers
        # U_chain: Cyclic chain of CZ gates connecting adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # U_skip3: CZ gates connecting qubit j with qubit (j+3) mod n_qubits
        for j in range(self.n_qubits):
            skip3_qubit = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3_qubit])
