import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiIntervalAdaptiveRotationWithEnhancedSkip4EntanglementFeatureMap(BaseFeatureMap):
    """
    Multi-Interval Adaptive Rotation with Enhanced Skip-4 Entanglement Feature Map.

    This feature map performs the following steps:
      1. Projection: The 80-dimensional input vector x is projected using a fixed PCA loading matrix M
         (i.e., x_proj = M x). By default, M is set to the 80x80 identity matrix.
      2. Reordering: The projected features are reordered according to a permutation vector that can be
         computed offline using a composite metric which balances normalized PCA eigenvalues and
         normalized absolute pairwise correlations. This ensures that high-variance and complementary
         features are evenly prioritized. By default, an interleaved permutation is used.
      3. Modulo Assignment: The reordered feature vector is partitioned via modulo assignment to allocate
         8 features per qubit in a 10-qubit system.
      4. Adaptive Rotation: For each qubit, the aggregated variance (the sum of precomputed variances of
         its assigned features) is computed. This aggregated variance is segmented into four fixed intervals
         (defined by three thresholds). Depending on the interval, a corresponding fixed rotation sequence
         (a permutation of RX, RY, and RZ) is applied. For each feature assigned to a qubit, the rotation
         angle is computed as the product of a fixed scaling factor (gamma) and the corresponding projected
         feature value. The rotation gate for each feature is chosen cyclically from the fixed sequence.
      5. Entanglement: A layered entanglement structure is applied after the local rotations:
           - U_chain: A cyclic chain of CZ gates connecting adjacent qubits.
           - U_skip3: CZ gates connecting qubits separated by 3 positions modulo the qubit count.
           - U_skip4: CZ gates connecting qubits separated by 4 positions modulo the qubit count.

    The overall circuit is given by:
      |Φ(x)⟩ = U_skip4 U_skip3 U_chain  ⨂_{j=0}^{9} [ ∏_{k=1}^{8} R_{P_j(k)}(γ_{j,k} · (Mx)_{σ(j+10*(k-1))}) ] |0⟩^(⊗10)
    where σ(·) denotes the reordering defined by the permutation vector.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 gamma: np.ndarray = None,
                 M: np.ndarray = None,
                 permutation: np.ndarray = None,
                 feature_variances: np.ndarray = None,
                 variance_thresholds: np.ndarray = None) -> None:
        """
        Initialize the Multi-Interval Adaptive Rotation with Enhanced Skip-4 Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10. It is assumed that 80 features are provided
                and must be evenly divisible by n_qubits.
            gamma (np.ndarray, optional): A 2D numpy array of shape (n_qubits, group_size) containing fixed scaling
                factors for computing rotation angles. If None, defaults to an array of ones.
            M (np.ndarray, optional): The fixed PCA loading matrix used for projection. Expected shape is (80, 80).
                If None, defaults to the identity matrix.
            permutation (np.ndarray, optional): A 1D numpy array of length 80 representing a permutation of feature
                indices used to reorder the projected features. If None, a default interleaved permutation is used.
            feature_variances (np.ndarray, optional): A 1D numpy array of length 80 containing precomputed variance
                measures for each projected feature. These are used to compute the aggregated variance for each qubit.
                If None, defaults to an array of ones.
            variance_thresholds (np.ndarray, optional): A 1D numpy array of length 3 defining thresholds to segment the
                aggregated variance (per qubit) into 4 intervals. Default is np.array([7.0, 8.0, 9.0]).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # For 10 qubits, group_size will be 8

        # Set PCA loading matrix M (projection matrix)
        if M is None:
            self.M = np.eye(total_features)
        else:
            if M.shape != (total_features, total_features):
                raise ValueError(f"M must have shape ({total_features}, {total_features}).")
            self.M = M

        # Set gamma scaling factors: shape (n_qubits, group_size)
        if gamma is None:
            self.gamma = np.ones((n_qubits, self.group_size))
        else:
            if gamma.shape != (n_qubits, self.group_size):
                raise ValueError(f"gamma must have shape ({n_qubits}, {self.group_size}).")
            self.gamma = gamma

        # Set permutation vector for reordering projected features
        if permutation is None:
            # Default: interleaved permutation
            self.permutation = np.arange(total_features).reshape(self.group_size, n_qubits).T.flatten()
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"permutation must have length {total_features}.")
            self.permutation = permutation

        # Set feature variances (precomputed for each projected feature)
        if feature_variances is None:
            self.feature_variances = np.ones(total_features)
        else:
            if feature_variances.shape[0] != total_features:
                raise ValueError(f"feature_variances must have length {total_features}.")
            self.feature_variances = feature_variances

        # Set variance thresholds for aggregated variance segmentation (4 intervals require 3 thresholds)
        if variance_thresholds is None:
            self.variance_thresholds = np.array([7.0, 8.0, 9.0])
        else:
            if variance_thresholds.shape[0] != 3:
                raise ValueError("variance_thresholds must have length 3.")
            self.variance_thresholds = variance_thresholds

        # Define fixed rotation orders for the 4 intervals (each is a permutation of RX, RY, and RZ)
        self.rotation_orders = {
            1: [qml.RX, qml.RY, qml.RZ],
            2: [qml.RY, qml.RZ, qml.RX],
            3: [qml.RZ, qml.RX, qml.RY],
            4: [qml.RZ, qml.RY, qml.RX]
        }

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Multi-Interval Adaptive Rotation with Enhanced Skip-4 Entanglement Feature Map.

        The input vector x (of shape (80,)) is first projected using the loading matrix M, then reordered using the
        permutation vector. For each qubit, the aggregated variance of its assigned features is computed (using the
        precomputed feature variances), and based on fixed threshold intervals, a corresponding fixed rotation order
        is selected. For each feature assigned to a qubit, a rotation is applied using a rotation gate chosen cyclically
        from the selected order, with the rotation angle computed as gamma[j, k] multiplied by the projected feature value.

        Finally, entanglement layers are applied:
          - A cyclic chain of CZ gates (U_chain) between adjacent qubits.
          - A skip-3 entanglement layer (U_skip3) connecting qubits separated by 3 positions.
          - A skip-4 entanglement layer (U_skip4) connecting qubits separated by 4 positions.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Step 1: Project the input using the loading matrix M
        x_proj = np.dot(self.M, x)  # shape (80,)

        # Step 2: Reorder projected features using the permutation vector
        x_proj_reordered = x_proj[self.permutation]
        variances_reordered = self.feature_variances[self.permutation]

        # Step 3: Determine the rotation order for each qubit based on aggregated variance
        rotation_order_per_qubit = []
        for j in range(self.n_qubits):
            # Indices for features assigned to qubit j via modulo assignment
            indices = [j + self.n_qubits * k for k in range(self.group_size)]
            agg_variance = np.sum(variances_reordered[indices])
            if agg_variance <= self.variance_thresholds[0]:
                ro = self.rotation_orders[1]
            elif agg_variance <= self.variance_thresholds[1]:
                ro = self.rotation_orders[2]
            elif agg_variance <= self.variance_thresholds[2]:
                ro = self.rotation_orders[3]
            else:
                ro = self.rotation_orders[4]
            rotation_order_per_qubit.append(ro)

        # Step 4: Apply adaptive rotations on each qubit
        for j in range(self.n_qubits):
            ro = rotation_order_per_qubit[j]
            for k in range(self.group_size):
                index = j + self.n_qubits * k
                angle = self.gamma[j, k] * x_proj_reordered[index]
                # Choose the rotation gate cyclically from the selected order
                rotation_gate = ro[k % 3]
                rotation_gate(phi=angle, wires=[j])

        # Step 5: Apply entanglement layers
        # U_chain: Cyclic chain via CZ gates between adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # U_skip3: CZ gates connecting qubits separated by 3 positions
        for j in range(self.n_qubits):
            skip3_qubit = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3_qubit])

        # U_skip4: CZ gates connecting qubits separated by 4 positions
        for j in range(self.n_qubits):
            skip4_qubit = (j + 4) % self.n_qubits
            qml.CZ(wires=[j, skip4_qubit])
