import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ProjectionEnhancedDualSkipAdaptiveFeatureMap(BaseFeatureMap):
    """
    Projection-Enhanced Dual-Skip Adaptive Feature Map.

    This feature map processes the input vector x in several stages:
      1. Projection: The 80-dimensional input x is projected using a fixed PCA-based linear projection
         matrix M, yielding a transformed vector x_proj = M @ x.
      2. Reordering: The projected features are reordered according to a permutation vector that is derived
         from a composite metric (integrating normalized PCA eigenvalues and pairwise correlation strengths).
      3. Modular Assignment: The reordered 80 features are distributed to n_qubits (default 10) using a
         modulo assignment, giving each qubit 8 features.
      4. Adaptive Rotation: For each qubit, the aggregated variance of its assigned features (using precomputed
         feature variances) is computed and partitioned into three intervals. Depending on the interval, a fixed
         rotation sequence is applied:
             - Low variance (aggregated variance <= threshold[0]): (RZ, RY, RX)
             - Moderate variance (aggregated variance <= threshold[1]): (RX, RZ, RY)
             - High variance (aggregated variance > threshold[1]): (RY, RX, RZ)
         Each rotation angle is given by gamma[j, k] * (projected feature value).
      5. Entanglement: Two layers of entanglement are applied:
             - U_chain: A cyclic chain of CZ gates connecting adjacent qubits.
             - U_skip4: A secondary entanglement layer connecting qubits with an offset of 4 (cyclically).

    The overall circuit is defined as:
      |Φ(x)⟩ = U_skip4 U_chain ⨂_{j=0}^{9} [∏_{k=1}^{8} R_{P_j(k)}(γ_{j,k} · (Mx)_{σ(j+10*(k-1))})] |0⟩^(⊗10)
    """

    def __init__(self,
                 n_qubits: int = 10,
                 gamma: np.ndarray = None,
                 M: np.ndarray = None,
                 permutation: np.ndarray = None,
                 feature_variances: np.ndarray = None,
                 variance_thresholds: np.ndarray = None) -> None:
        """
        Initialize the Projection-Enhanced Dual-Skip Adaptive Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10. The input of 80 features must be evenly divided.
            gamma (np.ndarray, optional): A 2D array of shape (n_qubits, group_size) containing fixed scaling factors for
                computing rotation angles. If None, defaults to an array of ones.
            M (np.ndarray, optional): The fixed PCA-based projection matrix of shape (80, 80). If None, defaults to the
                identity matrix.
            permutation (np.ndarray, optional): A 1D array of length 80 representing a permutation of feature indices for
                reordering the projected features. If None, a default interleaved permutation is used.
            feature_variances (np.ndarray, optional): A 1D array of length 80 containing precomputed variances for each
                projected feature. If None, defaults to an array of ones.
            variance_thresholds (np.ndarray, optional): A 1D array of length 2 defining thresholds to partition the
                aggregated variance (per qubit) into three intervals. Defaults to np.array([6.0, 9.0]), where:
                  - aggregated variance <= 6.0 implies low variance,
                  - aggregated variance <= 9.0 implies moderate variance,
                  - aggregated variance > 9.0 implies high variance.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # For 10 qubits, group_size will be 8

        # Set the PCA projection matrix M
        if M is None:
            self.M = np.eye(total_features)
        else:
            if M.shape != (total_features, total_features):
                raise ValueError(f"M must have shape ({total_features}, {total_features}).")
            self.M = M

        # Set the gamma scaling factors
        if gamma is None:
            self.gamma = np.ones((n_qubits, self.group_size))
        else:
            if gamma.shape != (n_qubits, self.group_size):
                raise ValueError(f"gamma must have shape ({n_qubits}, {self.group_size}).")
            self.gamma = gamma

        # Set the permutation vector
        if permutation is None:
            # Create a default interleaved permutation by reshaping and transposing
            self.permutation = np.arange(total_features).reshape(self.group_size, n_qubits).T.flatten()
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"permutation must have length {total_features}.")
            self.permutation = permutation

        # Set precomputed feature variances
        if feature_variances is None:
            self.feature_variances = np.ones(total_features)
        else:
            if feature_variances.shape[0] != total_features:
                raise ValueError(f"feature_variances must have length {total_features}.")
            self.feature_variances = feature_variances

        # Set variance thresholds for aggregated variance partitioning into three intervals
        if variance_thresholds is None:
            self.variance_thresholds = np.array([6.0, 9.0])
        else:
            if variance_thresholds.shape[0] != 2:
                raise ValueError("variance_thresholds must have length 2.")
            self.variance_thresholds = variance_thresholds

        # Define fixed rotation orders for the three variance intervals:
        # Low variance: (RZ, RY, RX)
        # Moderate variance: (RX, RZ, RY)
        # High variance: (RY, RX, RZ)
        self.rotation_orders = {
            'low': [qml.RZ, qml.RY, qml.RX],
            'moderate': [qml.RX, qml.RZ, qml.RY],
            'high': [qml.RY, qml.RX, qml.RZ]
        }

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Projection-Enhanced Dual-Skip Adaptive Feature Map.

        The process is as follows:
          1. Project the input x using M: x_proj = M @ x.
          2. Reorder the projected features and feature variances using the permutation vector.
          3. For each qubit, assign 8 features (via modulo assignment) and compute the aggregated variance.
             Based on this aggregated variance and the specified thresholds, select a fixed rotation sequence:
                 - Aggregated variance <= variance_thresholds[0]: use low variance order (RZ, RY, RX).
                 - Aggregated variance <= variance_thresholds[1]: use moderate variance order (RX, RZ, RY).
                 - Aggregated variance > variance_thresholds[1]: use high variance order (RY, RX, RZ).
          4. For each assigned feature, apply the rotation gate (chosen cyclically from the selected sequence)
             with angle = gamma[j,k] * (projected feature value).
          5. Apply entanglement layers:
                 - U_chain: CZ gates connecting qubit j to (j+1) mod n_qubits.
                 - U_skip4: CZ gates connecting qubit j to (j+4) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Step 1: Projection
        x_proj = np.dot(self.M, x)  # x_proj has shape (80,)

        # Step 2: Reordering of projected features and feature variances
        x_proj_reordered = x_proj[self.permutation]
        variances_reordered = self.feature_variances[self.permutation]

        # Step 3: Determine the rotation order for each qubit based on aggregated variance
        rotation_order_per_qubit = []
        for j in range(self.n_qubits):
            # Indices for features assigned to qubit j (modulo assignment)
            indices = [j + self.n_qubits * k for k in range(self.group_size)]
            agg_variance = np.sum(variances_reordered[indices])
            if agg_variance <= self.variance_thresholds[0]:
                ro = self.rotation_orders['low']
            elif agg_variance <= self.variance_thresholds[1]:
                ro = self.rotation_orders['moderate']
            else:
                ro = self.rotation_orders['high']
            rotation_order_per_qubit.append(ro)

        # Step 4: Apply adaptive rotations on each qubit
        for j in range(self.n_qubits):
            ro = rotation_order_per_qubit[j]
            for k in range(self.group_size):
                idx = j + self.n_qubits * k  # index in the reordered vector
                angle = self.gamma[j, k] * x_proj_reordered[idx]
                # Cycle through the selected rotation order using modulus
                rotation_gate = ro[k % 3]
                rotation_gate(phi=angle, wires=[j])

        # Step 5: Entanglement layers
        # U_chain: Cyclic chain entanglement via CZ gates between adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # U_skip4: CZ gates connecting qubits with an offset of 4 (cyclically)
        for j in range(self.n_qubits):
            skip4_qubit = (j + 4) % self.n_qubits
            qml.CZ(wires=[j, skip4_qubit])
