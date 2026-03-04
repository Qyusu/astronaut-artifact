import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BinaryAdaptiveRotationWithSkip3EntanglementFeatureMap(BaseFeatureMap):
    """
    Binary Adaptive Rotation with Skip-3 Entanglement Feature Map.

    This feature map implements a non-trainable, linear embedding of 80 normalized PCA-reduced features.
    The processing steps are as follows:
      1. Projection: The input vector x (of shape (80,)) is first projected using a fixed PCA-based linear
         projection matrix M, yielding x_proj = M @ x.
      2. Reordering: The projected features are reordered based on a composite metric (which fuses fixed,
         normalized PCA eigenvalues with pairwise correlation data) via a permutation vector. A default interleaved
         permutation is used if none is provided.
      3. Modular Assignment: The reordered features are assigned to qubits using a modulo scheme so that each of
         the n_qubits (default 10) receives group_size = 8 features.
      4. Binary Adaptive Rotation: For each qubit, the aggregated variance of its assigned features is computed
         using precomputed feature variances (provided as a 1D array of length 80, defaulting to ones). This
         aggregated variance is compared with a fixed threshold (variance_threshold). If the aggregated variance is
         less than or equal to the threshold, one fixed rotation sequence is applied; otherwise, an alternate
         sequence is used. The two predetermined rotation orders are defined as:
             - Low aggregated variance: [RZ, RY, RX]
             - High aggregated variance: [RX, RY, RZ]
         For each qubit, the chosen rotation order is cycled through for its 8 features, with each rotation angle
         computed as gamma[j,k] * (x_proj)_{reordered}[index].
      5. Entanglement: Two entanglement layers are then applied:
             - U_chain: A cyclic chain of CZ gates connecting adjacent qubits
             - U_skip3: A skip entanglement layer connecting qubits with an offset of 3 (modulo n_qubits)

    Overall, the circuit is given by:
      |Φ(x)⟩ = U_skip3 U_chain (⊗_{j=0}^{9} ∏_{k=1}^{8} R_{P^(b)_j}(γ_{j,k} * (Mx)_{σ(j+10*(k-1))})) |0⟩^(⊗10)
    """

    def __init__(self,
                 n_qubits: int = 10,
                 gamma: np.ndarray = None,
                 M: np.ndarray = None,
                 permutation: np.ndarray = None,
                 feature_variances: np.ndarray = None,
                 variance_threshold: float = 8.0) -> None:
        """
        Initialize the Binary Adaptive Rotation with Skip-3 Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10. The 80 features must be evenly divisible by n_qubits.
            gamma (np.ndarray, optional): A 2D numpy array of shape (n_qubits, group_size) containing fixed scaling factors
                for computing rotation angles. If None, defaults to an array of ones.
            M (np.ndarray, optional): The fixed PCA-based projection matrix of shape (80, 80). If None, defaults to the identity matrix.
            permutation (np.ndarray, optional): A 1D numpy array of length 80 representing a permutation of feature indices for reordering.
                If None, a default interleaved permutation is used.
            feature_variances (np.ndarray, optional): A 1D numpy array of length 80 containing precomputed variances for each projected feature.
                If None, defaults to an array of ones.
            variance_threshold (float, optional): The threshold for the aggregated variance (per qubit) to decide between two rotation orders.
                Defaults to 8.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # For 10 qubits, group_size is 8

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

        # Set the permutation vector for reordering projected features
        if permutation is None:
            # Default interleaved permutation: reshape [0, 1, ..., 79] into (group_size, n_qubits), transpose, then flatten
            self.permutation = np.arange(total_features).reshape(self.group_size, n_qubits).T.flatten()
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"permutation must have length {total_features}.")
            self.permutation = permutation

        # Set the feature variances
        if feature_variances is None:
            self.feature_variances = np.ones(total_features)
        else:
            if feature_variances.shape[0] != total_features:
                raise ValueError(f"feature_variances must have length {total_features}.")
            self.feature_variances = feature_variances

        self.variance_threshold = variance_threshold

        # Define the two predetermined rotation orders
        # For qubits with aggregated variance <= variance_threshold (low): use [RZ, RY, RX]
        self.rotation_order_low = [qml.RZ, qml.RY, qml.RX]
        # For qubits with aggregated variance > variance_threshold (high): use [RX, RY, RZ]
        self.rotation_order_high = [qml.RX, qml.RY, qml.RZ]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Binary Adaptive Rotation with Skip-3 Entanglement Feature Map.

        The steps are:
          1. Project the input x using M to obtain x_proj.
          2. Reorder the projected features (and feature variances) using the permutation vector.
          3. For each qubit, assign 8 features via modulo assignment and compute the aggregated variance
             from the reordered feature variances. Based on whether the aggregated variance is below or above
             the variance_threshold, select the respective rotation order.
          4. Apply the rotation gate (chosen cyclically from the selected order) on each qubit with angle =
             gamma[j, k] * (projected feature value).
          5. Apply entanglement layers:
                - U_chain: CZ gates connecting qubit j and (j+1) mod n_qubits.
                - U_skip3: CZ gates connecting qubit j and (j+3) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Step 1: Projection
        x_proj = np.dot(self.M, x)  # Shape: (80,)

        # Step 2: Reordering
        x_proj_reordered = x_proj[self.permutation]
        variances_reordered = self.feature_variances[self.permutation]

        # Step 3: Adaptive Rotation based on aggregated variance per qubit
        for j in range(self.n_qubits):
            # Determine indices for qubit j via modulo assignment
            indices = [j + self.n_qubits * k for k in range(self.group_size)]
            agg_variance = np.sum(variances_reordered[indices])
            
            # Select rotation order based on binary thresholding
            if agg_variance <= self.variance_threshold:
                rotation_order = self.rotation_order_low
            else:
                rotation_order = self.rotation_order_high
            
            # Apply rotations for each of the 8 features assigned to qubit j
            for k in range(self.group_size):
                idx = j + self.n_qubits * k  # Index into the reordered vector
                angle = self.gamma[j, k] * x_proj_reordered[idx]
                # Cycle through the chosen rotation order
                gate = rotation_order[k % len(rotation_order)]
                gate(phi=angle, wires=[j])

        # Step 4: Entanglement Layers
        # U_chain: Cyclic chain of CZ gates between adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # U_skip3: Skip-3 entanglement: CZ gates connecting qubit j with (j+3) mod n_qubits
        for j in range(self.n_qubits):
            skip3_qubit = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3_qubit])
