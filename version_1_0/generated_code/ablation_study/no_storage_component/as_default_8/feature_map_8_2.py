import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ModuloBasedCenteredRotationWithCombinedSkip2AndSkip3EntanglementFeatureMap(BaseFeatureMap):
    """
    Modulo-Based Centered Rotation with Combined Skip-2 and Skip-3 Entanglement Feature Map.

    This feature map directly encodes 80 normalized PCA-reduced features without an additional projection step.
    The features are first reordered using a composite metric that combines normalized PCA eigenvalues with
    pairwise correlations. The resulting permutation, computed offline (or defaulted to an interleaved ordering),
    assigns the features to qubits by a simple modulo rule so that for a 10-qubit system each qubit gets 8 features.

    For each qubit j and assigned feature k (with global index given by σ), the rotation angle is computed as:
      angle = γ * (1 + β * (w - μ)) * x
    where x is the normalized feature value, γ is a pre-calibrated scaling factor (specific for each gate and qubit),
    β is a fixed scaling constant, w is the composite weight of the feature, and μ is the global mean of these weights.
    The rotations are applied in the fixed order RZ, RX, RY on each qubit.

    Entanglement is then introduced in three layers:
      - U_chain: a cyclic chain of CZ gates connecting adjacent qubits,
      - U_skip2: CZ gates connecting qubits with an offset of 2,
      - U_skip3: CZ gates connecting qubits with an offset of 3.

    Overall, the circuit is given by:
      |Φ(x)⟩ = U_skip3 U_skip2 U_chain ( ⨂_{j=0}^{9} ∏_{k=1}^{8} [
                  R_Z(γ^Z_{j,k} * (1+β*(w_{σ(j+10*(k-1))}-μ)) * x_{σ(j+10*(k-1))})
                  R_X(γ^X_{j,k} * (1+β*(w_{σ(j+10*(k-1))}-μ)) * x_{σ(j+10*(k-1))})
                  R_Y(γ^Y_{j,k} * (1+β*(w_{σ(j+10*(k-1))}-μ)) * x_{σ(j+10*(k-1))})
                ] ) |0⟩^(⊗10)
    """

    def __init__(self, n_qubits: int = 10,
                 gamma_z: np.ndarray = None,
                 gamma_x: np.ndarray = None,
                 gamma_y: np.ndarray = None,
                 permutation: np.ndarray = None,
                 w: np.ndarray = None,
                 beta: float = 1.0) -> None:
        """
        Initialize the Modulo-Based Centered Rotation with Combined Skip-2 and Skip-3 Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10. The 80 input features must be evenly divisible by n_qubits.
            gamma_z (np.ndarray): A 2D numpy array of shape (n_qubits, group_size) of scaling factors for RZ rotations.
                                  If None, defaults to an array of ones.
            gamma_x (np.ndarray): A 2D numpy array of shape (n_qubits, group_size) of scaling factors for RX rotations.
                                  If None, defaults to an array of ones.
            gamma_y (np.ndarray): A 2D numpy array of shape (n_qubits, group_size) of scaling factors for RY rotations.
                                  If None, defaults to an array of ones.
            permutation (np.ndarray): A 1D numpy array of length 80 defining the feature reordering based on the composite metric.
                                      If None, a default interleaved permutation is used.
            w (np.ndarray): A 1D numpy array of length 80 containing the composite weights (derived from the composite metric),
                            normalized to [0,1]. If None, defaults to an array with all values 0.5.
            beta (float): A fixed scaling constant applied to the composite weights in the rotation angle computation.
                          Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # For 10 qubits, group_size is 8

        # Set scaling factors for rotations for each gate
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

        # Set the permutation vector
        if permutation is None:
            # Default interleaved permutation: reshape np.arange(80) into an (group_size, n_qubits) array, then transpose and flatten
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
            self.w = w

        self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Modulo-Based Centered Rotation with Combined Skip-2 and Skip-3 Entanglement Feature Map.

        Procedure:
          1. Reorder the input vector x (of shape (80,)) using the permutation vector σ.
             Reshape the permutation into a (n_qubits, group_size) matrix for modulo assignment.
          2. Compute the global mean μ of the composite weights w.
          3. For each qubit j and for each feature position k (0 ≤ k < group_size):
                - Let global_index = permutation_matrix[j, k], where permutation_matrix is the permutation reshaped to (n_qubits, group_size).
                - Compute the rotation angle as:
                      angle = γ * (1 + β * (w[global_index] - μ)) * x[global_index]
                - Apply the rotation gates in the fixed sequence: RZ, then RX, then RY on qubit j.
          4. Apply the entanglement layers:
                - U_chain: CZ gates between qubit j and (j+1) mod n_qubits.
                - U_skip2: CZ gates between qubit j and (j+2) mod n_qubits.
                - U_skip3: CZ gates between qubit j and (j+3) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Compute global mean of composite weights
        mu = np.mean(self.w)

        # Reorder the input features using the permutation
        x_reordered = x[self.permutation]
        # Reshape the permutation vector into a matrix of shape (n_qubits, group_size)
        perm_matrix = self.permutation.reshape(self.group_size, self.n_qubits).T  

        # Apply the rotation sequence (RZ, RX, RY) on each qubit
        for j in range(self.n_qubits):
            for k in range(self.group_size):
                global_idx = int(perm_matrix[j, k])
                angle_factor = 1 + self.beta * (self.w[global_idx] - mu)
                angle_z = self.gamma_z[j, k] * angle_factor * x[global_idx]
                angle_x = self.gamma_x[j, k] * angle_factor * x[global_idx]
                angle_y = self.gamma_y[j, k] * angle_factor * x[global_idx]
                qml.RZ(phi=angle_z, wires=[j])
                qml.RX(phi=angle_x, wires=[j])
                qml.RY(phi=angle_y, wires=[j])

        # Entanglement layer U_chain: Cyclic chain connecting adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Entanglement layer U_skip2: CZ gates connecting qubits with offset 2
        for j in range(self.n_qubits):
            skip2_qubit = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, skip2_qubit])

        # Entanglement layer U_skip3: CZ gates connecting qubits with offset 3
        for j in range(self.n_qubits):
            skip3_qubit = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3_qubit])
