import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FeatureWeightedContinuousRotationWithDirectEncodingAndSkip3EntanglementFeatureMap(BaseFeatureMap):
    """
    Feature-Weighted Continuous Rotation with Direct Encoding and Skip-3 Entanglement Feature Map.

    This feature map directly encodes 80 normalized PCA-reduced features without an extra projection.
    The features are first reordered using a composite metric that fuses normalized PCA eigenvalues with
    pairwise feature correlations. A tunable parameter (alpha) can be used offline to balance these
    contributions when computing the permutation. The reordered features are then distributed to qubits via
    a modulo assignment (8 features per qubit in a 10-qubit system).

    For each qubit j and for each assigned feature k (with global index determined by the permutation), the
    rotation angles for three successive gates (RZ, RX, and RY) are computed as:
        angle = γ * (1 + β * w) * x
    where x is the normalized feature value, γ is a pre-calibrated scaling factor (specific for each gate and
    each qubit), β is a fixed scaling constant, and w is a composite weight for the feature (normalized to [0, 1]).

    Finally, entanglement is imposed in two layers: a cyclic chain of CZ gates (U_chain) connecting adjacent qubits,
    and an additional skip-3 entanglement layer (U_skip3) that links qubits separated by three positions (modulo 10).

    The overall circuit is described by:
      |Φ(x)⟩ = U_skip3 U_chain ( ⨂_{j=0}^{9} ∏_{k=1}^{8} [
                 R_Z(γ^Z_{j,k}·(1+β·w_{σ(j+10·(k-1))})·x_{σ(j+10·(k-1))})  
                 R_X(γ^X_{j,k}·(1+β·w_{σ(j+10·(k-1))})·x_{σ(j+10·(k-1))})  
                 R_Y(γ^Y_{j,k}·(1+β·w_{σ(j+10·(k-1))})·x_{σ(j+10·(k-1))})
               ]) |0⟩^(⊗10)
    """

    def __init__(self, n_qubits: int = 10,
                 gamma_z: np.ndarray = None,
                 gamma_x: np.ndarray = None,
                 gamma_y: np.ndarray = None,
                 permutation: np.ndarray = None,
                 w: np.ndarray = None,
                 beta: float = 1.0,
                 alpha: float = 0.5) -> None:
        """
        Initialize the Feature-Weighted Continuous Rotation with Direct Encoding and Skip-3 Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10. The 80 input features must be evenly divisible by n_qubits.
            gamma_z (np.ndarray): A 2D numpy array of shape (n_qubits, group_size) containing scaling factors for
                RZ rotations. If None, it defaults to an array of ones.
            gamma_x (np.ndarray): A 2D numpy array of shape (n_qubits, group_size) containing scaling factors for
                RX rotations. If None, it defaults to an array of ones.
            gamma_y (np.ndarray): A 2D numpy array of shape (n_qubits, group_size) containing scaling factors for
                RY rotations. If None, it defaults to an array of ones.
            permutation (np.ndarray): A 1D numpy array of length 80 that reorders the features based on a composite metric.
                If None, a default interleaved permutation is used.
            w (np.ndarray): A 1D numpy array of length 80 representing composite weights for each feature (normalized to [0, 1]).
                If None, it defaults to an array with all values equal to 0.5.
            beta (float): A fixed scaling constant used in the continuous linear weighting function. Default is 1.0.
            alpha (float): A tunable parameter for balancing the PCA eigenvalues and Pearson correlations in the
                composite metric (used offline). Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits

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

        # Set the permutation vector
        if permutation is None:
            # Default interleaved permutation: reshape range(80) into (group_size, n_qubits) then transpose and flatten
            self.permutation = np.arange(total_features).reshape(self.group_size, n_qubits).T.flatten()
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"permutation must have length {total_features}.")
            self.permutation = permutation

        # Set composite weights vector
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
        self.alpha = alpha  # This parameter is used offline for the composite metric computation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Feature-Weighted Continuous Rotation with Direct Encoding and Skip-3 Entanglement Feature Map.

        The procedure is as follows:
          1. Reorder the input feature vector x (shape (80,)) using the permutation vector.
          2. For each qubit j, assign 8 features using modulo assignment. For each assigned feature (with global index
             determined by the permutation), compute the modified rotation angle for each of the three gates (RZ, RX, RY) as:
                   angle = γ * (1 + β * w) * x
             where γ is the scaling factor (specific to the gate and qubit), and w is the composite weight for the feature.
          3. Apply the rotations in the fixed order: RZ, then RX, then RY for each feature on qubit j.
          4. Apply entanglement layers consisting of a cyclic chain of CZ gates (U_chain) and skip-3 CZ gates (U_skip3).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Reorder the input features and composite weights using the provided permutation
        x_reordered = x[self.permutation]
        w_reordered = self.w[self.permutation]

        # Apply the fixed rotation sequence on each qubit
        for j in range(self.n_qubits):
            for k in range(self.group_size):
                index = j + self.n_qubits * k
                # Compute the modified factor (1 + beta * weight) for the feature at the current index
                modifier = 1 + self.beta * w_reordered[index]

                # Compute rotation angles for each gate using the corresponding gamma scaling factors
                angle_z = self.gamma_z[j, k] * modifier * x_reordered[index]
                angle_x = self.gamma_x[j, k] * modifier * x_reordered[index]
                angle_y = self.gamma_y[j, k] * modifier * x_reordered[index]

                # Apply the rotation gates in the fixed order: RZ, then RX, then RY
                qml.RZ(phi=angle_z, wires=[j])
                qml.RX(phi=angle_x, wires=[j])
                qml.RY(phi=angle_y, wires=[j])

        # Entanglement layer: U_chain - cyclic chain of CZ gates connecting adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Entanglement layer: U_skip3 - CZ gates connecting qubit j to qubit (j+3) modulo n_qubits
        for j in range(self.n_qubits):
            skip3_qubit = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3_qubit])
