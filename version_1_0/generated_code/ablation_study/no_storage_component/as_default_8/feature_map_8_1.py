import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedCompositeWeightWithTunedNormalizationAndSkip2EntanglementFeatureMap(BaseFeatureMap):
    """
    Optimized Composite Weight with Tuned Normalization and Skip-2 Entanglement Feature Map.

    This feature map directly encodes 80 normalized PCA-reduced features without an extra projection, thus preserving
    their discriminative power. The features are first reordered using a composite metric that is formed as a linear
    combination of z-score normalized PCA eigenvalues and pairwise feature correlation coefficients. A tunable
    parameter (alpha) adjusts the balance between these components during the offline computation of the
    reordering, resulting in a permutation σ that assigns features into 10 groups (8 features per qubit)
    via graph partitioning rather than simple modulo assignment.

    For each qubit j and for each assigned feature (indexed by k) with global index σ(j,k), the rotation angle
    for a given rotation gate is computed as:

        angle = γ × (1 + β × w_{σ(j,k)}) × x_{σ(j,k)}

    where x_{σ(j,k)} is the normalized feature value, γ is a pre-calibrated scaling factor specific to the gate
    and qubit, β is a fixed scaling constant, and w_{σ(j,k)} is the z-score normalized composite weight of the feature.
    The rotations are applied uniformly in the order RZ, RX, and RY.

    Finally, entanglement is introduced via two layers: a cyclic chain of CZ gates (U_chain) connecting adjacent qubits,
    and an additional skip-2 layer (U_skip2) that connects qubits with an offset of 2, thereby capturing essential mid-range
    correlations.

    The overall circuit is given by:

        |Φ(x)⟩ = U_skip2 U_chain ( ⨂_{j=0}^{9} ∏_{k=1}^{8} [
                        R_Z(γ^Z_{j,k} (1+β·w_{σ(j,k)}) x_{σ(j,k)})
                        R_X(γ^X_{j,k} (1+β·w_{σ(j,k)}) x_{σ(j,k)})
                        R_Y(γ^Y_{j,k} (1+β·w_{σ(j,k)}) x_{σ(j,k)})
                     ] ) |0⟩^(⊗10),
        with U_chain = ∏_{j=0}^{9} CZ_{j,(j+1) mod 10}, and U_skip2 = ∏_{j=0}^{9} CZ_{j,(j+2) mod 10}.

    Note: The permutation σ is computed offline (e.g., via a graph partitioning algorithm) to assign complementary
          features to each qubit. If not provided, a default interleaved assignment is used.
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
            n_qubits (int): Number of qubits. Default is 10. The 80 input features must be evenly divisible by n_qubits.
            gamma_z (np.ndarray): A 2D array of shape (n_qubits, group_size) containing scaling factors for RZ rotations.
                                  If None, defaults to an array of ones.
            gamma_x (np.ndarray): A 2D array of shape (n_qubits, group_size) containing scaling factors for RX rotations.
                                  If None, defaults to an array of ones.
            gamma_y (np.ndarray): A 2D array of shape (n_qubits, group_size) containing scaling factors for RY rotations.
                                  If None, defaults to an array of ones.
            permutation (np.ndarray): A 2D array of shape (n_qubits, group_size) representing the feature reordering
                                      based on the composite metric. If None, a default interleaved permutation is used.
            w (np.ndarray): A 1D array of length 80 containing the z-score normalized composite weights for the features.
                            If None, defaults to an array with all values set to 0.5.
            beta (float): Scaling constant applied to the composite weight. Default is 1.0.
            alpha (float): Tunable parameter balancing the PCA eigenvalues and Pearson correlations in the composite
                           metric (used offline). Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # For 10 qubits, group_size is 8

        # Initialize scaling factors for rotations for each gate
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

        # Set the permutation vector for feature reordering
        if permutation is None:
            # Default: use an interleaved assignment similar to modulo, reshaped to (n_qubits, group_size)
            self.permutation = np.arange(total_features).reshape(self.group_size, n_qubits).T
        else:
            if permutation.shape != (n_qubits, self.group_size):
                raise ValueError(f"permutation must have shape ({n_qubits}, {self.group_size}).")
            self.permutation = permutation

        # Set the composite weights vector
        if w is None:
            self.w = 0.5 * np.ones(total_features)
        else:
            if w.shape[0] != total_features:
                raise ValueError(f"w must have length {total_features}.")
            # Assume w is already z-score normalized; if needed, a normalization can be applied here
            self.w = w

        self.beta = beta
        self.alpha = alpha  # used offline

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Optimized Composite Weight with Tuned Normalization and Skip-2 Entanglement Feature Map.

        The procedure is as follows:
          1. Reorder the input feature vector x (of shape (80,)) using the provided permutation matrix σ (of shape (n_qubits, group_size)).
          2. For each qubit j (0 ≤ j < n_qubits) and each feature index k (0 ≤ k < group_size):
                - Retrieve the global feature index from σ[j, k].
                - Calculate the rotation angle for each gate as:
                      angle = γ^(Gate)_{j,k} * (1 + β * w_feature) * x_feature
                  where w_feature = w[σ[j, k]] and x_feature = x[σ[j, k]].
          3. Apply the fixed rotation sequence: RZ, followed by RX, and then RY on qubit j.
          4. Apply the entanglement layers in sequence:
                - U_chain: Apply CZ gates between qubit j and (j+1) mod n_qubits.
                - U_skip2: Apply CZ gates between qubit j and (j+2) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # For each qubit, apply the rotation sequence for its assigned features
        for j in range(self.n_qubits):
            for k in range(self.group_size):
                # Get the global index for the feature assigned to qubit j, position k
                global_idx = int(self.permutation[j, k])
                # Compute the rotation angles for each gate
                angle_z = self.gamma_z[j, k] * (1 + self.beta * self.w[global_idx]) * x[global_idx]
                angle_x = self.gamma_x[j, k] * (1 + self.beta * self.w[global_idx]) * x[global_idx]
                angle_y = self.gamma_y[j, k] * (1 + self.beta * self.w[global_idx]) * x[global_idx]
                
                # Apply the fixed rotation sequence on qubit j
                qml.RZ(phi=angle_z, wires=[j])
                qml.RX(phi=angle_x, wires=[j])
                qml.RY(phi=angle_y, wires=[j])

        # Entanglement layer U_chain: cyclic chain of CZ gates connecting adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Entanglement layer U_skip2: CZ gates connecting qubits separated by 2
        for j in range(self.n_qubits):
            skip2_qubit = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, skip2_qubit])
