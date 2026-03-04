import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ModuloBasedUnifiedRotationWithSkip3EntanglementFeatureMap(BaseFeatureMap):
    """
    Modulo-Based Unified Rotation with Skip-3 Entanglement Feature Map.

    This feature map uses 80 normalized PCA-reduced features directly to preserve their discriminative power.
    A composite score is computed for each feature by linearly combining its z-score normalized PCA eigenvalue and
    its pairwise correlation measures. An adjustable balance parameter (applied offline when computing the composite
    weights) determines the relative contribution of each component. The features are then sorted in descending order
    by their composite scores. Using the resulting permutation (σ), a modulo-based assignment evenly distributes
    the features across 10 qubits (8 per qubit).

    For each assigned feature, the rotation angle is computed as:

        angle = γ * (1 + β * (w - μ)) * x  (mod 2π)

    where
      • x is the normalized feature value,
      • γ is a pre-calibrated scaling factor (specific to each rotation gate and qubit),
      • β is a fixed scaling constant,
      • w is the composite weight of the feature, and
      • μ is the global mean of all composite weights.

    Each qubit undergoes a fixed rotation sequence: RZ, then RX, then RY.
    Entanglement is then applied via a cyclic chain of CZ gates (U_chain) connecting adjacent qubits, and
    an additional skip connection (U_skip3) connecting qubits with an offset of 3, to capture intermediate-range correlations.

    Overall, the quantum state is prepared as:

        |Φ(x)⟩ = U_skip3 · U_chain · ( ⨂_{j=0}^{9} ∏_{k=1}^{8} [
                      R_Z((γ⁽ᴢ⁾₍j,k₎·(1 + β·(w₍σ(j,k)₎ − μ))·x₍σ(j,k)₎) mod 2π)
                      R_X((γ⁽ˣ⁾₍j,k₎·(1 + β·(w₍σ(j,k)₎ − μ))·x₍σ(j,k)₎) mod 2π)
                      R_Y((γ⁽ʸ⁾₍j,k₎·(1 + β·(w₍σ(j,k)₎ − μ))·x₍σ(j,k)₎) mod 2π)
                    ] ) |0⟩^(⊗10)

    U_chain   = ∏_{j=0}^{9} CZ_{j, (j+1) mod 10}
    U_skip3   = ∏_{j=0}^{9} CZ_{j, (j+3) mod 10}
    """

    def __init__(self,
                 n_qubits: int = 10,
                 gamma_z: np.ndarray = None,
                 gamma_x: np.ndarray = None,
                 gamma_y: np.ndarray = None,
                 permutation: np.ndarray = None,
                 w: np.ndarray = None,
                 beta: float = 1.0) -> None:
        """
        Initialize the Modulo-Based Unified Rotation with Skip-3 Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10. The total number of features is assumed to be 80 (thus, group_size = 8).
            gamma_z (np.ndarray): A 2D numpy array of shape (n_qubits, group_size) specifying scaling factors for RZ rotations.
                                  If None, defaults to an array of ones.
            gamma_x (np.ndarray): A 2D numpy array of shape (n_qubits, group_size) specifying scaling factors for RX rotations.
                                  If None, defaults to an array of ones.
            gamma_y (np.ndarray): A 2D numpy array of shape (n_qubits, group_size) specifying scaling factors for RY rotations.
                                  If None, defaults to an array of ones.
            permutation (np.ndarray): Either a 1D numpy array of length 80 or a 2D numpy array of shape (n_qubits, group_size)
                                      that defines the ordering of features (σ) in descending order by composite score.
                                      If None and w is provided, the permutation is computed by sorting w in descending order.
                                      Otherwise, defaults to the natural order.
            w (np.ndarray): A 1D numpy array of length 80 containing the composite weights for each feature.
                            If None, defaults to an array with all values equal to 0.5.
            beta (float): Scaling constant applied in the rotation angle computation. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # For 10 qubits, group_size is 8

        # Initialize scaling factors for each rotation gate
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

        # Set composite weights vector
        if w is None:
            self.w = 0.5 * np.ones(total_features)
        else:
            if w.shape[0] != total_features:
                raise ValueError(f"w must have length {total_features}.")
            self.w = w

        # Determine permutation:
        if permutation is None:
            # If composite weights are provided, sort indices in descending order by weight
            sorted_indices = np.argsort(-self.w)  # 1D array of sorted indices
            self.permutation = sorted_indices.reshape((self.group_size, n_qubits)).T  # Reshape to (n_qubits, group_size)
        else:
            permutation = np.array(permutation)
            if permutation.ndim == 1:
                if permutation.shape[0] != total_features:
                    raise ValueError(f"Permutation must have length {total_features}.")
                self.permutation = permutation.reshape((self.group_size, n_qubits)).T
            elif permutation.ndim == 2:
                if permutation.shape != (n_qubits, self.group_size):
                    raise ValueError(f"Permutation must have shape ({n_qubits}, {self.group_size}).")
                self.permutation = permutation
            else:
                raise ValueError("Permutation must be a 1D or 2D numpy array.")

        self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Modulo-Based Unified Rotation with Skip-3 Entanglement Feature Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Compute the global mean of the composite weights
        mu = np.mean(self.w)

        # Apply the fixed rotation sequence on each qubit using the modulo-based assignment from the permutation
        for j in range(self.n_qubits):
            for k in range(self.group_size):
                # Get the global index from the permutation matrix
                global_idx = int(self.permutation[j, k])
                # Compute the rotation angles for RZ, RX, and RY
                angle_z = (self.gamma_z[j, k] * (1 + self.beta * (self.w[global_idx] - mu)) * x[global_idx]) % (2 * np.pi)
                angle_x = (self.gamma_x[j, k] * (1 + self.beta * (self.w[global_idx] - mu)) * x[global_idx]) % (2 * np.pi)
                angle_y = (self.gamma_y[j, k] * (1 + self.beta * (self.w[global_idx] - mu)) * x[global_idx]) % (2 * np.pi)

                # Apply the rotation gates on qubit j
                qml.RZ(phi=angle_z, wires=[j])
                qml.RX(phi=angle_x, wires=[j])
                qml.RY(phi=angle_y, wires=[j])

        # Entanglement layers
        # U_chain: cyclical chain of CZ gates between adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # U_skip3: CZ gates connecting qubits with an offset of 3
        for j in range(self.n_qubits):
            skip3 = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3])
