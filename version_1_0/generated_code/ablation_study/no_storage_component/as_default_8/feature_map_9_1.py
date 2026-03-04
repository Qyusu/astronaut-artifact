import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PiecewiseWeightedRotationWithTripleSkipEntanglementFeatureMap(BaseFeatureMap):
    """
    Piecewise Weighted Rotation with Triple Skip Entanglement Feature Map.

    This feature map uses 80 normalized PCA-reduced features directly to preserve their discriminative power.
    The features are first reordered using a composite metric that integrates z-score normalized PCA eigenvalues
    with pairwise correlation measures. An offline graph partitioning algorithm (e.g., based on spectral clustering)
    assigns the 80 features into 10 groups (each with 8 features) such that intra-group correlations are minimized
    and inter-group diversity is maximized. If no partitioning is provided, a default modulo assignment is used.

    For each qubit j, the rotation angles in the fixed RZ-RX-RY sequence are computed as follows:

        angle = γ × (1 + β × f(w - μ_j)) × x

    where:
      • x is the normalized feature value,
      • γ is a pre-calibrated scaling factor (specific for each gate and qubit),
      • β is a fixed scaling constant,
      • w is the composite weight of the feature (obtained from the composite metric),
      • μ_j is the mean composite weight for the features assigned to qubit j, and
      • f(p) is a piecewise linear function defined as:
            f(p) = α₁ · p      if p < 0
            f(p) = α₂ · p + κ  if p ≥ 0

    After encoding, entanglement is applied via a cyclic chain of CZ gates connecting adjacent qubits
    and additional skip connections at offsets 2, 3, and 4 to capture correlations over multiple ranges.

    The overall circuit is:

        |Φ(x)⟩ = U_skip4 U_skip3 U_skip2 U_chain ( ⨂₍j=0₎⁹ ∏₍k=1₎⁸ [
                         R_Z(γ⁽ᴢ⁾₍j,k₎ (1 + β f(w₍σ(j,k)₎ - μⱼ)) x₍σ(j,k)₎) 
                         R_X(γ⁽ˣ⁾₍j,k₎ (1 + β f(w₍σ(j,k)₎ - μⱼ)) x₍σ(j,k)₎) 
                         R_Y(γ⁽ʸ⁾₍j,k₎ (1 + β f(w₍σ(j,k)₎ - μⱼ)) x₍σ(j,k)₎)
                     ]) |0⟩^(⊗10)

    Entanglement layers:
      U_chain   = ∏₍j=0₎⁹ CZ_{j,(j+1) mod 10}
      U_skip2   = ∏₍j=0₎⁹ CZ_{j,(j+2) mod 10}
      U_skip3   = ∏₍j=0₎⁹ CZ_{j,(j+3) mod 10}
      U_skip4   = ∏₍j=0₎⁹ CZ_{j,(j+4) mod 10}

    All parameters are fixed and non-trainable.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 gamma_z: np.ndarray = None,
                 gamma_x: np.ndarray = None,
                 gamma_y: np.ndarray = None,
                 permutation: np.ndarray = None,
                 w: np.ndarray = None,
                 beta: float = 1.0,
                 alpha_1: float = 1.0,
                 alpha_2: float = 1.0,
                 kappa: float = 0.0) -> None:
        """
        Initialize the Piecewise Weighted Rotation with Triple Skip Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10. There must be 80 features (i.e., 80 mod n_qubits == 0).
            gamma_z (np.ndarray): A 2D array of shape (n_qubits, group_size) with scaling factors for RZ rotations.
                                  Defaults to an array of ones.
            gamma_x (np.ndarray): A 2D array of shape (n_qubits, group_size) with scaling factors for RX rotations.
                                  Defaults to an array of ones.
            gamma_y (np.ndarray): A 2D array of shape (n_qubits, group_size) with scaling factors for RY rotations.
                                  Defaults to an array of ones.
            permutation (np.ndarray): A 2D array of shape (n_qubits, group_size) that assigns feature indices to qubits.
                                      If None, a default modulo assignment is used (qubit j gets features j, j+n_qubits, ...).
            w (np.ndarray): A 1D array of length 80 with composite weights (z-score normalized) for the features.
                            Defaults to an array with all values 0.5.
            beta (float): Scaling constant for the modulation term. Default is 1.0.
            alpha_1 (float): Piecewise linear function slope for p < 0. Default is 1.0.
            alpha_2 (float): Piecewise linear function slope for p ≥ 0. Default is 1.0.
            kappa (float): Piecewise linear function offset for p ≥ 0. Default is 0.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # Typically 8 for 10 qubits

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

        # Set permutation assignment
        if permutation is None:
            # Default: modulo assignment where qubit j receives features j, j+n_qubits, ..., j+(group_size-1)*n_qubits
            self.permutation = np.array([np.arange(j, total_features, n_qubits) for j in range(n_qubits)])
        else:
            if permutation.shape != (n_qubits, self.group_size):
                raise ValueError(f"permutation must have shape ({n_qubits}, {self.group_size}).")
            self.permutation = permutation

        # Set composite weights vector
        if w is None:
            self.w = 0.5 * np.ones(total_features)
        else:
            if w.shape[0] != total_features:
                raise ValueError(f"w must have length {total_features}.")
            self.w = w

        self.beta = beta
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.kappa = kappa

    def piecewise(self, p: float) -> float:
        """Piecewise linear scaling function f(p)."""
        if p < 0:
            return self.alpha_1 * p
        else:
            return self.alpha_2 * p + self.kappa

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Piecewise Weighted Rotation with Triple Skip Entanglement Feature Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # For each qubit, compute the mean composite weight μ_j from its assigned features
        # self.permutation is a (n_qubits, group_size) array, where each row contains the feature indices for that qubit
        mu = np.mean(self.w[self.permutation], axis=1)  # Shape: (n_qubits,)

        # Apply the fixed rotation sequence (RZ, RX, RY) for each qubit
        for j in range(self.n_qubits):
            for k in range(self.group_size):
                global_idx = int(self.permutation[j, k])
                # Compute the centered composite weight difference
                diff = self.w[global_idx] - mu[j]
                # Apply piecewise function f
                f_val = self.piecewise(diff)
                # Compute the rotation multiplier
                multiplier = 1 + self.beta * f_val
                # Compute angles for each gate
                angle_z = self.gamma_z[j, k] * multiplier * x[global_idx]
                angle_x = self.gamma_x[j, k] * multiplier * x[global_idx]
                angle_y = self.gamma_y[j, k] * multiplier * x[global_idx]
                qml.RZ(phi=angle_z, wires=[j])
                qml.RX(phi=angle_x, wires=[j])
                qml.RY(phi=angle_y, wires=[j])

        # Entanglement layers
        # U_chain: cyclic chain of CZ gates connecting adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # U_skip2: CZ gates connecting qubit j with (j+2) mod n_qubits
        for j in range(self.n_qubits):
            skip2_qubit = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, skip2_qubit])

        # U_skip3: CZ gates connecting qubit j with (j+3) mod n_qubits
        for j in range(self.n_qubits):
            skip3_qubit = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3_qubit])

        # U_skip4: CZ gates connecting qubit j with (j+4) mod n_qubits
        for j in range(self.n_qubits):
            skip4_qubit = (j + 4) % self.n_qubits
            qml.CZ(wires=[j, skip4_qubit])
