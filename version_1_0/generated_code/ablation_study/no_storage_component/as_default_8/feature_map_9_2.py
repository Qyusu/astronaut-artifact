import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PiecewiseWeightedRotationWithTripleSkipEntanglementFeatureMap(BaseFeatureMap):
    """
    Piecewise Weighted Rotation with Triple Skip Entanglement Feature Map.

    This feature map uses 80 normalized PCA-reduced features directly, preserving their discriminative power.
    The features are first reordered using a composite metric that combines z-score normalized PCA eigenvalues,
    pairwise correlation measures, and an offline-computed skewness measure, yielding composite weights (w).
    An offline graph partitioning (e.g., via spectral clustering) can be used to group the features optimally into
    10 sets (8 features per qubit). If no such partitioning is provided, a default modulo (interleaved) assignment
    is used.

    For each qubit j and its assigned feature at position k (with global index given by the permutation matrix),
    the rotation angle for each gate in the fixed rotation sequence (RZ, followed by RX, then RY) is computed as:

         angle = γ * (1 + β * f(w - μ_j)) * x

    where:
      • x is the input feature (assumed normalized),
      • γ is a pre-calibrated scaling factor (specific to each gate and qubit),
      • β is a fixed scaling constant,
      • w is the composite weight (derived from PCA eigenvalues, correlations, and skewness),
      • μ_j is the mean composite weight for the features assigned to qubit j (centering term), and
      • f(p) is a piecewise linear scaling function defined as:

           f(p) = α₁ * p           if p < 0
           f(p) = α₂ * p + κ       if p ≥ 0

    Entanglement is implemented with a cyclic chain of CZ gates for adjacent qubit connectivity, augmented by
    additional skip connections at offsets of 3 and 4 to capture intermediate and extended correlations.

    Overall, the quantum state is prepared as:

      |Φ(x)⟩ = U_skip4 U_skip3 U_chain ( ⨂_{j=0}^{9} ∏_{k=1}^{8} [
                     R_Z(γ⁽ᴢ⁾₍j,k₎ (1 + β · f(w₍σ(j,k)₎ - μ_j)) x₍σ(j,k)₎)
                     R_X(γ⁽ˣ⁾₍j,k₎ (1 + β · f(w₍σ(j,k)₎ - μ_j)) x₍σ(j,k)₎)
                     R_Y(γ⁽ʸ⁾₍j,k₎ (1 + β · f(w₍σ(j,k)₎ - μ_j)) x₍σ(j,k)₎)
                   ] ) |0⟩^(⊗10)

    with
      U_chain = ∏₍j=0₎⁹ CZ_{j,(j+1) mod 10},
      U_skip3 = ∏₍j=0₎⁹ CZ_{j,(j+3) mod 10},
      U_skip4 = ∏₍j=0₎⁹ CZ_{j,(j+4) mod 10}.

    All parameters (γ, β, α₁, α₂, κ) are fixed and non-trainable.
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
            n_qubits (int): Number of qubits. Default is 10. The total number of features is assumed to be 80
                              (thus, group_size = 8).
            gamma_z (np.ndarray): A 2D array of shape (n_qubits, group_size) with scaling factors for RZ rotations.
                                  If None, defaults to an array of ones.
            gamma_x (np.ndarray): A 2D array of shape (n_qubits, group_size) with scaling factors for RX rotations.
                                  If None, defaults to an array of ones.
            gamma_y (np.ndarray): A 2D array of shape (n_qubits, group_size) with scaling factors for RY rotations.
                                  If None, defaults to an array of ones.
            permutation (np.ndarray): Either a 1D array of length 80 or a 2D array of shape (n_qubits, group_size)
                                      that defines the assignment of features to qubits based on a composite metric.
                                      If None, a default modulo (interleaved) assignment is used.
            w (np.ndarray): A 1D array of length 80 containing the composite weights (z-score normalized, incorporating
                            PCA eigenvalues, pairwise correlations, and skewness). If None, defaults to an array
                            with all values equal to 0.5.
            beta (float): Fixed scaling constant applied to the piecewise function output in the rotation angle.
                          Default is 1.0.
            alpha_1 (float): Slope for the piecewise linear function when the input is negative. Default is 1.0.
            alpha_2 (float): Slope for the piecewise linear function when the input is non-negative. Default is 1.0.
            kappa (float): Offset added in the piecewise linear function when the input is non-negative. Default is 0.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # In a 10-qubit setup, group_size is 8

        # Initialize rotation scaling factors for each gate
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

        # Set the permutation matrix
        total_features = 80
        if permutation is None:
            # Default modulo assignment: assign feature indices in an interleaved fashion
            default_permutation = np.arange(total_features)
            self.permutation = default_permutation.reshape(self.group_size, n_qubits).T  # Shape: (n_qubits, group_size)
        else:
            permutation = np.array(permutation)
            if permutation.ndim == 1:
                if permutation.shape[0] != total_features:
                    raise ValueError(f"When permutation is 1D, it must have length {total_features}.")
                self.permutation = permutation.reshape(self.group_size, n_qubits).T
            elif permutation.ndim == 2:
                if permutation.shape != (n_qubits, self.group_size):
                    raise ValueError(f"When permutation is 2D, its shape must be ({n_qubits}, {self.group_size}).")
                self.permutation = permutation
            else:
                raise ValueError("permutation must be either a 1D or 2D numpy array.")

        # Set composite weights vector
        if w is None:
            self.w = 0.5 * np.ones(total_features)
        else:
            w = np.array(w)
            if w.shape[0] != total_features:
                raise ValueError(f"w must have length {total_features}.")
            self.w = w

        self.beta = beta
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.kappa = kappa

    def piecewise(self, p: float) -> float:
        """Piecewise linear function f(p): returns α₁ * p if p < 0, or α₂ * p + κ if p ≥ 0."""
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

        # For each qubit, compute the mean composite weight μ_j for its assigned features
        mu = np.mean(self.w[self.permutation], axis=1)  # Shape: (n_qubits,)

        # Apply the fixed rotation sequence (RZ, RX, RY) for each qubit
        for j in range(self.n_qubits):
            for k in range(self.group_size):
                global_idx = int(self.permutation[j, k])
                # Compute the centered composite weight difference
                diff = self.w[global_idx] - mu[j]
                # Apply the piecewise linear function
                f_val = self.piecewise(diff)
                # Compute the modulation factor
                mod_factor = 1 + self.beta * f_val
                
                # Compute rotation angles for each gate
                angle_z = self.gamma_z[j, k] * mod_factor * x[global_idx]
                angle_x = self.gamma_x[j, k] * mod_factor * x[global_idx]
                angle_y = self.gamma_y[j, k] * mod_factor * x[global_idx]

                # Apply the rotation gates on qubit j
                qml.RZ(phi=angle_z, wires=[j])
                qml.RX(phi=angle_x, wires=[j])
                qml.RY(phi=angle_y, wires=[j])

        # Entanglement layers
        # U_chain: Cyclic chain of CZ gates connecting adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # U_skip2: CZ gates connecting qubits with an offset of 2
        for j in range(self.n_qubits):
            skip2_qubit = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, skip2_qubit])

        # U_skip3: CZ gates connecting qubits with an offset of 3
        for j in range(self.n_qubits):
            skip3_qubit = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3_qubit])

        # U_skip4: CZ gates connecting qubits with an offset of 4
        for j in range(self.n_qubits):
            skip4_qubit = (j + 4) % self.n_qubits
            qml.CZ(wires=[j, skip4_qubit])
