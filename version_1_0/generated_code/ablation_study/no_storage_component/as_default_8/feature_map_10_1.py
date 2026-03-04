import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GraphPartitionedUnifiedRotationWithSkip3EntanglementFeatureMap(BaseFeatureMap):
    """
    Graph Partitioned Unified Rotation with Skip-3 Entanglement Feature Map.

    This feature map uses 80 normalized PCA-reduced features directly to maintain their discriminative power.
    A composite metric, obtained by linearly combining z-score normalized PCA eigenvalues with pairwise correlation
    measures, is used to compute composite weights for the features. These weights are then used to reorder the features.
    Instead of a simple modulo assignment, features can be distributed via an enhanced graph partitioning algorithm
    (e.g., spectral clustering) to minimize intra-qubit correlations; if no such partitioning is provided, a default
    modulo (interleaved) assignment is used.

    Each qubit (of a 10-qubit system) is assigned 8 features. For qubit j, the rotation angle for each assigned feature
    is computed as:

        angle = γ × (1 + β × (w - μ_j)) × x

    where x is the normalized feature value, γ is a pre-calibrated scaling factor (specific to each gate and qubit),
    β is a fixed scaling constant, w is the composite weight of the feature, and μ_j is the average composite weight
    for the features assigned to qubit j. The rotation sequence applied is RZ followed by RX and then RY.

    Entanglement is introduced using a cyclic chain of CZ gates connecting adjacent qubits (U_chain) and an additional
    skip-3 connection (U_skip3) linking qubits separated by 3 positions (mod 10).

    Overall, the circuit prepares the state:

        |Φ(x)⟩ = U_skip3 U_chain ( ⨂_{j=0}^{9} ∏_{k=1}^{8} [
                     R_Z(γ⁽ᴢ⁾₍j,k₎ (1 + β (w_{σ(j,k)} - μ_j)) x_{σ(j,k)})
                     R_X(γ⁽ˣ⁾₍j,k₎ (1 + β (w_{σ(j,k)} - μ_j)) x_{σ(j,k)})
                     R_Y(γ⁽ʸ⁾₍j,k₎ (1 + β (w_{σ(j,k)} - μ_j)) x_{σ(j,k)})
                   ] ) |0⟩^(⊗10)

    where U_chain = ∏_{j=0}^{9} CZ_{j, (j+1) mod 10} and U_skip3 = ∏_{j=0}^{9} CZ_{j, (j+3) mod 10}.
    """

    def __init__(self, n_qubits: int = 10,
                 gamma_z: np.ndarray = None,
                 gamma_x: np.ndarray = None,
                 gamma_y: np.ndarray = None,
                 permutation: np.ndarray = None,
                 w: np.ndarray = None,
                 beta: float = 1.0) -> None:
        """
        Initialize the Graph Partitioned Unified Rotation with Skip-3 Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10. The total of 80 features must be evenly divisible by n_qubits.
            gamma_z (np.ndarray): A 2D array of shape (n_qubits, group_size) containing scaling factors for RZ rotations.
                                  If None, defaults to an array of ones.
            gamma_x (np.ndarray): A 2D array of shape (n_qubits, group_size) containing scaling factors for RX rotations.
                                  If None, defaults to an array of ones.
            gamma_y (np.ndarray): A 2D array of shape (n_qubits, group_size) containing scaling factors for RY rotations.
                                  If None, defaults to an array of ones.
            permutation (np.ndarray): Either a 1D array of length 80 or a 2D array of shape (n_qubits, group_size) specifying
                                      the mapping of features to qubits based on the composite metric. If None, a default
                                      modulo (interleaved) assignment is used.
            w (np.ndarray): A 1D array of length 80 with composite weights (normalized, e.g., to [0, 1]) derived from the composite
                            metric (incorporating PCA eigenvalues and correlations). If None, defaults to an array with all values 0.5.
            beta (float): A fixed scaling constant applied in the rotation angle computation. Default is 1.0.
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

        # Set permutation mapping
        if permutation is None:
            # Default modulo assignment: assign features in an interleaved manner
            self.permutation = np.arange(total_features).reshape(self.group_size, n_qubits).T
        else:
            permutation = np.array(permutation)
            if permutation.ndim == 1:
                if permutation.shape[0] != total_features:
                    raise ValueError(f"Permutation must have length {total_features}.")
                self.permutation = permutation.reshape(self.group_size, n_qubits).T
            elif permutation.ndim == 2:
                if permutation.shape != (n_qubits, self.group_size):
                    raise ValueError(f"Permutation must have shape ({n_qubits}, {self.group_size}).")
                self.permutation = permutation
            else:
                raise ValueError("Permutation must be either a 1D or 2D numpy array.")

        # Set composite weights vector
        if w is None:
            self.w = 0.5 * np.ones(total_features)
        else:
            w = np.array(w)
            if w.shape[0] != total_features:
                raise ValueError(f"w must have length {total_features}.")
            self.w = w

        self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Graph Partitioned Unified Rotation with Skip-3 Entanglement Feature Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Compute the mean composite weight for each qubit's assigned features
        mu = np.mean(self.w[self.permutation], axis=1)  # Shape: (n_qubits,)

        # Apply the fixed rotation sequence (RZ, RX, RY) on each qubit
        for j in range(self.n_qubits):
            for k in range(self.group_size):
                global_idx = int(self.permutation[j, k])
                angle_z = self.gamma_z[j, k] * (1 + self.beta * (self.w[global_idx] - mu[j])) * x[global_idx]
                angle_x = self.gamma_x[j, k] * (1 + self.beta * (self.w[global_idx] - mu[j])) * x[global_idx]
                angle_y = self.gamma_y[j, k] * (1 + self.beta * (self.w[global_idx] - mu[j])) * x[global_idx]
                qml.RZ(phi=angle_z, wires=[j])
                qml.RX(phi=angle_x, wires=[j])
                qml.RY(phi=angle_y, wires=[j])

        # Entanglement layer U_chain: cyclic chain of CZ gates between adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Entanglement layer U_skip3: CZ gates connecting qubits with an offset of 3
        for j in range(self.n_qubits):
            skip3_qubit = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3_qubit])

        # Entanglement layer U_skip4: CZ gates connecting qubits with an offset of 4
        for j in range(self.n_qubits):
            skip4_qubit = (j + 4) % self.n_qubits
            qml.CZ(wires=[j, skip4_qubit])
