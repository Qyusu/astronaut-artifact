import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.


class SeedFeatureMap(BaseFeatureMap):
    """
    Optimized Global Linear Projection with Ring Entanglement feature map.

    This feature map embeds an 80-dimensional input onto n_qubits (expected to be 10) using a fixed,
    non-trainable 10×80 projection matrix F. Each element of F is defined as:
        F_{ji} = p_i / (sum_{k=1}^{80} p_k),
    where p_i represents the PCA explained variance for feature i. This normalization preserves the
    relative importance of features. 

    The circuit applies an initial Hadamard transformation on all qubits to prepare an equal superposition.
    Subsequently, each qubit j is rotated by an R_y gate with an angle given by:

        2π * (sum_{i=1}^{80} F_{ji} x_i)

    Finally, a ring entanglement layer is implemented by applying Controlled-Z (CZ) gates between each pair
    of adjacent qubits, and a CZ gate between the last and the first qubit to form a closed loop. This
    topology effectively captures the global inter-qubit correlations while maintaining a low circuit depth, 
    enhancing the robustness and discriminative power of the feature map.

    Args:
        n_qubits (int): Number of qubits in the circuit (should be 10 for a 10-qubit simulator).
        total_features (int): Dimensionality of the input data (default is 80).
        explained_variances (np.ndarray, optional): 1D array of PCA explained variances with shape (total_features,).
            If not provided, a default linearly spaced array is used.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, explained_variances: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        # For this feature map, the input is expected to be 80-dimensional.
        if total_features != 80:
            raise ValueError(f"total_features must be 80 for this feature map, got {total_features}.")

        # Set explained_variances; if not provided, use a default array linearly spaced between 0.1 and 1.0
        if explained_variances is None:
            self.explained_variances: np.ndarray = np.linspace(0.1, 1.0, num=total_features)
        else:
            if explained_variances.shape[0] != total_features:
                raise ValueError(f"explained_variances must have length {total_features}.")
            self.explained_variances = explained_variances

        # Normalize the PCA explained variances to obtain the projection weights for each feature.
        total_variance: float = np.sum(self.explained_variances)
        normalized_weights: np.ndarray = self.explained_variances / total_variance

        # Create the projection matrix F of shape (n_qubits, total_features).
        # By default, each row is identical, as F_{ji} = p_i / (sum_{k=1}^{80} p_k).
        self.F: np.ndarray = np.tile(normalized_weights, (n_qubits, 1))

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Optimized Global Linear Projection with Ring Entanglement feature map.

        The circuit performs the following steps:
          1. Applies Hadamard gates to all qubits to prepare an equal superposition.
          2. For each qubit j, computes a projected value as a weighted sum over the 80 input features:
                 projected_value = Σ_{i=1}^{80} F_{ji} * x_i
             and applies an R_y rotation with angle 2π · projected_value.
          3. Implements a ring entanglement by applying Controlled-Z (CZ) gates between adjacent qubits,
             and a CZ gate between the last and the first qubit to complete a closed loop.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Step 1: Apply Hadamard gates to all qubits to initialize them in an equal superposition.
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: For each qubit, compute the projected value and apply R_y rotation.
        for j in range(self.n_qubits):
            # Compute weighted sum: projected_value = dot(F[j, :], x)
            projected_value: float = np.dot(self.F[j], x)
            angle: float = 2 * np.pi * projected_value
            qml.RY(phi=angle, wires=[j])

        # Step 3: Apply ring entanglement using Controlled-Z gates in a closed loop.
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Connect the last qubit with the first to complete the ring.
        qml.CZ(wires=[self.n_qubits - 1, 0])
