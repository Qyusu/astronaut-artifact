import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Optimized Global Projection with Normalized Scaling and Full Entanglement feature map

    This feature map implements the following procedure:
    1. A fixed 10x80 projection matrix F is constructed, where each entry is given by
       F_{ji} = p_i / (\sum_{k=1}^{80} p_k). Here, p_i represents the PCA explained variance for the i-th feature.
       Notice that each row of F is identical, so each qubit obtains the same weighted contribution from the input features.
    2. The 80-dimensional input vector x is embedded onto a 10-qubit system by computing for each qubit j
       a rotation angle: θ_j = 2π * \sum_{i=1}^{80} F_{ji} x_i.
    3. The circuit begins with a layer of Hadamard gates applied to all qubits to initialize an equal
       superposition state.
    4. Next, a single R_y rotation is applied to each qubit using the computed angle.
    5. Finally, a comprehensive global entanglement layer is applied via Controlled-Z (CZ) gates arranged in
       a complete graph topology, ensuring that every pair of qubits is entangled.

    Args:
        n_qubits (int): Number of qubits in the circuit (expected to be 10).
        total_features (int): Dimensionality of the input data (default is 80).
        explained_variances (np.ndarray, optional): Array of PCA explained variances of shape (total_features,).
            If not provided, a default linearly spaced array is used.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, explained_variances: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        # If no explained variances are provided, generate a default array (linearly spaced values)
        if explained_variances is None:
            self.explained_variances: np.ndarray = np.linspace(0.1, 1.0, num=total_features)
        else:
            if explained_variances.shape[0] != total_features:
                raise ValueError(f"explained_variances must have length {total_features}.")
            self.explained_variances: np.ndarray = explained_variances

        # Normalize the explained variances to obtain scaling factors (alpha values)
        total_variance = np.sum(self.explained_variances)
        self.alphas: np.ndarray = self.explained_variances / total_variance

        # Construct the predetermined projection matrix F of shape (n_qubits, total_features).
        # According to the design, each entry F_{ji} = alpha_i (i.e., independent of j).
        self.F: np.ndarray = np.tile(self.alphas, (self.n_qubits, 1))

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the optimized global projection feature map.

        The circuit performs the following steps:
          1. Applies a layer of Hadamard gates to initialize each qubit in an equal superposition state.
          2. For each qubit j, computes the rotation angle:
             θ_j = 2π * \sum_{i=1}^{80} F_{ji} * x_i,
             and applies an R_y rotation with this angle.
          3. Applies a global entanglement stage via CZ gates fully connecting the 10 qubits.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, but got {len(x)}.")

        # Step 1: Initialize qubits in equal superposition using Hadamard gates
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: Apply data-dependent R_y rotations
        # Each qubit rotation angle is computed as: 2π * sum_{i=0}^{total_features-1} F[j, i] * x[i]
        for j in range(self.n_qubits):
            weighted_sum: float = np.dot(self.F[j], x)
            angle: float = 2 * np.pi * weighted_sum
            qml.RY(phi=angle, wires=[j])

        # Step 3: Apply global entanglement using CZ gates in a complete graph topology
        for j in range(self.n_qubits):
            for k in range(j + 1, self.n_qubits):
                qml.CZ(wires=[j, k])
