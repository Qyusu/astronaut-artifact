import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.


class SeedFeatureMap(BaseFeatureMap):
    """
    Dynamic Threshold Global-Local Projection with Unified Calibration and Ring Entanglement.

    This feature map performs the following operations:
      1. Dynamically partitions the 80 input features into high-variance (HV) and low-variance (LV) groups based on a threshold tau.
         Each feature is weighted by a PCA-derived scaling factor (α_i), computed as p_i / Σ_k p_k.
      2. Computes a global component for each qubit j using a fixed 10×80 projection matrix F:
             G_j = Σ_{i=1}^{80} F_{ji} * x_i.
      3. Computes local contributions:
             L_high = (Σ_{i in HV} α_i * x_i) / |HV|, and
             L_low  = (Σ_{i in LV} α_i * x_i) / |LV|.
         These are combined with fixed coefficients c1 and c2 to yield a unified local contribution:
             L = c1 * L_high + c2 * L_low.
      4. The final rotation angle for each qubit j is defined as:
             θ_j = 2π · λ · (G_j + L),
         where λ (lambda_calib) is a calibration constant controlling the dynamic range.
      5. The quantum circuit is built by:
             - Initializing all qubits in an equal superposition using Hadamard gates.
             - Encoding the computed rotation angles with R_y gates on each qubit.
             - Applying a ring entanglement layer using Controlled‑Z (CZ) gates between adjacent qubits and closing the ring.

    Note:
        This implementation assumes a 10-qubit system, although the design does not inherently depend on the number of qubits.

    Args:
        n_qubits (int): Number of qubits (recommended 10 for a 10-qubit simulator).
        total_features (int): Dimensionality of input data (should be 80).
        lambda_calib (float): Calibration constant λ for scaling the rotation angles (default: 1.0).
        tau (float): Variance threshold for partitioning features into high and low variance groups (default: 0.5).
        c1 (float): Coefficient for the high-variance group contribution (default: 1.0).
        c2 (float): Coefficient for the low-variance group contribution (default: 1.0).
        explained_variances (np.ndarray, optional): A 1D numpy array of PCA explained variances of shape (total_features,).
            If not provided, a default linearly spaced array between 0.1 and 1.0 is used.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, lambda_calib: float = 1.0,
                 tau: float = 0.5, c1: float = 1.0, c2: float = 1.0,
                 explained_variances: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.lambda_calib: float = lambda_calib
        self.tau: float = tau
        self.c1: float = c1
        self.c2: float = c2

        if total_features != 80:
            raise ValueError(f"total_features must be 80 for this feature map, got {total_features}.")

        # Set PCA explained variances; if not provided, use a default linear range between 0.1 and 1.0
        if explained_variances is None:
            self.explained_variances: np.ndarray = np.linspace(0.1, 1.0, num=total_features)
        else:
            if explained_variances.shape[0] != total_features:
                raise ValueError(f"explained_variances must have length {total_features}.")
            self.explained_variances = explained_variances

        # Compute individual scaling factors: α_i = p_i / Σ_k p_k
        total_variance: float = np.sum(self.explained_variances)
        self.alpha: np.ndarray = self.explained_variances / total_variance

        # Fixed global projection matrix F of shape (n_qubits x total_features).
        # For illustration, each row j is a scaled version of the alpha vector: F[j,i] = (1 + 0.1*j) * α_i
        self.F: np.ndarray = np.array([self.alpha * (1.0 + 0.1 * j) for j in range(self.n_qubits)])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dynamic Threshold Global-Local Projection with Unified Calibration and Ring Entanglement.

        Circuit steps:
          1. Initialize the qubits in an equal superposition using Hadamard gates.
          2. Compute the global contribution for each qubit j:
                   G_j = Σ_{i=1}^{80} F[j, i] * x[i]
          3. Dynamically partition features into high-variance (HV) and low-variance (LV) groups based on tau:
                   HV = { i | p_i >= tau },  LV = { i | p_i < tau }
          4. Compute local contributions:
                   L_high = (Σ_{i in HV} α_i * x[i]) / |HV|   (if HV is non-empty)
                   L_low  = (Σ_{i in LV} α_i * x[i]) / |LV|    (if LV is non-empty)
          5. Combine the local contributions using coefficients c1 and c2:
                   L = c1 * L_high + c2 * L_low
          6. Compute the final rotation angle for each qubit:
                   θ_j = 2π * λ * (G_j + L)
          7. Apply R_y rotations with the computed angles on each qubit.
          8. Apply a ring entanglement layer using Controlled-Z gates between adjacent qubits, closing the ring.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Step 1: Initialize with Hadamard gates on all qubits
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: Compute global contributions G_j for each qubit
        global_contributions = []
        for j in range(self.n_qubits):
            G_j = np.dot(self.F[j, :], x)
            global_contributions.append(G_j)

        # Step 3: Dynamically partition the features based on the threshold tau
        HV_indices = [i for i in range(self.total_features) if self.explained_variances[i] >= self.tau]
        LV_indices = [i for i in range(self.total_features) if self.explained_variances[i] < self.tau]

        # Step 4: Compute local contributions
        eps = 1e-10  # small constant to avoid division by zero

        if HV_indices:
            L_high = np.sum(self.alpha[HV_indices] * x[HV_indices]) / (len(HV_indices) + eps)
        else:
            L_high = 0.0

        if LV_indices:
            L_low = np.sum(self.alpha[LV_indices] * x[LV_indices]) / (len(LV_indices) + eps)
        else:
            L_low = 0.0

        # Combine local contributions using coefficients c1 and c2
        local_contribution = self.c1 * L_high + self.c2 * L_low

        # Step 5: For each qubit, compute the final rotation angle and apply RY rotation
        for j in range(self.n_qubits):
            angle = 2 * np.pi * self.lambda_calib * (global_contributions[j] + local_contribution)
            qml.RY(phi=angle, wires=[j])

        # Step 6: Apply ring entanglement using Controlled-Z gates between adjacent qubits
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring by entangling the last qubit with the first qubit
        qml.CZ(wires=[self.n_qubits - 1, 0])
