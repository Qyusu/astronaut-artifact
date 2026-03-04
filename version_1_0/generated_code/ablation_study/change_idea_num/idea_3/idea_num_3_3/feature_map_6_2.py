import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MADCalibratedDifferentialRotationWithVarianceOnlyBridgingFeatureMap(BaseFeatureMap):
    """MAD-Calibrated Differential Rotation with Variance-Only Bridging feature map.

    This feature map encodes an 80-dimensional PCA vector by partitioning it evenly into 10 blocks, each providing 8 features
    to a dedicated qubit. On each qubit, an 8-layer fixed rotation sequence is applied in the order:
      R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y.
    Each rotation angle is scaled by a fixed factor α₍j,k₎ that is derived from a robust statistic (such as the median
    absolute deviation) of the corresponding PCA component. These scaling factors are normalized into an optimal range
    to align with hardware calibration and mitigate cumulative gate errors.

    After the local encoding stage, a local ring of CNOT gates is applied to entangle adjacent qubits, capturing immediate
    local correlations. Then, a global bridging operator connects only those qubits for which the PCA-derived variance
    exceeds a predetermined threshold T that is defined as the 75th percentile of the variances plus a fixed noise margin δ.
    This ensures that only the most informative qubits participate in global entanglement, enhancing noise resilience
    in NISQ devices while maintaining a strictly non-trainable, linear encoding.

    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        scaling_factors (np.ndarray): A (n_qubits x 8) array of fixed scaling factors α₍j,k₎ for the rotation gates. If not
            provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
        pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA-derived variance for each qubit.
            If not provided, defaults to a linear spacing from 1.0 down to 0.1.
        delta (float): A fixed noise margin δ added to the 75th percentile to define the bridging threshold T. Default is 0.1.
    """
    def __init__(self, n_qubits: int = 10, scaling_factors: np.ndarray = None, pca_variances: np.ndarray = None, delta: float = 0.1) -> None:
        """Initialize the MAD-Calibrated Differential Rotation with Variance-Only Bridging feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            scaling_factors (np.ndarray): A (n_qubits x 8) array of fixed scaling factors. If None, defaults to tiling
                [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03] for each qubit.
            pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variances for each qubit.
                If None, defaults to np.linspace(1.0, 0.1, n_qubits).
            delta (float): Fixed noise margin added to the 75th percentile to define the bridging threshold. Default is 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8  # 80 features evenly divided among qubits

        # Set scaling factors
        if scaling_factors is None:
            default_factors = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
            self.scaling_factors = np.tile(default_factors, (n_qubits, 1))
        else:
            scaling_factors = np.array(scaling_factors)
            if scaling_factors.ndim == 1:
                if scaling_factors.shape[0] != 8:
                    raise ValueError(f"If 1D, scaling_factors must have length 8, but got {scaling_factors.shape[0]}")
                self.scaling_factors = np.tile(scaling_factors, (n_qubits, 1))
            elif scaling_factors.ndim == 2:
                if scaling_factors.shape != (n_qubits, self.features_per_qubit):
                    raise ValueError(f"scaling_factors must have shape ({n_qubits}, 8), but got {scaling_factors.shape}")
                self.scaling_factors = scaling_factors
            else:
                raise ValueError("scaling_factors must be either a 1D or 2D array")

        # Set PCA variances
        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            pca_variances = np.array(pca_variances)
            if pca_variances.ndim != 1 or pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must be a 1D array of length {n_qubits}")
            self.pca_variances = pca_variances

        self.delta = delta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The circuit is constructed in three stages:
          1. Local Encoding: The 80-dimensional input x is partitioned into 10 blocks of 8 features. On qubit j, the following
             rotations are applied in order:
                R_Y(α₍j,1₎ * x[8*j + 0])
                R_Z(α₍j,2₎ * x[8*j + 1])
                R_Y(α₍j,3₎ * x[8*j + 2])
                R_Z(α₍j,4₎ * x[8*j + 3])
                R_X(α₍j,5₎ * x[8*j + 4])
                R_Y(α₍j,6₎ * x[8*j + 5])
                R_Z(α₍j,7₎ * x[8*j + 6])
                R_Y(α₍j,8₎ * x[8*j + 7])
          2. Local Ring Entanglement: Apply CNOT gates between each qubit and its neighbor (with wrap-around).
          3. Global Bridging: Compute the threshold T as the 75th percentile of the pca_variances plus delta.
             Then, select the qubits with variance greater than T, and if at least two exist, designate the qubit
             with the highest variance among them as the hub. Connect the hub to every other selected qubit via a
             CNOT gate.

        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")

        # Stage 1: Local Encoding
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            qml.RY(phi=self.scaling_factors[j, 0] * x[base + 0], wires=[j])
            qml.RZ(phi=self.scaling_factors[j, 1] * x[base + 1], wires=[j])
            qml.RY(phi=self.scaling_factors[j, 2] * x[base + 2], wires=[j])
            qml.RZ(phi=self.scaling_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.scaling_factors[j, 4] * x[base + 4], wires=[j])
            qml.RY(phi=self.scaling_factors[j, 5] * x[base + 5], wires=[j])
            qml.RZ(phi=self.scaling_factors[j, 6] * x[base + 6], wires=[j])
            qml.RY(phi=self.scaling_factors[j, 7] * x[base + 7], wires=[j])

        # Stage 2: Local Ring Entanglement
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

        # Stage 3: Global Bridging
        # Compute threshold T = 75th percentile of pca_variances + delta
        T = np.percentile(self.pca_variances, 75) + self.delta
        selected = [j for j in range(self.n_qubits) if self.pca_variances[j] > T]
        if len(selected) >= 2:
            hub = max(selected, key=lambda j: self.pca_variances[j])
            for j in selected:
                if j != hub:
                    qml.CNOT(wires=[hub, j])
