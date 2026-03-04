import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class VarianceWeightedMultiStageRotationWithExtendedGlobalBridgingFeatureMap(BaseFeatureMap):
    """Variance Weighted Multi-Stage Rotation with Extended Global Bridging feature map.

    This feature map processes an 80-dimensional input (after PCA) by partitioning it into 10 groups of 8 features so that
    each qubit encodes a complete block of data. For every qubit, an 8-layer rotation sequence is applied in the following
    order:
      R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y.
    The rotation angles are computed as the product of the corresponding input feature and a fixed scaling factor.
    These scaling factors (α₁, α₂, …, α₈) are pre-assigned based on PCA-derived variance contributions and are normalized
    relative to the maximum variance observed among the qubits.

    The entanglement stage is performed in two parts:
      1. A local ring entanglement (U_ring) is applied using CNOT gates between adjacent qubits (in a ring topology),
         capturing immediate neighbor interactions.
      2. An extended global bridging layer (U_bridge^ext) is then applied. This layer connects qubits that are determined
         to have high variance and/or strong pairwise correlations (as indicated by a precomputed correlation matrix
         above a preset threshold). In addition, the qubit with the highest PCA variance (hub) is connected to all others.

    Overall, the circuit is constructed as follows:

      |Φ(x)⟩ = U_bridge^ext · U_ring · ⨂₍ⱼ₌₁₎¹⁰ [
                  R_Y(α₁ · x_{8(j-1)+1}) · R_Z(α₂ · x_{8(j-1)+2}) · R_Y(α₃ · x_{8(j-1)+3}) ·
                  R_Z(α₄ · x_{8(j-1)+4}) · R_X(α₅ · x_{8(j-1)+5}) · R_Y(α₆ · x_{8(j-1)+6}) ·
                  R_Z(α₇ · x_{8(j-1)+7}) · R_Y(α₈ · x_{8(j-1)+8})
                ] |0⟩^(⊗10).

    Attributes:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factors (np.ndarray): A 1D array of 8 fixed scaling factors [α₁, …, α₈].
          Default is set to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance for each qubit.
          These values are used both for normalizing the scaling factors and for selecting bridging hubs.
          Default is a linear spacing from 1.0 to 0.1.
      - correlation_matrix (np.ndarray or None): Optional precomputed classical correlation matrix of shape (n_qubits, n_qubits).
          If provided, qubit pairs with correlation values above bridge_threshold will be bridged.
      - bridge_threshold (float): Threshold for correlation values to establish bridging connections.
          Default is 0.8.
    """

    def __init__(self, n_qubits: int = 10,
                 scaling_factors: np.ndarray = None,
                 pca_variances: np.ndarray = None,
                 correlation_matrix: np.ndarray = None,
                 bridge_threshold: float = 0.8) -> None:
        """Initialize the Variance Weighted Multi-Stage Rotation with Extended Global Bridging feature map.

        Args:
            n_qubits (int): Number of qubits (default is 10).
            scaling_factors (np.ndarray): A 1D array of 8 scaling factors. If None, defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            pca_variances (np.ndarray): A 1D array of length n_qubits for PCA variances. If None, defaults to np.linspace(1.0, 0.1, n_qubits).
            correlation_matrix (np.ndarray): Optional (n_qubits x n_qubits) correlation matrix for extended bridging.
            bridge_threshold (float): Threshold for correlation-based bridging (default is 0.8).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8  # 80 features divided among 10 qubits

        if scaling_factors is None:
            self.scaling_factors = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
        else:
            if scaling_factors.shape[0] != 8:
                raise ValueError(f"scaling_factors must be of length 8, but got length {scaling_factors.shape[0]}")
            self.scaling_factors = scaling_factors

        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, self.n_qubits)
        else:
            if pca_variances.shape[0] != self.n_qubits:
                raise ValueError(f"pca_variances must have length {self.n_qubits}, but got {pca_variances.shape[0]}")
            self.pca_variances = pca_variances

        self.correlation_matrix = correlation_matrix  # Can be None
        self.bridge_threshold = bridge_threshold

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Variance Weighted Multi-Stage Rotation with Extended Global Bridging feature map.

        The circuit execution consists of three stages:
          1. Local Encoding: The 80-dimensional input is partitioned into 10 blocks of 8 features. For each qubit j,
             an 8-layer rotation sequence is applied in the following order:
               R_Y(α₁ * x[8*j]),
               R_Z(α₂ * x[8*j+1]),
               R_Y(α₃ * x[8*j+2]),
               R_Z(α₄ * x[8*j+3]),
               R_X(α₅ * x[8*j+4]),
               R_Y(α₆ * x[8*j+5]),
               R_Z(α₇ * x[8*j+6]),
               R_Y(α₈ * x[8*j+7]).
             Each scaling factor is normalized by the maximum PCA variance observed for additional weighting.

          2. Local Ring Entanglement (U_ring): A ring of CNOT gates connects each qubit to its neighbor (with wrap-around),
             facilitating local interactions.

          3. Extended Global Bridging (U_bridge^ext):
             - If a correlation matrix is provided, for each pair of qubits (i, j) with i < j, a CNOT gate is applied if
               the correlation value is above the bridge_threshold.
             - Additionally, the qubit with the highest PCA variance (hub) is connected via CNOT gates to all other qubits.

        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")

        # Normalize scaling factors relative to the maximum PCA variance
        max_variance = np.max(self.pca_variances)

        # Stage 1: Local Encoding
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            # Compute effective scaling for qubit j
            weight = self.pca_variances[j] / max_variance
            # Apply rotations in order:
            # Rotation 1: R_Y
            qml.RY(phi=(self.scaling_factors[0] * weight) * x[base + 0], wires=[j])
            # Rotation 2: R_Z
            qml.RZ(phi=(self.scaling_factors[1] * weight) * x[base + 1], wires=[j])
            # Rotation 3: R_Y
            qml.RY(phi=(self.scaling_factors[2] * weight) * x[base + 2], wires=[j])
            # Rotation 4: R_Z
            qml.RZ(phi=(self.scaling_factors[3] * weight) * x[base + 3], wires=[j])
            # Rotation 5: R_X
            qml.RX(phi=(self.scaling_factors[4] * weight) * x[base + 4], wires=[j])
            # Rotation 6: R_Y
            qml.RY(phi=(self.scaling_factors[5] * weight) * x[base + 5], wires=[j])
            # Rotation 7: R_Z
            qml.RZ(phi=(self.scaling_factors[6] * weight) * x[base + 6], wires=[j])
            # Rotation 8: R_Y
            qml.RY(phi=(self.scaling_factors[7] * weight) * x[base + 7], wires=[j])

        # Stage 2: Local Ring Entanglement (U_ring)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

        # Stage 3: Extended Global Bridging (U_bridge^ext)
        # If a correlation matrix is provided, add bridging based on strong pairwise correlations
        if self.correlation_matrix is not None:
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    if self.correlation_matrix[i, j] >= self.bridge_threshold:
                        qml.CNOT(wires=[i, j])

        # Always add hub bridging: connect the qubit with the highest PCA variance to all others
        hub = int(np.argmax(self.pca_variances))
        for j in range(self.n_qubits):
            if j != hub:
                qml.CNOT(wires=[hub, j])
