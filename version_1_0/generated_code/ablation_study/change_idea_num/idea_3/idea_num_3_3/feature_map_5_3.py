import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ExtendedGlobalCorrelationFeatureMapViaDetailedScalingAndBridgingNetwork(BaseFeatureMap):
    """Extended Global Correlation Feature Map via Detailed Scaling and Bridging Network.

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning it evenly into 10 blocks,
    each of which is mapped to a dedicated qubit (10 qubits in total). For each qubit, an 8-layer rotation
    sequence is applied in the fixed order:
      R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y.
    Each rotation uses a fixed scaling factor that has been precomputed from PCA-derived variance
    contributions and refined through calibration methods to mitigate noise. In other words, for each qubit j,
    given its corresponding block x[8*j] ... x[8*j+7], the rotations are:

        R_Y(α₁ * x[8*j + 0])
        R_Z(α₂ * x[8*j + 1])
        R_Y(α₃ * x[8*j + 2])
        R_Z(α₄ * x[8*j + 3])
        R_X(α₅ * x[8*j + 4])
        R_Y(α₆ * x[8*j + 5])
        R_Z(α₇ * x[8*j + 6])
        R_Y(α₈ * x[8*j + 7])

    After the local encoding, a two-layer entanglement process is applied:
      1. A local ring entanglement (U_ring) is implemented via CNOT gates between each qubit and its
         nearest neighbor in a ring topology.
      2. An extended bridging network (U_bridge^net) is then applied. If a classical correlation matrix is provided,
         qubit pairs with correlation values above a preset threshold (e.g. using Spearman's rank correlation)
         are connected via CRZ gates; each such gate applies a rotation with an angle proportional to the excess
         correlation (i.e. β * (corr - threshold)).
         If no correlation matrix is provided, a default bridging is used which connects the qubit with the highest
         PCA variance (the hub) to all other qubits using a fixed CRZ rotation angle (β).

    The overall unitary operation is given by:

      |Φ(x)⟩ = U_bridge^net · U_ring · [ ⨂_{j=1}^{10} (R_Y(α₁ * x[8*j+0]) · R_Z(α₂ * x[8*j+1]) ·
                  R_Y(α₃ * x[8*j+2]) · R_Z(α₄ * x[8*j+3]) · R_X(α₅ * x[8*j+4]) ·
                  R_Y(α₆ * x[8*j+5]) · R_Z(α₇ * x[8*j+6]) · R_Y(α₈ * x[8*j+7])) ] |0⟩^(⊗10).

    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        scaling_factors (np.ndarray): Either a 1D array of length 8 (which will be tiled for all qubits) or a
            2D array of shape (n_qubits, 8) containing the fixed scaling factors [α₁, …, α₈].
            Default is [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03] tiled for each qubit.
        pca_variances (np.ndarray): A 1D array of length n_qubits representing PCA variance contributions for each qubit.
            Default is np.linspace(1.0, 0.1, n_qubits).
        correlation_matrix (np.ndarray or None): Optional classical correlation matrix (shape (n_qubits, n_qubits))
            evaluated (e.g., via Spearman’s rank correlation) over the PCA features. If provided, it is used for
            establishing bridging connections.
        bridge_threshold (float): Threshold value such that only qubit pairs with correlation above this value
            are bridged. Default is 0.8.
        beta (float): Fixed scaling factor applied to the excess correlation (corr - threshold) when computing
            the bridging gate rotation angle. Default is 0.5.
    """

    def __init__(self, n_qubits: int = 10, 
                 scaling_factors: np.ndarray = None, 
                 pca_variances: np.ndarray = None, 
                 correlation_matrix: np.ndarray = None, 
                 bridge_threshold: float = 0.8, 
                 beta: float = 0.5) -> None:
        """Initialize the Extended Global Correlation Feature Map via Detailed Scaling and Bridging Network.
        
        Args:
            n_qubits (int): Number of qubits. Defaults to 10.
            scaling_factors (np.ndarray): A 1D array of length 8 or a (n_qubits x 8) array of scaling factors.
                If None, defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03] tiled for all qubits.
            pca_variances (np.ndarray): A 1D array of length n_qubits with PCA variance values for each qubit.
                If None, defaults to np.linspace(1.0, 0.1, n_qubits).
            correlation_matrix (np.ndarray): Optional (n_qubits x n_qubits) correlation matrix for bridging gates.
            bridge_threshold (float): Correlation threshold for bridging gates. Default is 0.8.
            beta (float): Scaling factor for the excess correlation in bridging gates. Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8  # 80 features divided evenly among qubits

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
                    raise ValueError(f"scaling_factors must have shape ({n_qubits}, {self.features_per_qubit}), but got {scaling_factors.shape}")
                self.scaling_factors = scaling_factors
            else:
                raise ValueError("scaling_factors must be either 1D or 2D array")

        # Set PCA variances
        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            pca_variances = np.array(pca_variances)
            if pca_variances.ndim != 1 or pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must be a 1D array of length {n_qubits}")
            self.pca_variances = pca_variances

        self.correlation_matrix = correlation_matrix  # Can be None or an array of shape (n_qubits, n_qubits)
        self.bridge_threshold = bridge_threshold
        self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the extended global correlation feature map.
        
        The circuit is constructed in three stages:
          1. Local Encoding: Partition the 80-dimensional input into 10 blocks of 8 features. On each qubit j, apply
             the following 8 rotations in order:
               R_Y(α₁ * x[8*j + 0]), R_Z(α₂ * x[8*j + 1]), R_Y(α₃ * x[8*j + 2]), R_Z(α₄ * x[8*j + 3]),
               R_X(α₅ * x[8*j + 4]), R_Y(α₆ * x[8*j + 5]), R_Z(α₇ * x[8*j + 6]), R_Y(α₈ * x[8*j + 7]).
          2. Local Ring Entanglement (U_ring): Apply CNOT gates between each qubit and its neighbor (with wrap-around).
          3. Extended Global Bridging Network (U_bridge^net):
             If a correlation matrix is provided, for each pair (i, j) with i < j, if the correlation value is
             greater than bridge_threshold, compute the excess (corr - bridge_threshold) and apply a CRZ gate with
             angle = beta * (corr - bridge_threshold) on qubits [i, j].
             Otherwise, identify the qubit with the highest PCA variance and connect it to all other qubits using a CRZ
             gate with a fixed angle beta.
        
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

        # Stage 2: Local Ring Entanglement (U_ring)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

        # Stage 3: Extended Global Bridging (U_bridge^net)
        if self.correlation_matrix is not None:
            # For each pair (i, j) with i < j, if correlation >= bridge_threshold, apply a CRZ gate
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    corr = self.correlation_matrix[i, j]
                    if corr >= self.bridge_threshold:
                        excess = corr - self.bridge_threshold
                        angle = self.beta * excess
                        qml.CRZ(phi=angle, wires=[i, j])
        else:
            # Fallback: Identify the qubit with the highest PCA variance and bridge to all others
            hub = int(np.argmax(self.pca_variances))
            for j in range(self.n_qubits):
                if j != hub:
                    qml.CRZ(phi=self.beta, wires=[hub, j])
