import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SelectiveTwoLayerEncodingWithTargetedBridgingFeatureMap(BaseFeatureMap):
    """Selective Two-Layer Encoding with Targeted Bridging feature map.

    This feature map encodes an 80-dimensional PCA-reduced and normalized input by partitioning it evenly
    into 10 blocks (8 features per qubit). Each qubit is processed sequentially through two fixed rotation layers:

      U₁^(j)(x) = R_Y(α_{j,1} * x[8*j + 0]) ·
                   R_Z(α_{j,2} * x[8*j + 1]) ·
                   R_Y(α_{j,3} * x[8*j + 2]) ·
                   R_Z(α_{j,4} * x[8*j + 3]) ·
                   R_X(α_{j,5} * x[8*j + 4]) ·
                   R_Y(α_{j,6} * x[8*j + 5]) ·
                   R_Z(α_{j,7} * x[8*j + 6]) ·
                   R_Y(α_{j,8} * x[8*j + 7])

      U₂^(j)(x) = R_Z(β_{j,1} * x[8*j + 0]) ·
                   R_Y(β_{j,2} * x[8*j + 1]) ·
                   R_Z(β_{j,3} * x[8*j + 2]) ·
                   R_Y(β_{j,4} * x[8*j + 3]) ·
                   R_X(β_{j,5} * x[8*j + 4]) ·
                   R_Z(β_{j,6} * x[8*j + 5]) ·
                   R_Y(β_{j,7} * x[8*j + 6]) ·
                   R_Z(β_{j,8} * x[8*j + 7])

    The scaling factors α and β are fixed and derived from robust statistical measures (e.g., via MAD and IQR) applied
    to the normalized PCA output, ensuring a strictly linear encoding. After the two rotation layers are applied on each qubit,
    a local ring entanglement operator U_ring is implemented by applying a series of CNOT gates between adjacent qubits
    (with wrap-around). 

    Then, the qubits are clustered deterministically based on their PCA variance values. By default, the qubits are
    partitioned into two clusters using the median: one cluster contains all qubits whose PCA variance is greater than or
    equal to the median, and the other contains the rest. Within each cluster, the qubit with the highest variance is
    designated as the hub. The bridging operator U_bridge^(cluster) connects these hubs via a CNOT gate, thus
    integrating the most discriminative global features.

    The overall unitary is given by:
      |Φ(x)⟩ = U_bridge^(cluster) · U_ring · ( ⨂_{j=1}^{10} [ U₂^(j)(x) · U₁^(j)(x) ] ) |0⟩^(⊗10).

    Attributes:
      n_qubits (int): Number of qubits (default: 10).
      features_per_qubit (int): Number of features per qubit, fixed at 8.
      alpha_factors (np.ndarray): An (n_qubits x 8) array of scaling factors for the first rotation layer U₁^(j)(x).
          If None, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      beta_factors (np.ndarray): An (n_qubits x 8) array of scaling factors for the second rotation layer U₂^(j)(x).
          If None, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance for each qubit.
          If None, defaults to np.linspace(1.0, 0.1, n_qubits).
      v_thresh (float): The fixed variance threshold for bridging, used to select high-variance qubits for
          global integration. Default is 0.8.
    """

    def __init__(self, n_qubits: int = 10,
                 alpha_factors: np.ndarray = None,
                 beta_factors: np.ndarray = None,
                 pca_variances: np.ndarray = None,
                 v_thresh: float = 0.8) -> None:
        """Initialize the Selective Two-Layer Encoding with Targeted Bridging feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha_factors (np.ndarray): An (n_qubits x 8) array of scaling factors for the first rotation layer U₁^(j)(x).
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            beta_factors (np.ndarray): An (n_qubits x 8) array of scaling factors for the second rotation layer U₂^(j)(x).
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance for each qubit.
                If None, defaults to np.linspace(1.0, 0.1, n_qubits).
            v_thresh (float): The variance threshold for selecting qubits for global bridging. Default is 0.8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8
        self.v_thresh = v_thresh

        # Set default alpha_factors if not provided
        if alpha_factors is None:
            default_alpha = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
            self.alpha_factors = np.tile(default_alpha, (n_qubits, 1))
        else:
            alpha_factors = np.array(alpha_factors)
            if alpha_factors.ndim == 1:
                if alpha_factors.shape[0] != 8:
                    raise ValueError(f"If 1D, alpha_factors must have length 8, but got {alpha_factors.shape[0]}")
                self.alpha_factors = np.tile(alpha_factors, (n_qubits, 1))
            elif alpha_factors.ndim == 2:
                if alpha_factors.shape != (n_qubits, self.features_per_qubit):
                    raise ValueError(f"alpha_factors must have shape ({n_qubits}, 8), but got {alpha_factors.shape}")
                self.alpha_factors = alpha_factors
            else:
                raise ValueError("alpha_factors must be either a 1D or 2D array")

        # Set default beta_factors if not provided
        if beta_factors is None:
            default_beta = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
            self.beta_factors = np.tile(default_beta, (n_qubits, 1))
        else:
            beta_factors = np.array(beta_factors)
            if beta_factors.ndim == 1:
                if beta_factors.shape[0] != 8:
                    raise ValueError(f"If 1D, beta_factors must have length 8, but got {beta_factors.shape[0]}")
                self.beta_factors = np.tile(beta_factors, (n_qubits, 1))
            elif beta_factors.ndim == 2:
                if beta_factors.shape != (n_qubits, self.features_per_qubit):
                    raise ValueError(f"beta_factors must have shape ({n_qubits}, 8), but got {beta_factors.shape}")
                self.beta_factors = beta_factors
            else:
                raise ValueError("beta_factors must be either a 1D or 2D array")

        # Set default PCA variances if not provided
        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            pca_variances = np.array(pca_variances)
            if pca_variances.ndim != 1 or pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must be a 1D array of length {n_qubits}")
            self.pca_variances = pca_variances

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Selective Two-Layer Encoding with Targeted Bridging feature map.
        
        The circuit executes the following operations in order:
          1. Local Encoding: For each qubit j, the input block (of 8 features) is processed by first applying U₁^(j)(x)
             using the sequence: R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y with scaling factors from alpha_factors, then
             applying U₂^(j)(x) using the sequence: R_Z, R_Y, R_Z, R_Y, R_X, R_Z, R_Y, R_Z with scaling factors from beta_factors.
          2. Local Ring Entanglement (U_ring): A ring of CNOT gates is applied between each pair of adjacent qubits
             (with wrap-around) to capture strong local correlations.
          3. Global Bridging (U_bridge^(sel)): The qubits are partitioned into two clusters based on the median of
             pca_variances. The qubits with variance above a fixed threshold v_thresh are selected; if at least two
             are selected, the qubit with the maximum variance among them is designated as the hub, and CNOT gates
             are applied from the hub to each of the other selected qubits. If no such split occurs, the qubit with the
             highest variance is connected to all others.

        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")
        
        # Stage 1: Local Encoding
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            # Apply first rotation sequence U₁^(j)(x)
            qml.RY(phi=self.alpha_factors[j, 0] * x[base + 0], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 1] * x[base + 1], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 2] * x[base + 2], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.alpha_factors[j, 4] * x[base + 4], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 5] * x[base + 5], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 6] * x[base + 6], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 7] * x[base + 7], wires=[j])
            
            # Apply second rotation sequence U₂^(j)(x)
            qml.RZ(phi=self.beta_factors[j, 0] * x[base + 0], wires=[j])
            qml.RY(phi=self.beta_factors[j, 1] * x[base + 1], wires=[j])
            qml.RZ(phi=self.beta_factors[j, 2] * x[base + 2], wires=[j])
            qml.RY(phi=self.beta_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.beta_factors[j, 4] * x[base + 4], wires=[j])
            qml.RZ(phi=self.beta_factors[j, 5] * x[base + 5], wires=[j])
            qml.RY(phi=self.beta_factors[j, 6] * x[base + 6], wires=[j])
            qml.RZ(phi=self.beta_factors[j, 7] * x[base + 7], wires=[j])
        
        # Stage 2: Local Ring Entanglement U_ring
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])
        
        # Stage 3: Global Bridging U_bridge^(sel)
        # Partition qubits into two clusters based on the median of pca_variances
        median_var = np.median(self.pca_variances)
        cluster1 = [j for j in range(self.n_qubits) if self.pca_variances[j] >= median_var]
        cluster2 = [j for j in range(self.n_qubits) if self.pca_variances[j] < median_var]
        
        # Select qubits with variance above the threshold v_thresh
        selected = [j for j in range(self.n_qubits) if self.pca_variances[j] >= self.v_thresh]
        if len(selected) >= 2:
            hub = max(selected, key=lambda j: self.pca_variances[j])
            for j in selected:
                if j != hub:
                    qml.CNOT(wires=[hub, j])
        else:
            # Fallback: if less than two qubits meet the threshold, use the qubit with maximum variance as hub
            hub = int(np.argmax(self.pca_variances))
            for j in range(self.n_qubits):
                if j != hub:
                    qml.CNOT(wires=[hub, j])
