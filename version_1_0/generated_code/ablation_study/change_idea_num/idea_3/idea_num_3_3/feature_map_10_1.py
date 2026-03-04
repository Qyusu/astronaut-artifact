import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveTwoLayerEncodingWithClusterSpecificBridgingFeatureMap(BaseFeatureMap):
    """Adaptive Two-Layer Encoding with Cluster-Specific Bridging feature map.

    This feature map encodes an 80-dimensional PCA-reduced (and normalized) input by splitting it evenly into 10 blocks,
    each of 8 features, and mapping each block to a distinct qubit. On each qubit, two successive fixed rotation layers
    are applied. The first encoding layer (U₁^(j)(x)) applies the 8-gate sequence:

      R_Y(α₍j,1₎ * x[8*j+0]),
      R_Z(α₍j,2₎ * x[8*j+1]),
      R_Y(α₍j,3₎ * x[8*j+2]),
      R_Z(α₍j,4₎ * x[8*j+3]),
      R_X(α₍j,5₎ * x[8*j+4]),
      R_Y(α₍j,6₎ * x[8*j+5]),
      R_Z(α₍j,7₎ * x[8*j+6]),
      R_Y(α₍j,8₎ * x[8*j+7]).

    The second encoding layer (U₂^(j)(x)) applies a complementary sequence with swapped gate order:

      R_Z(β₍j,1₎ * x[8*j+0]),
      R_Y(β₍j,2₎ * x[8*j+1]),
      R_Z(β₍j,3₎ * x[8*j+2]),
      R_Y(β₍j,4₎ * x[8*j+3]),
      R_X(β₍j,5₎ * x[8*j+4]),
      R_Z(β₍j,6₎ * x[8*j+5]),
      R_Y(β₍j,7₎ * x[8*j+6]),
      R_Z(β₍j,8₎ * x[8*j+7]).

    The scaling factors (α and β) are fixed and derived from robust statistics (e.g., using a combination of MAD and IQR)
    on the PCA outputs. After these rotations, a local ring entanglement operator U_ring is applied via a ring of CNOT gates
    connecting each qubit with its neighbor. Finally, the qubits are deterministically clustered based on their PCA variances.
    By default, the clustering is performed by partitioning the qubits into two groups using the median variance.
    The qubit with the highest variance in each cluster (the hub) is then connected via a CNOT gate, forming the global
    bridging operator U_bridge^(cluster). If the clustering does not yield two groups, a fallback strategy connects the
    qubit with the highest overall variance to all others.

    Overall, the state is prepared as:

      |Φ(x)⟩ = U_bridge^(cluster) · U_ring · (⊗₍j=1₎¹⁰ [U₂^(j)(x) · U₁^(j)(x)]) |0⟩^(⊗10).
    
    Attributes:
      - n_qubits (int): Number of qubits (default: 10).
      - features_per_qubit (int): Number of features per qubit (fixed at 8).
      - alpha_factors (np.ndarray): An (n_qubits x 8) array of scaling factors for the first rotation layer U₁^(j)(x).
            If not provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - beta_factors (np.ndarray): An (n_qubits x 8) array of scaling factors for the second rotation layer U₂^(j)(x).
            If not provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance for each qubit.
            If not provided, defaults to np.linspace(1.0, 0.1, n_qubits).
    """
    def __init__(self, n_qubits: int = 10,
                 alpha_factors: np.ndarray = None,
                 beta_factors: np.ndarray = None,
                 pca_variances: np.ndarray = None) -> None:
        """Initialize the Adaptive Two-Layer Encoding with Cluster-Specific Bridging feature map.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha_factors (np.ndarray): (n_qubits x 8) array of scaling factors for U₁^(j)(x).
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            beta_factors (np.ndarray): (n_qubits x 8) array of scaling factors for U₂^(j)(x).
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            pca_variances (np.ndarray): 1D array of length n_qubits representing the PCA variance for each qubit.
                If None, defaults to np.linspace(1.0, 0.1, n_qubits).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8

        # Initialize alpha_factors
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

        # Initialize beta_factors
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

        # Initialize PCA variances
        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            pca_variances = np.array(pca_variances)
            if pca_variances.ndim != 1 or pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must be a 1D array of length {n_qubits}")
            self.pca_variances = pca_variances

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The circuit performs the following operations:
          1. For each qubit j, partition the input x into a block of 8 features and apply the two rotation layers sequentially:
             U₁^(j)(x) (using alpha_factors) followed by U₂^(j)(x) (using beta_factors).
          2. Apply a local ring entanglement operator U_ring by placing CNOT gates between each qubit j and (j+1) mod n_qubits.
          3. Determine clusters of qubits based on PCA variances by computing the median value. Let cluster1 be the set of qubits
             with variance >= median, and cluster2 those with variance < median.
          4. For global bridging, if both clusters are non-empty, choose hub1 = argmax_{j in cluster1} pca_variances[j] and
             hub2 = argmax_{j in cluster2} pca_variances[j], then apply a CNOT gate from hub1 to hub2. If one cluster is empty,
             designate the qubit with maximum overall variance as the hub and connect it to all other qubits.
        
        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")
        
        # Stage 1: Two-Layer Encoding
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            # First rotation sequence U₁^(j)(x)
            qml.RY(phi=self.alpha_factors[j, 0] * x[base + 0], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 1] * x[base + 1], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 2] * x[base + 2], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.alpha_factors[j, 4] * x[base + 4], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 5] * x[base + 5], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 6] * x[base + 6], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 7] * x[base + 7], wires=[j])
            
            # Second rotation sequence U₂^(j)(x)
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
        
        # Stage 3: Global Bridging U_bridge^(cluster)
        median_var = np.median(self.pca_variances)
        cluster1 = [j for j in range(self.n_qubits) if self.pca_variances[j] >= median_var]
        cluster2 = [j for j in range(self.n_qubits) if self.pca_variances[j] < median_var]
        if cluster1 and cluster2:
            hub1 = max(cluster1, key=lambda j: self.pca_variances[j])
            hub2 = max(cluster2, key=lambda j: self.pca_variances[j])
            qml.CNOT(wires=[hub1, hub2])
        else:
            hub = int(np.argmax(self.pca_variances))
            for j in range(self.n_qubits):
                if j != hub:
                    qml.CNOT(wires=[hub, j])
