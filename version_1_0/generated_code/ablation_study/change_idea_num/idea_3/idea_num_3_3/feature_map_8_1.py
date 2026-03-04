import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TripleLayerStackedEncodingWithFourierMixingFeatureMap(BaseFeatureMap):
    """
    Triple-Layer Stacked Encoding with Fourier Mixing feature map.
    
    This quantum feature map implements a multiscale encoding strategy in which the 80-dimensional PCA-reduced
    input is evenly partitioned into 10 blocks (8 features per qubit). Three sequential encoding layers are applied
    on each qubit with fixed, non-trainable rotation sequences and scaling factors determined by robust
    statistics (e.g., MAD and IQR). The three layers are defined as follows:

      U₁^(j)(x) = R_Y(α_{j,1} * x[8*j+0]) ·
                   R_Z(α_{j,2} * x[8*j+1]) ·
                   R_Y(α_{j,3} * x[8*j+2]) ·
                   R_Z(α_{j,4} * x[8*j+3]) ·
                   R_X(α_{j,5} * x[8*j+4]) ·
                   R_Y(α_{j,6} * x[8*j+5]) ·
                   R_Z(α_{j,7} * x[8*j+6]) ·
                   R_Y(α_{j,8} * x[8*j+7])

      U₂^(j)(x) = R_Z(β_{j,1} * x[8*j+0]) ·
                   R_Y(β_{j,2} * x[8*j+1]) ·
                   R_Z(β_{j,3} * x[8*j+2]) ·
                   R_Y(β_{j,4} * x[8*j+3]) ·
                   R_X(β_{j,5} * x[8*j+4]) ·
                   R_Z(β_{j,6} * x[8*j+5]) ·
                   R_Y(β_{j,7} * x[8*j+6]) ·
                   R_Z(β_{j,8} * x[8*j+7])

      U₃^(j)(x) = R_Y(γ_{j,1} * x[8*j+0]) ·
                   R_Z(γ_{j,2} * x[8*j+1]) ·
                   R_Y(γ_{j,3} * x[8*j+2]) ·
                   R_Z(γ_{j,4} * x[8*j+3]) ·
                   R_X(γ_{j,5} * x[8*j+4]) ·
                   R_Y(γ_{j,6} * x[8*j+5]) ·
                   R_Z(γ_{j,7} * x[8*j+6]) ·
                   R_Y(γ_{j,8} * x[8*j+7])

    After encoding, a local ring entanglement U_ring is applied by entangling adjacent qubits in a ring topology.
    Global feature interactions are further enhanced by a bridging operator U_bridge which connects the clusters
    of qubits determined by PCA variance (by default, qubits 0-4 and 5-9, with the highest variance qubit in each
    cluster chosen as the hub, and a bridging CNOT applied between the hubs). Finally, a fixed Fourier transform
    operator U_FT (implemented via QFT) is applied to mix the global feature amplitudes.

    The overall unitary is given by:
      |Φ(x)⟩ = U_FT · U_bridge · U_ring · (⊗_{j=1}^{10} [ U₃^(j)(x)·U₂^(j)(x)·U₁^(j)(x) ]) |0⟩^(⊗10).
    
    All scaling factors are non-trainable and determined offline via robust statistical methods.
    
    Attributes:
      - n_qubits (int): Number of qubits (default: 10).
      - features_per_qubit (int): Fixed at 8.
      - alpha_factors (np.ndarray): (n_qubits x 8) scaling factors for U₁^(j)(x). Default: each row is
            [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - beta_factors (np.ndarray): (n_qubits x 8) scaling factors for U₂^(j)(x). Default: same as alpha_factors.
      - gamma_factors (np.ndarray): (n_qubits x 8) scaling factors for U₃^(j)(x). Default: same as alpha_factors.
      - pca_variances (np.ndarray): 1D array of length n_qubits representing PCA variances. Default: np.linspace(1.0, 0.1, n_qubits).
    """

    def __init__(self, n_qubits: int = 10,
                 alpha_factors: np.ndarray = None,
                 beta_factors: np.ndarray = None,
                 gamma_factors: np.ndarray = None,
                 pca_variances: np.ndarray = None) -> None:
        """
        Initialize the Triple-Layer Stacked Encoding with Fourier Mixing feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha_factors (np.ndarray): (n_qubits x 8) scaling factors for the first rotation sequence U₁^(j)(x).
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            beta_factors (np.ndarray): (n_qubits x 8) scaling factors for the second rotation sequence U₂^(j)(x).
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            gamma_factors (np.ndarray): (n_qubits x 8) scaling factors for the third rotation sequence U₃^(j)(x).
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            pca_variances (np.ndarray): 1D array of length n_qubits representing PCA variances per qubit.
                If None, defaults to np.linspace(1.0, 0.1, n_qubits).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)

        self.n_qubits = n_qubits
        self.features_per_qubit = 8

        # Initialize alpha factors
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

        # Initialize beta factors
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

        # Initialize gamma factors
        if gamma_factors is None:
            default_gamma = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
            self.gamma_factors = np.tile(default_gamma, (n_qubits, 1))
        else:
            gamma_factors = np.array(gamma_factors)
            if gamma_factors.ndim == 1:
                if gamma_factors.shape[0] != 8:
                    raise ValueError(f"If 1D, gamma_factors must have length 8, but got {gamma_factors.shape[0]}")
                self.gamma_factors = np.tile(gamma_factors, (n_qubits, 1))
            elif gamma_factors.ndim == 2:
                if gamma_factors.shape != (n_qubits, self.features_per_qubit):
                    raise ValueError(f"gamma_factors must have shape ({n_qubits}, 8), but got {gamma_factors.shape}")
                self.gamma_factors = gamma_factors
            else:
                raise ValueError("gamma_factors must be either a 1D or 2D array")

        # Initialize PCA variances
        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            pca_variances = np.array(pca_variances)
            if pca_variances.ndim != 1 or pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must be a 1D array of length {n_qubits}")
            self.pca_variances = pca_variances

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Triple-Layer Stacked Encoding with Fourier Mixing feature map.
        
        The circuit is organized in the following stages:
          1. First Encoding Layer U₁^(j)(x): For each qubit j, apply the rotation sequence using alpha_factors:
                R_Y(α_{j,1} * x[8*j+0])
                R_Z(α_{j,2} * x[8*j+1])
                R_Y(α_{j,3} * x[8*j+2])
                R_Z(α_{j,4} * x[8*j+3])
                R_X(α_{j,5} * x[8*j+4])
                R_Y(α_{j,6} * x[8*j+5])
                R_Z(α_{j,7} * x[8*j+6])
                R_Y(α_{j,8} * x[8*j+7])
          2. Second Encoding Layer U₂^(j)(x): For each qubit j, apply the rotation sequence using beta_factors:
                R_Z(β_{j,1} * x[8*j+0])
                R_Y(β_{j,2} * x[8*j+1])
                R_Z(β_{j,3} * x[8*j+2])
                R_Y(β_{j,4} * x[8*j+3])
                R_X(β_{j,5} * x[8*j+4])
                R_Z(β_{j,6} * x[8*j+5])
                R_Y(β_{j,7} * x[8*j+6])
                R_Z(β_{j,8} * x[8*j+7])
          3. Third Encoding Layer U₃^(j)(x): For each qubit j, apply the rotation sequence using gamma_factors:
                R_Y(γ_{j,1} * x[8*j+0])
                R_Z(γ_{j,2} * x[8*j+1])
                R_Y(γ_{j,3} * x[8*j+2])
                R_Z(γ_{j,4} * x[8*j+3])
                R_X(γ_{j,5} * x[8*j+4])
                R_Y(γ_{j,6} * x[8*j+5])
                R_Z(γ_{j,7} * x[8*j+6])
                R_Y(γ_{j,8} * x[8*j+7])
          4. Local Ring Entanglement U_ring: Apply a CNOT between each qubit j and its neighbor (j+1 mod n_qubits).
          5. Global Bridging U_bridge: Partition qubits into two clusters (default: first half and second half) based on their PCA variances,
             then identify the qubit with maximum variance in each cluster (hub), and apply a CNOT connecting the hubs.
          6. Global Fourier Transform U_FT: Apply QFT on all qubits for global mixing.
        
        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")
        
        # Stage 1: First Encoding Layer U₁^(j)(x)
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            qml.RY(phi=self.alpha_factors[j, 0] * x[base + 0], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 1] * x[base + 1], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 2] * x[base + 2], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.alpha_factors[j, 4] * x[base + 4], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 5] * x[base + 5], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 6] * x[base + 6], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 7] * x[base + 7], wires=[j])
        
        # Stage 2: Second Encoding Layer U₂^(j)(x)
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            qml.RZ(phi=self.beta_factors[j, 0] * x[base + 0], wires=[j])
            qml.RY(phi=self.beta_factors[j, 1] * x[base + 1], wires=[j])
            qml.RZ(phi=self.beta_factors[j, 2] * x[base + 2], wires=[j])
            qml.RY(phi=self.beta_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.beta_factors[j, 4] * x[base + 4], wires=[j])
            qml.RZ(phi=self.beta_factors[j, 5] * x[base + 5], wires=[j])
            qml.RY(phi=self.beta_factors[j, 6] * x[base + 6], wires=[j])
            qml.RZ(phi=self.beta_factors[j, 7] * x[base + 7], wires=[j])
        
        # Stage 3: Third Encoding Layer U₃^(j)(x)
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            qml.RY(phi=self.gamma_factors[j, 0] * x[base + 0], wires=[j])
            qml.RZ(phi=self.gamma_factors[j, 1] * x[base + 1], wires=[j])
            qml.RY(phi=self.gamma_factors[j, 2] * x[base + 2], wires=[j])
            qml.RZ(phi=self.gamma_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.gamma_factors[j, 4] * x[base + 4], wires=[j])
            qml.RY(phi=self.gamma_factors[j, 5] * x[base + 5], wires=[j])
            qml.RZ(phi=self.gamma_factors[j, 6] * x[base + 6], wires=[j])
            qml.RY(phi=self.gamma_factors[j, 7] * x[base + 7], wires=[j])
        
        # Stage 4: Local Ring Entanglement U_ring: Connect each qubit to its neighbor in a ring
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])
        
        # Stage 5: Global Bridging U_bridge: Partition qubits into two clusters (first half and second half)
        cluster1 = list(range(0, self.n_qubits // 2))
        cluster2 = list(range(self.n_qubits // 2, self.n_qubits))
        if cluster1 and cluster2:
            hub1 = cluster1[0]
            for j in cluster1:
                if self.pca_variances[j] > self.pca_variances[hub1]:
                    hub1 = j
            hub2 = cluster2[0]
            for j in cluster2:
                if self.pca_variances[j] > self.pca_variances[hub2]:
                    hub2 = j
            qml.CNOT(wires=[hub1, hub2])
        else:
            hub = int(np.argmax(self.pca_variances))
            for j in range(self.n_qubits):
                if j != hub:
                    qml.CNOT(wires=[hub, j])
        
        # Stage 6: Global Fourier Transform U_FT: Apply QFT to all qubits
        qml.templates.QFT(wires=list(range(self.n_qubits)))
