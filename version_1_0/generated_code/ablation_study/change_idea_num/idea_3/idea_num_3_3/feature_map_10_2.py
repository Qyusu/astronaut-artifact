import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RetunedDualStageEncodingWithBalancedScalingFeatureMap(BaseFeatureMap):
    """Retuned Dual-Stage Encoding with Balanced Scaling feature map.

    This feature map encodes an 80-dimensional PCA-reduced (and normalized) input by dividing it evenly among 10 qubits,
    with each qubit receiving 8 features. Each qubit undergoes two sequential fixed rotation layers. The first layer,
    U₁^(j)(x), applies a standard 8-gate rotation sequence with scaling factors (α_{j,k}) derived from robust
    statistics (e.g., via MAD and IQR) to ensure stability against outliers. The second layer, U₂^(j)(x), applies a
    complementary rotation sequence (with a subtle reordering of R_Y and R_Z) with re-tuned scaling factors (β_{j,k}),
    which helps mitigate destructive interference and capture higher-order feature interactions.

    After the encoding layers, a local entanglement operator U_ring is applied via a ring of CNOT gates connecting
    adjacent qubits. Finally, an optimized global bridging operator U_bridge^(opt) is applied. This operator
    selectively connects only those qubits whose PCA variance exceeds a fixed threshold, thereby integrating the most
    discriminative global features while maintaining a linear, non-trainable mapping.

    The overall unitary operation is given by:
      |Φ(x)⟩ = U_bridge^(opt) · U_ring · ( ⨂_{j=1}^{10} [ U₂^(j)(x) · U₁^(j)(x) ] ) |0⟩^(⊗10),
    where for each qubit j (with 0-indexing) the rotation layers are defined as follows:

      U₁^(j)(x) = R_Y(α_{j,1} * x[8*j + 0]) · R_Z(α_{j,2} * x[8*j + 1]) · R_Y(α_{j,3} * x[8*j + 2]) ·
                   R_Z(α_{j,4} * x[8*j + 3]) · R_X(α_{j,5} * x[8*j + 4]) · R_Y(α_{j,6} * x[8*j + 5]) ·
                   R_Z(α_{j,7} * x[8*j + 6]) · R_Y(α_{j,8} * x[8*j + 7])

      U₂^(j)(x) = R_Z(β_{j,1} * x[8*j + 0]) · R_Y(β_{j,2} * x[8*j + 1]) · R_Z(β_{j,3} * x[8*j + 2]) ·
                   R_Y(β_{j,4} * x[8*j + 3]) · R_X(β_{j,5} * x[8*j + 4]) · R_Z(β_{j,6} * x[8*j + 5]) ·
                   R_Y(β_{j,7} * x[8*j + 6]) · R_Z(β_{j,8} * x[8*j + 7])

    U_ring is implemented via a ring of CNOT gates connecting adjacent qubits, and U_bridge^(opt) connects qubits
    with PCA variance above a fixed threshold (v_thresh). If at least two qubits exceed the threshold, the qubit
    with the highest variance is chosen as the hub, and CNOT gates are applied from the hub to each other high-variance qubit.
    If fewer than two qubits exceed the threshold, the qubit with maximum variance is connected to all others.
    
    All parameters are non-trainable and are determined using robust, classical statistical methods.
    """
    def __init__(self, n_qubits: int = 10,
                 alpha_factors: np.ndarray = None,
                 beta_factors: np.ndarray = None,
                 pca_variances: np.ndarray = None,
                 v_thresh: float = 0.8) -> None:
        """Initialize the Retuned Dual-Stage Encoding with Balanced Scaling feature map.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha_factors (np.ndarray): A (n_qubits x 8) array of fixed scaling factors for the first rotation layer.
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            beta_factors (np.ndarray): A (n_qubits x 8) array of fixed scaling factors for the second rotation layer.
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance for each qubit.
                If None, defaults to np.linspace(1.0, 0.1, n_qubits).
            v_thresh (float): The fixed variance threshold for global bridging. Default is 0.8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8
        self.v_thresh = v_thresh
        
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
        
        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            pca_variances = np.array(pca_variances)
            if pca_variances.ndim != 1 or pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must be a 1D array of length {n_qubits}")
            self.pca_variances = pca_variances

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The circuit is constructed as follows:
          1. For each qubit j, partition the input x (of length 80) into a block of 8 features and apply the two
             rotation layers sequentially:
                • U₁^(j)(x): R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y with scaling factors from self.alpha_factors
                • U₂^(j)(x): R_Z, R_Y, R_Z, R_Y, R_X, R_Z, R_Y, R_Z with scaling factors from self.beta_factors
          2. Apply a local ring entanglement operator U_ring: for each qubit j, apply a CNOT gate to qubit (j+1) mod n_qubits.
          3. Apply the optimized global bridging operator U_bridge^(opt):
             Let S be the set of qubits for which pca_variances[j] >= v_thresh.
             If |S| ≥ 2, let hub = argmax_{j in S} pca_variances[j] and for each j in S (j ≠ hub), apply a CNOT from hub to j.
             Otherwise, let hub be the qubit with maximum overall variance and connect it to all other qubits.
        
        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")
        
        # Stage 1: Two-Layer Encoding
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            # First rotation layer U₁^(j)(x)
            qml.RY(phi=self.alpha_factors[j, 0] * x[base + 0], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 1] * x[base + 1], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 2] * x[base + 2], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.alpha_factors[j, 4] * x[base + 4], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 5] * x[base + 5], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 6] * x[base + 6], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 7] * x[base + 7], wires=[j])
            
            # Second rotation layer U₂^(j)(x)
            qml.RZ(phi=self.beta_factors[j, 0] * x[base + 0], wires=[j])
            qml.RY(phi=self.beta_factors[j, 1] * x[base + 1], wires=[j])
            qml.RZ(phi=self.beta_factors[j, 2] * x[base + 2], wires=[j])
            qml.RY(phi=self.beta_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.beta_factors[j, 4] * x[base + 4], wires=[j])
            qml.RZ(phi=self.beta_factors[j, 5] * x[base + 5], wires=[j])
            qml.RY(phi=self.beta_factors[j, 6] * x[base + 6], wires=[j])
            qml.RZ(phi=self.beta_factors[j, 7] * x[base + 7], wires=[j])
        
        # Stage 2: Local Ring Entanglement (U_ring)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])
        
        # Stage 3: Global Bridging (U_bridge^(opt))
        selected = [j for j in range(self.n_qubits) if self.pca_variances[j] >= self.v_thresh]
        if len(selected) >= 2:
            hub = max(selected, key=lambda j: self.pca_variances[j])
            for j in selected:
                if j != hub:
                    qml.CNOT(wires=[hub, j])
        else:
            hub = int(np.argmax(self.pca_variances))
            for j in range(self.n_qubits):
                if j != hub:
                    qml.CNOT(wires=[hub, j])
