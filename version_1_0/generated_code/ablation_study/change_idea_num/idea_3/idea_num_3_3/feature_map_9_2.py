import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedTwoLayerMappingWithMinimalGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Optimized Two-Layer Mapping with Minimal Global Entanglement feature map.
    
    This feature map encodes an 80-dimensional PCA-reduced and normalized input by splitting it evenly into 10 blocks
    (8 features per qubit). Each qubit is processed through two successive fixed rotation layers:
      - The first layer applies the sequence:
          R_Y(α_{j,1} * x[8*j+0]), R_Z(α_{j,2} * x[8*j+1]), R_Y(α_{j,3} * x[8*j+2]), R_Z(α_{j,4} * x[8*j+3]),
          R_X(α_{j,5} * x[8*j+4]), R_Y(α_{j,6} * x[8*j+5]), R_Z(α_{j,7} * x[8*j+6]), R_Y(α_{j,8} * x[8*j+7])
      - The second layer applies the complementary sequence:
          R_Z(β_{j,1} * x[8*j+0]), R_Y(β_{j,2} * x[8*j+1]), R_Z(β_{j,3} * x[8*j+2]), R_Y(β_{j,4} * x[8*j+3]),
          R_X(β_{j,5} * x[8*j+4]), R_Z(β_{j,6} * x[8*j+5]), R_Y(β_{j,7} * x[8*j+6]), R_Z(β_{j,8} * x[8*j+7])
    The scaling factors α and β are fixed, non-trainable parameters chosen based on robust statistics
    (e.g. using MAD and IQR) on the PCA data.
    
    After the two encoding layers, a local ring entanglement operator U_ring is applied via CNOT gates connecting
    each qubit with its neighbor (in a ring topology). Finally, a minimal global bridging operator U_bridge^(opt) is
    applied that connects only those qubits whose PCA variance exceeds a predetermined threshold v_thresh.
    Specifically, if at least two qubits satisfy the condition, the qubit with the highest variance among them is
    selected as the hub, and CNOT gates are applied from this hub to every other such qubit.
    
    The overall unitary is given by:
      |Φ(x)⟩ = U_bridge^(opt) · U_ring · (⊗_{j=1}^{10} [ U₂^(j)(x) · U₁^(j)(x) ]) |0⟩^(⊗10)
    
    Attributes:
      - n_qubits (int): Number of qubits (default: 10).
      - features_per_qubit (int): Fixed at 8.
      - alpha_factors (np.ndarray): An (n_qubits x 8) array of scaling factors for the first rotation layer.
            Default: each row is [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - beta_factors (np.ndarray): An (n_qubits x 8) array of scaling factors for the second rotation layer.
            Default: same as alpha_factors.
      - pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance for each qubit.
            Default: np.linspace(1.0, 0.1, n_qubits).
      - v_thresh (float): The fixed high-variance threshold for global bridging (default: 0.8).
    """

    def __init__(self, n_qubits: int = 10,
                 alpha_factors: np.ndarray = None,
                 beta_factors: np.ndarray = None,
                 pca_variances: np.ndarray = None,
                 v_thresh: float = 0.8) -> None:
        """Initialize the Optimized Two-Layer Mapping with Minimal Global Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for the first rotation layer.
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            beta_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for the second rotation layer.
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance for each qubit.
                If None, defaults to np.linspace(1.0, 0.1, n_qubits).
            v_thresh (float): The variance threshold for global bridging. Default is 0.8.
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
        
        The circuit executes two successive fixed rotation layers on each qubit, followed by a local CNOT ring
        and a minimal global bridging operator that connects only those qubits with PCA variance above a threshold.
        
        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")

        # For each qubit, apply first encoding layer U₁^(j)(x)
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

        # Then apply the second encoding layer U₂^(j)(x)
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

        # Apply local ring entanglement U_ring (CNOT gates between successive qubits)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

        # Minimal global bridging U_bridge^(opt): Connect only qubits with high PCA variance
        selected = [j for j in range(self.n_qubits) if self.pca_variances[j] >= self.v_thresh]
        if len(selected) >= 2:
            hub = max(selected, key=lambda j: self.pca_variances[j])
            for j in selected:
                if j != hub:
                    qml.CNOT(wires=[hub, j])
        
        # End of feature map construction
