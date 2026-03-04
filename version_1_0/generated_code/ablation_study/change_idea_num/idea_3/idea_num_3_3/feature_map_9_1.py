import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SelectiveTwoLayerEncodingWithTargetedBridgingFeatureMap(BaseFeatureMap):
    """Selective Two-Layer Encoding with Targeted Bridging feature map.

    This feature map encodes an 80-dimensional PCA-reduced and normalized input by partitioning it evenly
    into 10 blocks (each of 8 features) and mapping each block to a distinct qubit. Each qubit is then
    processed by two successive fixed rotation sequences:

    The first encoding layer, U₁^(j)(x), applies the following 8-gate rotation sequence:

        R_Y(α_{j,1} * x[8*j + 0])
        R_Z(α_{j,2} * x[8*j + 1])
        R_Y(α_{j,3} * x[8*j + 2])
        R_Z(α_{j,4} * x[8*j + 3])
        R_X(α_{j,5} * x[8*j + 4])
        R_Y(α_{j,6} * x[8*j + 5])
        R_Z(α_{j,7} * x[8*j + 6])
        R_Y(α_{j,8} * x[8*j + 7])

    The second encoding layer, U₂^(j)(x), applies a complementary rotation sequence with a swapped gate order:

        R_Z(β_{j,1} * x[8*j + 0])
        R_Y(β_{j,2} * x[8*j + 1])
        R_Z(β_{j,3} * x[8*j + 2])
        R_Y(β_{j,4} * x[8*j + 3])
        R_X(β_{j,5} * x[8*j + 4])
        R_Z(β_{j,6} * x[8*j + 5])
        R_Y(β_{j,7} * x[8*j + 6])
        R_Z(β_{j,8} * x[8*j + 7])

    These rotation angles are scaled by fixed factors derived from robust statistics (e.g., MAD and IQR), ensuring
    a strictly non-trainable, linear embedding. 

    After the two encoding layers, a local entanglement operator U_ring is applied, which links adjacent qubits
    via CNOT gates in a ring topology.

    Finally, a selective bridging operator U_bridge^(sel)(v_thresh) is applied. This operator selects those qubits
    whose PCA variance is above a threshold v_thresh (defaulting to 0.5) and connects them by designating the qubit
    with the highest variance among them as the hub, then applying CNOT gates from the hub to all other selected qubits.

    Overall, the circuit implements:
      |Φ(x)⟩ = U_bridge^(sel)(v_thresh) · U_ring · (⊗_{j=1}^{10} [ U₂^(j)(x) · U₁^(j)(x) ]) |0⟩^(⊗10).

    Attributes:
      - n_qubits (int): Number of qubits (default: 10).
      - features_per_qubit (int): Number of features per qubit (fixed at 8).
      - alpha_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for the first rotation sequence U₁^(j)(x).
            If not provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - beta_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for the second rotation sequence U₂^(j)(x).
            If not provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - pca_variances (np.ndarray): A 1D array of length n_qubits representing PCA variance for each qubit.
            If not provided, defaults to np.linspace(1.0, 0.1, n_qubits).
      - v_thresh (float): The adaptive variance threshold for selective bridging. Default is 0.5.
    """

    def __init__(self, n_qubits: int = 10,
                 alpha_factors: np.ndarray = None,
                 beta_factors: np.ndarray = None,
                 pca_variances: np.ndarray = None,
                 v_thresh: float = 0.5) -> None:
        """Initialize the Selective Two-Layer Encoding with Targeted Bridging feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for U₁^(j)(x).
               If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            beta_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for U₂^(j)(x).
               If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            pca_variances (np.ndarray): A 1D array of length n_qubits representing PCA variance for each qubit.
               If None, defaults to np.linspace(1.0, 0.1, n_qubits).
            v_thresh (float): Adaptive variance threshold for bridging. Default is 0.5.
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
        
        The circuit is structured as:
        1. Local Encoding: For each qubit j, apply U₁^(j)(x) then U₂^(j)(x) as follows:
           U₁^(j)(x) = R_Y(α_{j,1} * x[8*j+0]) · R_Z(α_{j,2} * x[8*j+1]) · R_Y(α_{j,3} * x[8*j+2]) ·
                         R_Z(α_{j,4} * x[8*j+3]) · R_X(α_{j,5} * x[8*j+4]) · R_Y(α_{j,6} * x[8*j+5]) ·
                         R_Z(α_{j,7} * x[8*j+6]) · R_Y(α_{j,8} * x[8*j+7])
           U₂^(j)(x) = R_Z(β_{j,1} * x[8*j+0]) · R_Y(β_{j,2} * x[8*j+1]) · R_Z(β_{j,3} * x[8*j+2]) ·
                         R_Y(β_{j,4} * x[8*j+3]) · R_X(β_{j,5} * x[8*j+4]) · R_Z(β_{j,6} * x[8*j+5]) ·
                         R_Y(β_{j,7} * x[8*j+6]) · R_Z(β_{j,8} * x[8*j+7])
        2. Local Ring Entanglement (U_ring): Apply CNOT gates between each qubit and its neighbor (with wrap-around).
        3. Selective Bridging (U_bridge^(sel)): Identify the set S = { j | pca_variances[j] >= v_thresh }.
           If |S| ≥ 2, let hub = argmax_{j in S} pca_variances[j], and for each j in S with j ≠ hub, apply a CNOT
           from the hub to j.
        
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
        
        # Stage 3: Selective Bridging U_bridge^(sel)
        selected = [j for j in range(self.n_qubits) if self.pca_variances[j] >= self.v_thresh]
        if len(selected) >= 2:
            hub = max(selected, key=lambda j: self.pca_variances[j])
            for j in selected:
                if j != hub:
                    qml.CNOT(wires=[hub, j])
        
        # End of circuit. The overall unitary is U_bridge^(sel)·U_ring·(⊗ [U₂^(j)(x)·U₁^(j)(x)]).
