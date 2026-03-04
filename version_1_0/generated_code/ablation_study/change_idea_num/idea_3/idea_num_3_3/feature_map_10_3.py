import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveSingleLayerEncodingWithEnhancedLocalGlobalTradeOffFeatureMap(BaseFeatureMap):
    """Adaptive Single-Layer Encoding with Enhanced Local-Global Trade-Off feature map.

    This feature map takes an 80-dimensional PCA-reduced and normalized input and partitions it evenly into 10 segments
    (8 features per qubit). Each qubit is then encoded by a fixed rotation layer consisting of an 8-gate sequence with
    gates applied in the order:
      R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y.
    The rotation angles are scaled by factors η_{j,k} that are computed from a weighted combination of robust
    statistics (e.g., MAD and IQR) and modulated by the qubit's PCA variance profile.

    Local entanglement is established via a CNOT ring connecting each qubit to its neighbor. For global
    integration, an adaptive bridging operator connects qubits whose PCA variance exceeds an adaptive threshold T,
    defined as:

         T = threshold_mod_alpha * median(pca_variances) + threshold_mod_beta.

    In this operator, if at least two qubits have variance above T, the qubit with the highest variance among them
    is designated as the hub, and CNOT gates are applied from the hub to every other selected qubit. If fewer than
    two qubits meet the criterion, the overall qubit with maximum variance is connected to all others.

    The overall unitary transformation is:
         |Φ(x)⟩ = U_bridge^(adaptive)(T) · U_ring · (⊗_{j=1}^{10} U^(j)(x)) |0⟩^(⊗10),
    where U^(j)(x) = R_Y(η_{j,1} * x[8*j+0]) · R_Z(η_{j,2} * x[8*j+1]) · R_Y(η_{j,3} * x[8*j+2]) ·
                      R_Z(η_{j,4} * x[8*j+3]) · R_X(η_{j,5} * x[8*j+4]) · R_Y(η_{j,6} * x[8*j+5]) ·
                      R_Z(η_{j,7} * x[8*j+6]) · R_Y(η_{j,8} * x[8*j+7]).

    Attributes:
      - n_qubits (int): Number of qubits (default: 10).
      - features_per_qubit (int): Fixed at 8.
      - eta_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for the rotation layer. If not provided,
            each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance for each qubit. If not
            provided, defaults to np.linspace(1.0, 0.1, n_qubits).
      - threshold_mod_alpha (float): Multiplicative factor for the median of PCA variances in computing T (default: 1.0).
      - threshold_mod_beta (float): Additive offset for T (default: 0.0).
    """

    def __init__(self, n_qubits: int = 10,
                 eta_factors: np.ndarray = None,
                 pca_variances: np.ndarray = None,
                 threshold_mod_alpha: float = 1.0,
                 threshold_mod_beta: float = 0.0) -> None:
        """Initialize the Adaptive Single-Layer Encoding with Enhanced Local-Global Trade-Off feature map.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            eta_factors (np.ndarray): A (n_qubits x 8) array of fixed scaling factors for the rotation layer.
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance for each qubit.
                If None, defaults to np.linspace(1.0, 0.1, n_qubits).
            threshold_mod_alpha (float): Multiplicative constant for the median PCA variance in T. Default is 1.0.
            threshold_mod_beta (float): Additive constant for T. Default is 0.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8
        self.threshold_mod_alpha = threshold_mod_alpha
        self.threshold_mod_beta = threshold_mod_beta
        
        if eta_factors is None:
            default_eta = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
            self.eta_factors = np.tile(default_eta, (n_qubits, 1))
        else:
            eta_factors = np.array(eta_factors)
            if eta_factors.ndim == 1:
                if eta_factors.shape[0] != 8:
                    raise ValueError(f"If 1D, eta_factors must have length 8, but got {eta_factors.shape[0]}")
                self.eta_factors = np.tile(eta_factors, (n_qubits, 1))
            elif eta_factors.ndim == 2:
                if eta_factors.shape != (n_qubits, self.features_per_qubit):
                    raise ValueError(f"eta_factors must have shape ({n_qubits}, 8), but got {eta_factors.shape}")
                self.eta_factors = eta_factors
            else:
                raise ValueError("eta_factors must be either a 1D or 2D array")
        
        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            pca_variances = np.array(pca_variances)
            if pca_variances.ndim != 1 or pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must be a 1D array of length {n_qubits}")
            self.pca_variances = pca_variances

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The circuit first applies a fixed rotation layer on each qubit using an 8-gate sequence with order:
        R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y, with rotation angles scaled by corresponding factors from eta_factors
        multiplied by the input features. Then, a local ring of CNOT gates (U_ring) is applied to entangle neighboring qubits.
        Finally, an adaptive global bridging operator U_bridge^(adaptive)(T) is applied, where the threshold
        T = threshold_mod_alpha * median(pca_variances) + threshold_mod_beta. Qubits with variance above T are selected;
        if at least two are selected, the qubit with the highest variance among them is chosen as a hub, and CNOT gates
        are applied from the hub to each of the other selected qubits. If fewer than two qubits meet the criterion, the qubit
        with the maximum variance overall is used as the hub and connected to all other qubits.
        
        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")

        # Apply the fixed rotation layer on each qubit
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            qml.RY(phi=self.eta_factors[j, 0] * x[base + 0], wires=[j])
            qml.RZ(phi=self.eta_factors[j, 1] * x[base + 1], wires=[j])
            qml.RY(phi=self.eta_factors[j, 2] * x[base + 2], wires=[j])
            qml.RZ(phi=self.eta_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.eta_factors[j, 4] * x[base + 4], wires=[j])
            qml.RY(phi=self.eta_factors[j, 5] * x[base + 5], wires=[j])
            qml.RZ(phi=self.eta_factors[j, 6] * x[base + 6], wires=[j])
            qml.RY(phi=self.eta_factors[j, 7] * x[base + 7], wires=[j])
        
        # Local Ring Entanglement: Apply CNOT between each qubit and its neighbor (ring topology)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])
        
        # Global Bridging: Compute adaptive threshold T and connect qubits with PCA variance >= T
        median_var = np.median(self.pca_variances)
        T = self.threshold_mod_alpha * median_var + self.threshold_mod_beta
        selected = [j for j in range(self.n_qubits) if self.pca_variances[j] >= T]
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
