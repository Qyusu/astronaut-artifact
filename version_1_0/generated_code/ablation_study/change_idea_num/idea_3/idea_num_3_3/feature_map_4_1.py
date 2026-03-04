import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DifferentiatedScalingWithHighVarianceBridgingFeatureMap(BaseFeatureMap):
    """Differentiated Scaling with High‐Variance Bridging feature map.

    This feature map encodes an 80-dimensional PCA-transformed input by partitioning it into 10 equal groups,
    with each group of 8 features assigned to a single qubit. For each qubit, an 8-layer rotation sequence is applied
    in the following order:
      R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y.
    Each rotation angle is computed as the product of a fixed scaling factor and the corresponding input feature.
    The scaling factors (alpha_1 through alpha_8) are provided as an array, reflecting their differentiation based
    on PCA variance ranking. 

    After local encoding, the circuit applies a two-step entanglement procedure:
      1. U_ring: A ring of CNOT gates entangles each qubit with its nearest neighbor, establishing robust local
         correlations.
      2. U_bridge: A selective bridging layer connects qubits identified via classical PCA variance analysis. In this
         implementation, the qubit with the highest PCA variance is designated as the hub and is connected via CNOT
         gates to every other qubit, thereby integrating the most significant global features.

    The overall state preparation is given by:
      |Φ(x)⟩ = U_bridge · U_ring · [ ⨂_(j=1)^(10) (R_Y(α₁·x_{8(j-1)+1}) R_Z(α₂·x_{8(j-1)+2}) R_Y(α₃·x_{8(j-1)+3})
                 R_Z(α₄·x_{8(j-1)+4}) R_X(α₅·x_{8(j-1)+5}) R_Y(α₆·x_{8(j-1)+6}) R_Z(α₇·x_{8(j-1)+7})
                 R_Y(α₈·x_{8(j-1)+8})) ] |0⟩^(⊗10).

    Attributes:
        n_qubits (int): Number of qubits (default 10).
        scaling_factors (np.ndarray): A 1D array of length 8 containing the fixed scaling factors [α₁, ..., α₈].
                                      Default is set to [1.0, 0.95, 1.05, 0.90, 1.10, 1.00, 0.97, 1.03].
        pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variances for each qubit.
                                      These values determine the bridging connectivity. Default is a descending
                                      linear array from 1.0 to 0.1.
    """

    def __init__(self, n_qubits: int = 10, scaling_factors: np.ndarray = None, pca_variances: np.ndarray = None) -> None:
        """Initialize the Differentiated Scaling with High‐Variance Bridging feature map.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            scaling_factors (np.ndarray): A 1D array of 8 scaling factors for the rotation angles. If None, defaults to
                                          [1.0, 0.95, 1.05, 0.90, 1.10, 1.00, 0.97, 1.03].
            pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variances for each qubit.
                                          If None, defaults to a linear spacing from 1.0 to 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.features_per_qubit: int = 8  # 80 features divided among 10 qubits
        
        # Set default scaling factors if not provided
        if scaling_factors is None:
            self.scaling_factors = np.array([1.0, 0.95, 1.05, 0.90, 1.10, 1.00, 0.97, 1.03])
        else:
            if scaling_factors.shape[0] != 8:
                raise ValueError(f"scaling_factors must be of length 8, but got length {scaling_factors.shape[0]}")
            self.scaling_factors = scaling_factors
        
        # Set default PCA variances if not provided
        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, self.n_qubits)
        else:
            if pca_variances.shape[0] != self.n_qubits:
                raise ValueError(f"pca_variances must have length {self.n_qubits}, but got length {pca_variances.shape[0]}")
            self.pca_variances = pca_variances

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Differentiated Scaling with High‐Variance Bridging feature map.
        
        The circuit execution proceeds in three stages:
          1. Local encoding: The 80-dimensional input is split into 10 blocks of 8 features. For each qubit,
             an 8-layer rotation sequence is applied in the following order:
               R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y,
             with each rotation angle computed as (scaling_factor * feature_value).
          2. U_ring: A ring entanglement layer is applied by connecting each qubit to its nearest neighbor
             via CNOT gates.
          3. U_bridge: A bridging entanglement is applied by determining the qubit with the highest PCA variance
             (the hub) and connecting it via CNOT gates to all other qubits.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")
        
        # Stage 1: Local encoding with alternating rotations
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            # Apply rotations in the specified order:
            # 1st rotation: R_Y
            qml.RY(phi=self.scaling_factors[0] * x[base + 0], wires=[j])
            # 2nd rotation: R_Z
            qml.RZ(phi=self.scaling_factors[1] * x[base + 1], wires=[j])
            # 3rd rotation: R_Y
            qml.RY(phi=self.scaling_factors[2] * x[base + 2], wires=[j])
            # 4th rotation: R_Z
            qml.RZ(phi=self.scaling_factors[3] * x[base + 3], wires=[j])
            # 5th rotation: R_X
            qml.RX(phi=self.scaling_factors[4] * x[base + 4], wires=[j])
            # 6th rotation: R_Y
            qml.RY(phi=self.scaling_factors[5] * x[base + 5], wires=[j])
            # 7th rotation: R_Z
            qml.RZ(phi=self.scaling_factors[6] * x[base + 6], wires=[j])
            # 8th rotation: R_Y
            qml.RY(phi=self.scaling_factors[7] * x[base + 7], wires=[j])
        
        # Stage 2: Ring entanglement (U_ring)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])
        
        # Stage 3: Bridging entanglement (U_bridge)
        # Identify the hub: the qubit with the highest PCA variance
        hub = int(np.argmax(self.pca_variances))
        # Connect the hub to all other qubits
        for j in range(self.n_qubits):
            if j != hub:
                qml.CNOT(wires=[hub, j])
