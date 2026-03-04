import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedMultiScaleMappingWithCombinedRobustScalingAndAdditionalMixingFeatureMap(BaseFeatureMap):
    """Enhanced Multi-Scale Mapping with Combined Robust Scaling and Additional Mixing feature map.
    
    This feature map encodes an 80-dimensional PCA-reduced input by evenly partitioning it across 10 qubits (8 features each).
    Each qubit is processed through two successive fixed rotation sequences. The first sequence, U₁^(j)(x), applies an 8-gate
    rotation pattern (R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y) with scaling factors α₍j,k₎ (here named delta_factors) derived from
    robust statistics (e.g., combining MAD and IQR measures). The second sequence, U₂^(j)(x), uses a modified ordering
    (R_Z, R_Y, R_Z, R_Y, R_X, R_Z, R_Y, R_Z) with scaling factors ε₍j,k₎ (here named epsilon_factors) to further break symmetry
    and capture alternative linear mappings of the input. 
    
    Local entanglement is established by a ring of CNOT gates (U_ring) connecting each qubit to its neighbor.
    A dual bridging operator then introduces multiscale entanglement. The first bridging layer, U_bridge^(1), connects pairs of
    adjacent qubits if both exhibit high PCA variance (above the 75th percentile). The second bridging layer, U_bridge^(2),
    partitions the qubits into two clusters based on the median PCA variance and connects the hubs (qubits with maximum variance
    in each cluster). Finally, a global mixing operator, U_mix, is applied to uniformly combine the encoded state; U_mix is
    implemented by applying a Hadamard gate to each qubit followed by a Quantum Fourier Transform across all qubits.
    
    The overall unitary is given by:
      |Φ(x)⟩ = U_mix · U_bridge^(2) · U_bridge^(1) · U_ring · [ ⨂₍j=1₎¹⁰ ( U₂^(j)(x) · U₁^(j)(x) ) ] |0⟩^(⊗10).
    
    Attributes:
      - n_qubits (int): Number of qubits (default 10).
      - features_per_qubit (int): Fixed at 8.
      - delta_factors (np.ndarray): (n_qubits x 8) scaling factors for the first rotation sequence U₁^(j)(x).
            If not provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - epsilon_factors (np.ndarray): (n_qubits x 8) scaling factors for the second rotation sequence U₂^(j)(x).
            If not provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - pca_variances (np.ndarray): 1D array of length n_qubits representing PCA variance contributions for each qubit.
            If not provided, defaults to np.linspace(1.0, 0.1, n_qubits).
    """
    def __init__(self, n_qubits: int = 10, 
                 delta_factors: np.ndarray = None, 
                 epsilon_factors: np.ndarray = None, 
                 pca_variances: np.ndarray = None) -> None:
        """Initialize the Enhanced Multi-Scale Mapping feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            delta_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for the first rotation sequence.
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            epsilon_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for the second rotation sequence.
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            pca_variances (np.ndarray): A 1D array of length n_qubits representing PCA variances per qubit.
                If None, defaults to np.linspace(1.0, 0.1, n_qubits).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8
        
        # Initialize delta_factors for U₁^(j)(x)
        if delta_factors is None:
            default_delta = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
            self.delta_factors = np.tile(default_delta, (n_qubits, 1))
        else:
            delta_factors = np.array(delta_factors)
            if delta_factors.ndim == 1:
                if delta_factors.shape[0] != 8:
                    raise ValueError(f"If 1D, delta_factors must have length 8, but got {delta_factors.shape[0]}")
                self.delta_factors = np.tile(delta_factors, (n_qubits, 1))
            elif delta_factors.ndim == 2:
                if delta_factors.shape != (n_qubits, self.features_per_qubit):
                    raise ValueError(f"delta_factors must have shape ({n_qubits}, 8), but got {delta_factors.shape}")
                self.delta_factors = delta_factors
            else:
                raise ValueError("delta_factors must be either a 1D or 2D array")
        
        # Initialize epsilon_factors for U₂^(j)(x)
        if epsilon_factors is None:
            default_epsilon = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
            self.epsilon_factors = np.tile(default_epsilon, (n_qubits, 1))
        else:
            epsilon_factors = np.array(epsilon_factors)
            if epsilon_factors.ndim == 1:
                if epsilon_factors.shape[0] != 8:
                    raise ValueError(f"If 1D, epsilon_factors must have length 8, but got {epsilon_factors.shape[0]}")
                self.epsilon_factors = np.tile(epsilon_factors, (n_qubits, 1))
            elif epsilon_factors.ndim == 2:
                if epsilon_factors.shape != (n_qubits, self.features_per_qubit):
                    raise ValueError(f"epsilon_factors must have shape ({n_qubits}, 8), but got {epsilon_factors.shape}")
                self.epsilon_factors = epsilon_factors
            else:
                raise ValueError("epsilon_factors must be either a 1D or 2D array")
        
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
        
        The circuit is constructed as follows:
          1. For each qubit j (0 ≤ j < 10), the input block of 8 features (x[8*j] to x[8*j+7]) is processed by two
             successive rotation sequences:
               U₁^(j)(x) = R_Y(δ_{j,1} * x[8*j+0]) · R_Z(δ_{j,2} * x[8*j+1]) · R_Y(δ_{j,3} * x[8*j+2]) ·
                           R_Z(δ_{j,4} * x[8*j+3]) · R_X(δ_{j,5} * x[8*j+4]) · R_Y(δ_{j,6} * x[8*j+5]) ·
                           R_Z(δ_{j,7} * x[8*j+6]) · R_Y(δ_{j,8} * x[8*j+7])
               U₂^(j)(x) = R_Z(ε_{j,1} * x[8*j+0]) · R_Y(ε_{j,2} * x[8*j+1]) · R_Z(ε_{j,3} * x[8*j+2]) ·
                           R_Y(ε_{j,4} * x[8*j+3]) · R_X(ε_{j,5} * x[8*j+4]) · R_Z(ε_{j,6} * x[8*j+5]) ·
                           R_Y(ε_{j,7} * x[8*j+6]) · R_Z(ε_{j,8} * x[8*j+7])
          2. U_ring: A local ring of CNOT gates is applied connecting each qubit j to its neighbor (j+1 mod 10).
          3. U_bridge^(1): For adjacent qubits in the ring that both exhibit high PCA variance (above the 75th percentile),
             an additional CNOT is applied to further entangle them locally.
          4. U_bridge^(2): The qubits are partitioned into two clusters based on the median of pca_variances. In each
             cluster, the qubit with the highest variance is selected as the hub, and a CNOT is applied between the hubs
             of the two clusters.
          5. U_mix: A final fixed mixing operator is applied by first applying a Hadamard gate on each qubit and then
             performing a Quantum Fourier Transform across all qubits.
        
        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")
        
        # Apply first rotation sequence U₁^(j)(x) on each qubit
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            qml.RY(phi=self.delta_factors[j, 0] * x[base + 0], wires=[j])
            qml.RZ(phi=self.delta_factors[j, 1] * x[base + 1], wires=[j])
            qml.RY(phi=self.delta_factors[j, 2] * x[base + 2], wires=[j])
            qml.RZ(phi=self.delta_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.delta_factors[j, 4] * x[base + 4], wires=[j])
            qml.RY(phi=self.delta_factors[j, 5] * x[base + 5], wires=[j])
            qml.RZ(phi=self.delta_factors[j, 6] * x[base + 6], wires=[j])
            qml.RY(phi=self.delta_factors[j, 7] * x[base + 7], wires=[j])
        
        # Apply second rotation sequence U₂^(j)(x) on each qubit
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            qml.RZ(phi=self.epsilon_factors[j, 0] * x[base + 0], wires=[j])
            qml.RY(phi=self.epsilon_factors[j, 1] * x[base + 1], wires=[j])
            qml.RZ(phi=self.epsilon_factors[j, 2] * x[base + 2], wires=[j])
            qml.RY(phi=self.epsilon_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.epsilon_factors[j, 4] * x[base + 4], wires=[j])
            qml.RZ(phi=self.epsilon_factors[j, 5] * x[base + 5], wires=[j])
            qml.RY(phi=self.epsilon_factors[j, 6] * x[base + 6], wires=[j])
            qml.RZ(phi=self.epsilon_factors[j, 7] * x[base + 7], wires=[j])
        
        # Local Ring Entanglement U_ring: Connect each qubit to its immediate neighbor
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])
        
        # First Bridging Layer U_bridge^(1): Connect adjacent qubits with high PCA variance
        threshold1 = np.percentile(self.pca_variances, 75)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            if self.pca_variances[j] >= threshold1 and self.pca_variances[next_qubit] >= threshold1:
                qml.CNOT(wires=[j, next_qubit])
        
        # Second Bridging Layer U_bridge^(2): Partition qubits into two clusters based on median variance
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
        
        # Global Mixing U_mix: Apply Hadamard gate to each qubit then perform QFT across all qubits
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])
        qml.templates.QFT(wires=range(self.n_qubits))


# End of EnhancedMultiScaleMappingWithCombinedRobustScalingAndAdditionalMixingFeatureMap class


