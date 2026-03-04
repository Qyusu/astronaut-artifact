import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed can be placed here


class LayeredDataReUploadingMap(BaseFeatureMap):
    """Layered Data Re-uploading Map feature map.

    This feature map divides an 80-dimensional input vector into n_qubits groups so that
    each group has (80 / n_qubits) features. In each layer, each qubit is rotated using an
    RY and an RX gate with rotation angles computed as linear functions of the corresponding
    feature values. A fixed ring entanglement (using CNOT gates) is then applied to all qubits.
    Additionally, for layers beyond the first, a cyclic permutation (implemented with SWAP gates)
    is applied after the entanglement block to diversify qubit correlations before the next
    layer of data re-uploading.

    The overall circuit implements

        |Φ(x)⟩ = ∏[ Pₗ · U_ring ( ⊗₍ⱼ₌₁₎^(n_qubits) [ RY(δ·vₖ·xₖ) · RX(γ·vₖ·xₖ) ] ) ] |0⟩^(⊗ n_qubits)

    where the index k is determined by: k = j * (n_layers) + l, with l = 0,...,n_layers-1 and j = 0,...,n_qubits-1.

    Note: For full representation of the 80 features, it is expected that n_qubits * n_layers == 80.
    When this is not the case, only the first (n_qubits * n_layers) features of the input will be used.
    
    Hyperparameters:
      n_qubits: int
          Number of qubits (should divide 80 for full feature mapping; default simulation uses 10 qubits).
      layers: int
          Number of re-uploading layers (default is 8, so that 10*8=80 features are encoded).
      gamma: float
          Scaling factor for RX rotations (default is 1.0).
      delta: float
          Scaling factor for RY rotations (default is 1.0).
      variance: np.ndarray or None
          Non-trainable variance-based scaling factors (e.g. PCA explained variance ratios) for each
          feature. If None, a vector of ones is used (default behavior).
    """

    def __init__(self, n_qubits: int, layers: int = 8, gamma: float = 1.0, delta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the LayeredDataReUploadingMap feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit.
            layers (int, optional): Number of data re-uploading layers. Default is 8.
            gamma (float, optional): Scaling factor for RX rotations. Default is 1.0.
            delta (float, optional): Scaling factor for RY rotations. Default is 1.0.
            variance (np.ndarray, optional): Variance-based scaling factors for the features. 
                Should be an array of shape (80,). If None, a default vector of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = layers
        self.gamma: float = gamma
        self.delta: float = delta
        
        # If no variance scaling factors are provided, use ones
        if variance is None:
            self.variance = np.ones(80)
        else:
            self.variance = variance

        # Check if the full feature vector will be used
        total_features = self.n_qubits * self.n_layers
        if total_features != 80:
            # Warning: Not all 80 features will be used if total_features < 80.
            # If total_features > 80, extra rotations will not be applied.
            print(f"Warning: n_qubits * layers = {total_features} != 80. Only the first {min(total_features,80)} features will be used.")

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Layered Data Re-uploading feature map.

        The 80-dimensional input vector x is partitioned into n_qubits groups, each with n_layers features.
        For each layer, single-qubit rotations (RY then RX) are applied on each qubit with rotation angles
        computed as linear functions of the corresponding feature value, optionally scaled by a variance factor.
        Then a ring entanglement block using CNOT gates is applied, followed by a cyclic permutation (implemented
        with SWAP gates) in all layers except the final one.

        Args:
            x (np.ndarray): An input numpy array of shape (80,), with values normalized in [0.0, 1.0].
        """
        total_features = self.n_qubits * self.n_layers
        # Loop over each data re-uploading layer
        for layer in range(self.n_layers):
            # Apply single-qubit rotations for each qubit
            for qubit in range(self.n_qubits):
                # Compute the corresponding feature index. The mapping is:
                # index = qubit * n_layers + layer, which for a 10-qubit, 8-layer circuit gives indices 0 ... 79.
                feature_index = qubit * self.n_layers + layer
                if feature_index >= 80:
                    # In case total_features < 80, ignore extra features
                    break
                # Compute angles using the scaling factors and input feature
                angle_ry = self.delta * self.variance[feature_index] * x[feature_index]
                angle_rx = self.gamma * self.variance[feature_index] * x[feature_index]
                
                # Apply RY and RX rotations on the specified qubit
                qml.RY(phi=angle_ry, wires=[qubit])
                qml.RX(phi=angle_rx, wires=[qubit])
            
            # Apply a ring entanglement block: each qubit is CNOT-controlled to its neighbor (with periodic boundary)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
            
            # Apply a cyclic permutation using SWAP gates in all but the last layer
            if layer < self.n_layers - 1:
                # A cyclic left-shift of the qubit register is achieved by sequential swaps
                for i in range(self.n_qubits - 1):
                    qml.SWAP(wires=[i, i + 1])
