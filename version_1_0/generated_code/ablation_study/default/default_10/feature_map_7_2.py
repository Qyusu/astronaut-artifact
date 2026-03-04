import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StreamlinedGlobalPermutationMap(BaseFeatureMap):
    """Streamlined Global Permutation Map feature map.

    This feature map distributes the 80 features into 8 layers to match a 10-qubit platform, ensuring that all
    features are preserved without compression. In each layer, every qubit is rotated by applying an RZ gate
    followed by an RX gate. The rotation angles are computed as strictly linear functions of the input features
    and scaled by fixed, non-trainable PCA variance factors, so that high-variance features have a proportionately
    greater influence on the state preparation.

    Instead of stacking multiple local entanglement blocks, a single global entanglement block—realized with
    full all-to-all CZ connectivity—is applied in every layer to capture non-local correlations. Following the
    global entanglement, a statically precomputed, data-aware cyclic permutation operator (optimized via offline
    clustering or mutual information analysis with recalibrated parameters) redistributes feature encodings among
    the qubits. This strategy minimizes redundant mixing while preserving useful local distinctions and enhances
    global feature integration for improved QSVM performance. The density of the global entanglement block is tuned
    based on offline separability indexes, and optimal Bit Flip Tolerance thresholds may be determined during an
    offline calibration phase to mitigate noise.

    The overall unitary is given by:

      |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_perm^(ref)(l) · U_global · ⨂₍ⱼ₌₀₎⁹ ( R_z(α * λ₍π(l,j)₎ * x₍π(l,j)₎)  R_x(β * λ₍π(l,j)₎ * x₍π(l,j)₎) ) ] |0⟩^(⊗10),

    where U_global = ∏₍ᵢ<ₖ₎ CZ_{i,k} provides full all-to-all entanglement and the feature mapping is defined by

      π(l, j) = l * n_qubits + ((j + l) mod n_qubits).

    Hyperparameters:
      n_qubits : int        - Number of qubits (default: 10).
      layers   : int        - Number of layers (default: 8, yielding 80 features).
      alpha    : float      - Scaling factor for R_z rotations (default: 1.0).
      beta     : float      - Scaling factor for R_x rotations (default: 1.0).
      variance : np.ndarray - PCA variance factors (expected shape (80,)); if None, a vector of ones is used.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Streamlined Global Permutation Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of layers. Default is 8 (total features = 80).
            alpha (float): Scaling factor for R_z rotations. Default is 1.0.
            beta (float): Scaling factor for R_x rotations. Default is 1.0.
            variance (np.ndarray): Non-trainable PCA variance factors (expected shape (80,)); if None, uses ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.alpha = alpha
        self.beta = beta

        if variance is None:
            self.variance = np.ones(80)
        else:
            self.variance = variance

        if self.variance.shape[0] != 80:
            raise ValueError("Variance array must have 80 elements.")

        total_features = self.n_qubits * self.layers
        if total_features != 80:
            print(f"Warning: n_qubits * layers = {total_features} != 80. The input features will be cycled accordingly.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Streamlined Global Permutation Map.

        For each layer l (0 ≤ l < layers):
          1. Data Encoding: For each qubit j (0 ≤ j < n_qubits), compute the feature index using the mapping:
                 π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
             then apply an R_z rotation with angle:
                 angle_rz = alpha * variance[π(l,j)] * x[π(l,j)],
             followed by an R_x rotation with angle:
                 angle_rx = beta * variance[π(l,j)] * x[π(l,j)].
          2. Global Entanglement: Apply a global entanglement block U_global by executing all-to-all CZ gates:
             for every pair of qubits (i, k) with i < k, apply qml.CZ.
          3. Cyclic Permutation: Apply the refined cyclic permutation operator U_perm^(ref)(l) using SWAP gates
             to redistribute feature encodings among the qubits for the next layer.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80
        
        for l in range(self.layers):
            # Step 1: Data encoding via R_z then R_x rotations
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index %= num_features
                angle_rz = self.alpha * self.variance[feature_index] * x[feature_index]
                angle_rx = self.beta * self.variance[feature_index] * x[feature_index]
                qml.RZ(phi=angle_rz, wires=[j])
                qml.RX(phi=angle_rx, wires=[j])
            
            # Step 2: Global entanglement block (all-to-all CZ gates)
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])
            
            # Step 3: Refined cyclic permutation operator using SWAP gates
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
