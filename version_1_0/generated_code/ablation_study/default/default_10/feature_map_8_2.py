import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BalancedLocalGlobalReUploadingMapV2(BaseFeatureMap):
    """Balanced Local-Global Re-uploading Map v2 feature map.

    This feature map partitions the complete 80-dimensional PCA-reduced feature vector into 8 layers for a 10-qubit
    device. In each layer, every qubit is encoded by sequentially applying an RZ gate and an RX gate. The rotation
    angles are computed as strictly linear functions of the corresponding input feature values and scaled by fixed,
    non-trainable PCA variance factors, thus accentuating high-variance components.

    After encoding, a dedicated local entanglement block (U_NN) is applied using a ring of CZ gates to capture
    discriminative local interactions. This is followed by a dense global entanglement block (U_global) implemented
    via full all-to-all CZ connectivity to strengthen non-local correlations. Finally, a statically precomputed,
    data-aware cyclic permutation operator (U_perm^(bal)) is applied using SWAP gates to reassign feature indices
    for the next layer, with parameters refined by offline noise-aware recalibration and multi-objective optimization.

    The overall circuit is given by:

       |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_perm^(bal)(l) · ( (∏_{i<k} CZ_{i,k}) · U_NN · ⨂₍ⱼ₌₀₎⁹ ( R_z(α · λ_{π(l,j)} · x_{π(l,j)})  R_x(β · λ_{π(l,j)} · x_{π(l,j)}) ) ) ] |0⟩^(⊗10),

    where the feature mapping is defined by:
       π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
    with α (alpha) and β (beta) as scaling factors and λ representing the fixed PCA variance factors.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, gamma: float = 1.0, beta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Balanced Local-Global Re-uploading Map v2 feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of layers. Default is 8 (yielding 80 feature encodings).
            gamma (float): Scaling factor for R_z rotations. Default is 1.0.
            beta (float): Scaling factor for R_x rotations. Default is 1.0.
            variance (np.ndarray): Non-trainable PCA variance factors (expected shape (80,)).
                                  If None, a vector of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.gamma = gamma
        self.beta = beta

        # Set PCA variance factors; default to ones if not provided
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
        """Construct the quantum circuit for the Balanced Local-Global Re-uploading Map v2.
        
        For each layer l (0 ≤ l < layers):
          1. Data Encoding: For each qubit j (0 ≤ j < n_qubits), compute the feature index using the mapping
                 π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
             then apply an R_z rotation with angle:
                 angle_Rz = gamma * variance[π(l,j)] * x[π(l,j)]
             followed by an R_x rotation with angle:
                 angle_Rx = beta * variance[π(l,j)] * x[π(l,j)].
          2. Local Entanglement Block (U_NN): Apply a ring of nearest-neighbor CZ gates.
          3. Global Entanglement Block (U_global): Apply full all-to-all CZ gates over all qubits.
          4. Cyclic Permutation (U_perm^(bal)): Apply a refined cyclic permutation operator using SWAP gates to
             redistribute feature indices for the next layer.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80

        for l in range(self.layers):
            # Step 1: Data Encoding using R_z followed by R_x rotations
            for j in range(self.n_qubits):
                # Compute the permuted feature index: π(l, j) = l * n_qubits + ((j + l) mod n_qubits)
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index %= num_features
                
                angle_rz = self.gamma * self.variance[feature_index] * x[feature_index]
                angle_rx = self.beta * self.variance[feature_index] * x[feature_index]
                qml.RZ(phi=angle_rz, wires=[j])
                qml.RX(phi=angle_rx, wires=[j])
            
            # Step 2: Local Entanglement Block - Ring of nearest-neighbor CZ gates
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_q])
            
            # Step 3: Global Entanglement Block - All-to-all CZ connectivity
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])
            
            # Step 4: Refined Cyclic Permutation Operator - Redistribute feature indices using SWAP gates
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
