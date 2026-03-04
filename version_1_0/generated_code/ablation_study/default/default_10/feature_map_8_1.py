import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridLocalGlobalPermutationMapV2(BaseFeatureMap):
    """Hybrid Local-Global Permutation Map v2 feature map.

    This feature map preserves the full 80-dimensional PCA-reduced input by dividing it into 8 sequential layers
    on a 10-qubit device. In each layer, every qubit is encoded with rotations: an RY gate followed by an RX gate.
    The rotation angles are determined as linear functions of the respective input features, scaled by fixed,
    non-trainable PCA variance factors, ensuring that high-variance features are emphasized.

    Immediately after the rotations, a dedicated local entanglement block is applied using a ring of CNOT gates
    to capture adjacent correlations. This local entanglement is reinforced by a dense global entanglement block
    employing full all-to-all CZ connectivity, which robustly captures non-local inter-qubit interactions.

    To balance the local correlations while promoting global feature mixing, a refined, precomputed cluster-optimized
    cyclic permutation operator is applied at the end of each layer. This operator, implemented via SWAP gates,
    redistributes the feature-to-qubit mapping in a moderated manner, as determined by offline clustering or
    mutual information analysis.

    The overall unitary applied is given by:

       |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_perm^(ref)(l) · ( (∏_{i<k} CZ_{i,k}) · U_ring · ⨂₍ⱼ₌₀₎⁹ ( R_y(γ·λ_{π(l,j)}·x_{π(l,j)})  R_x(β·λ_{π(l,j)}·x_{π(l,j)}) ) ) ] |0⟩^(⊗10),

    where the feature index mapping is defined as:
       π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
    with γ (gamma) and β (beta) as scaling factors and λ as the fixed PCA variance factors.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, gamma: float = 1.0, beta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Hybrid Local-Global Permutation Map v2 feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of layers. Default is 8 (yielding 80 feature encodings).
            gamma (float): Scaling factor for RY rotations. Default is 1.0.
            beta (float): Scaling factor for RX rotations. Default is 1.0.
            variance (np.ndarray): Non-trainable PCA variance factors (expected shape (80,)). If None, a vector of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.gamma: float = gamma
        self.beta: float = beta
        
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
        """Construct the quantum circuit for the Hybrid Local-Global Permutation Map v2.
        
        For each layer l (0 ≤ l < layers):
          1. Data Encoding: For each qubit j (0 ≤ j < n_qubits), compute the permuted feature index
                 π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
             then apply an RY rotation with angle:
                 angle_RY = gamma * variance[π(l,j)] * x[π(l,j)],
             followed by an RX rotation with angle:
                 angle_RX = beta * variance[π(l,j)] * x[π(l,j)].
          2. Local Entanglement Block (U_ring): Apply a ring of CNOT gates connecting each qubit to its neighbor.
          3. Global Entanglement Block (U_global): Apply all-to-all CZ gates to entangle every pair of qubits.
          4. Refined Cyclic Permutation (U_perm^(ref)): Apply a precomputed cyclic permutation operator using SWAP gates
             to redistribute feature encodings for the next layer.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80
        
        for l in range(self.layers):
            # Stage 1: Data Encoding using rotations
            for j in range(self.n_qubits):
                # Compute the permuted feature index: π(l, j) = l * n_qubits + ((j + l) % n_qubits)
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index %= num_features
                
                angle_ry = self.gamma * self.variance[feature_index] * x[feature_index]
                angle_rx = self.beta * self.variance[feature_index] * x[feature_index]
                qml.RY(phi=angle_ry, wires=[j])
                qml.RX(phi=angle_rx, wires=[j])
            
            # Stage 2: Local Entanglement Block (Ring of CNOT gates)
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_q])
            
            # Stage 3: Global Entanglement Block (All-to-All CZ connectivity)
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])
            
            # Stage 4: Refined Cyclic Permutation Operator using SWAP gates
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
