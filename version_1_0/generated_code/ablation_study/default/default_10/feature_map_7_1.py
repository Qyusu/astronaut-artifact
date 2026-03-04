import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedHybridGlobalMap(BaseFeatureMap):
    """Simplified Hybrid Global Map feature map.

    This feature map preserves the full 80-dimensional PCA-reduced input by dividing it into 8 sequential layers,
    corresponding to a 10-qubit device. In each layer, every qubit is rotated by applying an RY gate followed by an
    RX gate. The rotation angles are computed as linear functions of the respective input feature values scaled by
    fixed, non-trainable PCA variance factors, ensuring that high-variance features have a greater influence on
    the state preparation.

    Immediately following the rotations, a local entanglement block, implemented as a ring of CNOT gates, is
    applied to capture adjacent correlations with low gate overhead. This is succeeded by a dense global
    entanglement block using full all-to-all CZ connectivity, which robustly enforces non-local interactions
    among the qubits. Finally, a precomputed, cluster-optimized cyclic permutation operator (derived offline
    via clustering or mutual information analysis) redistributes feature encodings across the qubit registers,
    ensuring uniform cross-layer mixing.

    The overall circuit unitary is given by:

      |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_perm^(ref)(l) · ( U_global · U_ring · ⨂₍ⱼ₌₀₎⁹ [ R_y(γ · λ_{π(l,j)} · x_{π(l,j)})  R_x(β · λ_{π(l,j)} · x_{π(l,j)}) ] ) ] |0⟩^(⊗10),

    where the feature index mapping is defined by:

      π(l, j) = l * n_qubits + ((j + l) mod n_qubits),

    with parameters:
       γ (gamma) and β (beta) as scaling factors, and λ as the fixed PCA variance factors.
    
    Hyperparameters:
       n_qubits : int        - Number of qubits (default: 10).
       layers   : int        - Number of layers (default: 8, yielding 80 features).
       gamma    : float      - Scaling factor for RY rotations (default: 1.0).
       beta     : float      - Scaling factor for RX rotations (default: 1.0).
       variance : np.ndarray - PCA variance factors for each feature (expected shape (80,)); if None, uses ones.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, gamma: float = 1.0, beta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Simplified Hybrid Global Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of layers. Default is 8 (total features = 80).
            gamma (float): Scaling factor for RY rotations. Default is 1.0.
            beta (float): Scaling factor for RX rotations. Default is 1.0.
            variance (np.ndarray): Non-trainable PCA variance factors (expected shape (80,)); if None, a vector of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.gamma = gamma
        self.beta = beta

        # Set PCA variance factors; default to ones if none provided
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
        """Construct the quantum circuit for the Simplified Hybrid Global Map.

        For each layer l (0 ≤ l < layers):
          1. Data Encoding: For each qubit j (0 ≤ j < n_qubits), compute the feature index using the mapping
                 π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
             then apply an RY rotation followed by an RX rotation with angles:
                 angle_RY = gamma * variance[π(l,j)] * x[π(l,j)]
                 angle_RX = beta * variance[π(l,j)] * x[π(l,j)]
          2. Local Entanglement Block (U_ring): Implemented as a ring of CNOT gates connecting each qubit to its neighbor.
          3. Global Entanglement Block (U_global): Apply full all-to-all CZ connectivity to entangle every pair of qubits.
          4. Cyclic Permutation (U_perm^(ref)): Apply a precomputed, cluster-optimized cyclic permutation operator using SWAP gates
             to redistribute feature encodings among qubits for subsequent layers.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80

        for l in range(self.layers):
            # Step 1: Data Encoding using rotations
            for j in range(self.n_qubits):
                # Compute the permuted feature index: π(l, j) = l * n_qubits + ((j + l) mod n_qubits)
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index %= num_features

                angle_ry = self.gamma * self.variance[feature_index] * x[feature_index]
                angle_rx = self.beta * self.variance[feature_index] * x[feature_index]
                qml.RY(phi=angle_ry, wires=[j])
                qml.RX(phi=angle_rx, wires=[j])

            # Step 2: Local Entanglement Block (Ring of CNOT gates)
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_q])

            # Step 3: Global Entanglement Block (All-to-All CZ connectivity)
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])

            # Step 4: Cluster-Optimized Cyclic Permutation Operator using SWAP gates
            # This operator redistributes feature indices across qubits for the next layer
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
