import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualStageDataAwareCyclicMap(BaseFeatureMap):
    """Dual-Stage Data-Aware Cyclic Map feature map.

    This feature map partitions the 80 PCA-reduced features into 8 layers for execution on a 10-qubit device,
    thereby preserving the full resolution of the input data. In each layer, every qubit is encoded by applying
    an RX gate followed by an RZ gate, where the rotation angles are computed as linear functions of the corresponding
    input feature and scaled by fixed PCA variance factors to emphasize high-variance contributions.

    After the rotation stage, the circuit implements a two-stage entanglement process. First, a local entanglement
    block (U_local) using nearest-neighbor CZ gates establishes immediate correlations among adjacent qubits.
    Next, a global entanglement block (U_global) with all-to-all CZ connectivity reinforces non-local interdependencies.

    Finally, a statically precomputed, data-aware cyclic permutation operator (U_perm^(d)) is applied to
    redistribute the feature assignments among qubits for subsequent layers, ensuring balanced and diversified
    feature mixing across the circuit. This design, while strictly linear and non-trainable, serves as a modular
    groundwork for future adaptations incorporating error mitigation and adaptive entanglement tuning.

    The overall unitary is given by:

      |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_perm^(d)(l) · ( U_global · U_local · ⨂₍ⱼ₌₁₎¹⁰ ( RX(α · λ_{π(l,j)} · x_{π(l,j)})  RZ(β · λ_{π(l,j)} · x_{π(l,j)}) ) ) ] |0⟩^(⊗10),

    where for each layer l and qubit j the feature index is determined by the fixed cyclic permutation mapping
      π(l, j) = l * n_qubits + ((j + l) mod n_qubits).

    Hyperparameters:
      n_qubits : int        - Number of qubits (default: 10).
      layers   : int        - Number of layers (default: 8, yielding 80 feature encodings).
      alpha    : float      - Scaling factor for RX rotations (default: 1.0).
      beta     : float      - Scaling factor for RZ rotations (default: 1.0).
      variance : np.ndarray - PCA variance factors for each feature (expected shape (80,));
                               if None, a vector of ones is used.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, alpha: float = 1.0, beta: float = 1.0,
                 variance: np.ndarray = None) -> None:
        """Initialize the Dual-Stage Data-Aware Cyclic Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of layers. Default is 8 (total features = 80).
            alpha (float): Scaling factor for RX rotations. Default is 1.0.
            beta (float): Scaling factor for RZ rotations. Default is 1.0.
            variance (np.ndarray): Non-trainable PCA variance factors (shape (80,)). If None, defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta

        # If no PCA variance factors are provided, use a vector of ones
        if variance is None:
            self.variance = np.ones(80)
        else:
            self.variance = variance

        if self.variance.shape[0] != 80:
            raise ValueError("Variance array must have 80 elements.")

        total_features = self.n_qubits * self.layers
        if total_features != 80:
            print(f"Warning: n_qubits * layers = {total_features} != 80. The input feature vector will be cycled accordingly.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Stage Data-Aware Cyclic Map.
        
        For each layer l (0 ≤ l < layers):
          1. Data Encoding: For each qubit j (0 ≤ j < n_qubits), compute the feature index using the fixed cyclic
             permutation mapping:
                   π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
             and apply an RX rotation followed by an RZ rotation with angles:
                   angle_RX = alpha * variance[π(l,j)] * x[π(l,j)]
                   angle_RZ = beta * variance[π(l,j)] * x[π(l,j)]
          2. Local Entanglement (U_local): Apply a ring of nearest-neighbor CZ gates to entangle adjacent qubits.
          3. Global Entanglement (U_global): Apply an all-to-all CZ gate network to entangle all qubits.
          4. Data-Aware Permutation (U_perm^(d)): Apply a fixed cyclic permutation operator using SWAP gates to
             rotate the feature-to-qubit mapping for the next layer.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80

        for l in range(self.layers):
            # Stage 1: Data Encoding via RX and RZ rotations
            for j in range(self.n_qubits):
                # Compute the permuted feature index according to the cyclic mapping
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index = feature_index % num_features

                angle_rx = self.alpha * self.variance[feature_index] * x[feature_index]
                angle_rz = self.beta * self.variance[feature_index] * x[feature_index]
                qml.RX(phi=angle_rx, wires=[j])
                qml.RZ(phi=angle_rz, wires=[j])
            
            # Stage 2: Local Entanglement Block (U_local): Nearest-neighbor CZ gates in a ring
            for j in range(self.n_qubits):
                next_j = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_j])

            # Stage 3: Global Entanglement Block (U_global): All-to-all CZ connectivity
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])

            # Stage 4: Data-Aware Cyclic Permutation Operator (U_perm^(d)):
            # Implemented as a series of SWAP gates to cyclically rotate the qubit ordering
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
