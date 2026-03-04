import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StaticHighVarianceCyclicPermutationMap(BaseFeatureMap):
    """Static High-Variance Cyclic Permutation Map feature map.

    This feature map first reduces the classical data via PCA and then partitions the resulting 80-dimensional
    vector into 8 layers on a 10-qubit device. In each layer, every qubit undergoes sequential RX and RZ rotations.
    The rotation angles are computed as fixed linear functions of the corresponding input feature, scaled by
    precomputed PCA variance factors that emphasize high-variance components. After the rotations, a local entanglement
    block is applied using nearest-neighbor CZ gates to capture short-range interactions.
    A predetermined static cyclic permutation operator, implemented via SWAP gates, deterministically reassigns
    feature indices across layers, cyclically distributing high-variance features to mitigate bias and ensure thorough
    mixing. Additionally, a global entanglement block—comprising full all-to-all CZ connectivity—is injected at a
    fixed layer (here, when l == 4) to enforce robust non-local correlations.

    Overall, the circuit is constructed as:

        |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_perm^(SCHVP)(l) · ( ⊗₍ⱼ₌₀₎⁹ ( RX(α · λ_{π(l,j)} · x_{π(l,j)})  RZ(β · λ_{π(l,j)} · x_{π(l,j)}) ) ) · U_local^(l) ] |0⟩^(⊗10),

    where U_local^(l) is defined as the nearest-neighbor CZ entanglement for all layers, with an additional global
    entanglement (all-to-all CZ) inserted at l = 4, and the permutation mapping π(l, j) is given by:
        π(l, j) = l * n_qubits + ((j + l) mod n_qubits).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Static High-Variance Cyclic Permutation Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of layers. Default is 8 (yielding 80 feature encodings).
            alpha (float): Scaling factor for RX rotations. Default is 1.0.
            beta (float): Scaling factor for RZ rotations. Default is 1.0.
            variance (np.ndarray): Non-trainable PCA variance factors for the features (expected shape (80,)).
                                   If None, a vector of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta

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
        """Construct the quantum circuit for the Static High-Variance Cyclic Permutation Map.
        
        For each layer l (0 to layers-1):
          1. Apply the fixed cyclic permutation operator U_perm^(SCHVP)(l) using SWAP gates. This operator
             deterministically rotates the qubit ordering.
          2. For each qubit j, compute the permuted feature index via the mapping:
                 π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
             then apply RX and RZ rotations with angles:
                 angle_RX = alpha * variance[π(l,j)] * x[π(l,j)]
                 angle_RZ = beta * variance[π(l,j)] * x[π(l,j)]
          3. Apply a local entanglement block U_local^(l) using nearest-neighbor CZ gates in a ring configuration.
          4. Additionally, if l equals 4, inject a global entanglement block U_global with full all-to-all CZ connectivity.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with elements normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80

        for l in range(self.layers):
            # Step 1: Apply the fixed cyclic permutation operator U_perm^(SCHVP)(l).
            # Implemented as a series of SWAP gates to cyclically shift the qubit ordering.
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
            
            # Step 2: Data encoding with RX and RZ rotations using the predetermined permutation mapping.
            for j in range(self.n_qubits):
                # Compute permuted feature index: π(l, j) = l * n_qubits + ((j + l) mod n_qubits)
                permuted_offset = (j + l) % self.n_qubits
                feature_index = l * self.n_qubits + permuted_offset
                if feature_index >= num_features:
                    feature_index = feature_index % num_features
                
                angle_rx = self.alpha * self.variance[feature_index] * x[feature_index]
                angle_rz = self.beta * self.variance[feature_index] * x[feature_index]
                qml.RX(phi=angle_rx, wires=[j])
                qml.RZ(phi=angle_rz, wires=[j])
            
            # Step 3: Apply the local entanglement block U_local^(l) using nearest-neighbor CZ gates (ring configuration).
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_q])
            
            # Step 4: At layer l = 4, apply the global entanglement block U_global with full all-to-all CZ connectivity.
            if l == 4:
                for i in range(self.n_qubits - 1):
                    for k in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, k])
