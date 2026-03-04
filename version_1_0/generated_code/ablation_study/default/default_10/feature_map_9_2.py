import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingBasisReUploadingMapV3(BaseFeatureMap):
    """Alternating Basis Re-uploading Map v3 feature map.

    This feature map partitions the 80-dimensional PCA-reduced input into 8 layers for a 10-qubit device.
    Each layer is further subdivided into two sub-layers, implementing a re-uploading scheme in two stages:

    Sub-layer 1 (Rot^(1)_l):
      For each qubit, an RX gate is applied followed by an RY gate. The rotation angles are computed as
      linear functions of the corresponding feature value and scaled by fixed PCA variance factors. 
      Specifically, the RX rotation uses a scaling factor β and the RY rotation uses a scaling factor γ.

    After Rot^(1)_l, a local entanglement block (U_NN) is applied, implemented as a ring of nearest-neighbor CZ gates,
    to capture short-range correlations.

    Sub-layer 2 (Rot^(2)_l):
      Subsequently, each qubit undergoes a second round of rotations: an RY gate followed by an RZ gate.
      Here, the RY rotation is scaled by a parameter δ and the RZ rotation by a parameter α.

    Following the two re-uploading sub-layers, a dense global entanglement block (U_global) is applied via full
    all-to-all CZ connectivity to capture non-local interactions. Finally, a precomputed, cluster-optimized cyclic
    permutation operator (U_perm^(cluster)) is applied (via SWAP gates) to redistribute the feature-to-qubit
    mapping for the subsequent layer.

    The feature index for a given layer l and qubit j is computed using the mapping:
        π(l, j) = l * n_qubits + ((j + l) mod n_qubits)
    ensuring that each layer uses 10 features (totaling 80 features over 8 layers).

    Overall, the unitary implemented is:
        |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_perm^(cluster)(l) · U_global · (U_NN · Rot^(2)_l · Rot^(1)_l) ] |0⟩^(⊗10).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, alpha: float = 1.0, beta: float = 1.0,
                 gamma: float = 1.0, delta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Alternating Basis Re-uploading Map v3 feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            layers (int): Number of layers (default: 8, yielding 80 feature encodings).
            alpha (float): Scaling factor for the RZ rotations in sub-layer 2 (default: 1.0).
            beta (float): Scaling factor for the RX rotations in sub-layer 1 (default: 1.0).
            gamma (float): Scaling factor for the RY rotations in sub-layer 1 (default: 1.0).
            delta (float): Scaling factor for the RY rotations in sub-layer 2 (default: 1.0).
            variance (np.ndarray): Non-trainable PCA variance factors (expected shape (80,)).
                                   If None, a vector of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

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
        """Construct the quantum circuit for the Alternating Basis Re-uploading Map v3.

        For each layer l (0 ≤ l < layers):
          1. Sub-layer 1 (Rot^(1)_l):
             For each qubit j (0 ≤ j < n_qubits), compute the permuted feature index:
                 index = l * n_qubits + ((j + l) % n_qubits)
             then apply:
                 - R_X with angle = beta * variance[index] * x[index]
                 - R_Y with angle = gamma * variance[index] * x[index]
          2. Local Entanglement (U_NN):
             Apply a ring of nearest-neighbor CZ gates (for each qubit, CZ with its neighbor).
          3. Sub-layer 2 (Rot^(2)_l):
             For each qubit j, using the same feature index computed above, apply:
                 - R_Y with angle = delta * variance[index] * x[index]
                 - R_Z with angle = alpha * variance[index] * x[index]
          4. Global Entanglement (U_global):
             Apply all-to-all CZ gates (for every pair of qubits i < k).
          5. Permutation (U_perm^(cluster)):
             Apply a cyclic permutation operator via a series of SWAP gates to redistribute the feature mapping.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expect 80
        
        for l in range(self.layers):
            # Sub-layer 1: Rot^(1)_l
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index %= num_features
                angle_rx = self.beta * self.variance[feature_index] * x[feature_index]
                angle_ry = self.gamma * self.variance[feature_index] * x[feature_index]
                qml.RX(phi=angle_rx, wires=[j])
                qml.RY(phi=angle_ry, wires=[j])
            
            # Local Entanglement Block (U_NN): Ring of nearest-neighbor CZ gates
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_q])
            
            # Sub-layer 2: Rot^(2)_l
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index %= num_features
                angle_ry_2 = self.delta * self.variance[feature_index] * x[feature_index]
                angle_rz = self.alpha * self.variance[feature_index] * x[feature_index]
                qml.RY(phi=angle_ry_2, wires=[j])
                qml.RZ(phi=angle_rz, wires=[j])
            
            # Global Entanglement Block (U_global): All-to-all CZ connectivity
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])
            
            # Permutation Block (U_perm^(cluster)): Apply cyclic permutation via SWAP gates
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
