import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TripleStageReUploadingMapV4(BaseFeatureMap):
    """Triple-Stage Re-uploading Map v4 feature map.

    This feature map partitions the 80-dimensional PCA-reduced input into 8 sequential layers for a 10-qubit system.
    Each layer is further subdivided into three re-uploading sub-layers, interleaved with minimal local entanglement blocks,
    followed by a dense global entanglement block and a refined cyclic permutation operator.

    The operations in each layer (indexed by l, 0 <= l < layers) are as follows:

      Sub-layer 1 (Rot^(1)_l):
        For each qubit j (0 <= j < n_qubits), compute a feature index using the mapping:
            index = l * n_qubits + ((j + l) mod n_qubits)
        and apply an RX gate with angle = beta * variance[index] * x[index] followed by an RY gate with angle =
            gamma * variance[index] * x[index].

      Then, a minimal local entanglement block (U_local_min) is applied as a ring of nearest-neighbor CZ gates.

      Sub-layer 2 (Rot^(2)_l):
        Using the same feature index for each qubit, apply an RZ gate with angle = alpha * variance[index] * x[index]
        followed by an RX gate with angle = delta * variance[index] * x[index].

      Another minimal local entanglement block (U_local_min) is applied as a ring of nearest-neighbor CZ gates.

      Sub-layer 3 (Rot^(3)_l):
        Again, for each qubit use the same feature index and apply an RY gate with angle = epsilon * variance[index] * x[index]
        followed by an RZ gate with angle = zeta * variance[index] * x[index].

      After the three sub-layers (and the two local entanglement blocks), a dense global entanglement block (U_global)
      is applied via full all-to-all CZ connectivity.

      Finally, a refined cyclic permutation operator U_perm^(ref)(l) is applied using a series of SWAP gates to redistribute
      the feature-to-qubit mapping for the next layer.

    Hyperparameters:
      n_qubits : int        - Number of qubits (default: 10).
      layers   : int        - Number of layers (default: 8, yielding 80 feature encodings).
      alpha    : float      - Scaling factor for RZ in sub-layer 2 (default: 1.0).
      beta     : float      - Scaling factor for RX in sub-layer 1 (default: 1.0).
      gamma    : float      - Scaling factor for RY in sub-layer 1 (default: 1.0).
      delta    : float      - Scaling factor for RX in sub-layer 2 (default: 1.0).
      epsilon  : float      - Scaling factor for RY in sub-layer 3 (default: 1.0).
      zeta     : float      - Scaling factor for RZ in sub-layer 3 (default: 1.0).
      variance : np.ndarray - Fixed, non-trainable PCA variance factors (expected shape (80,)); if None, defaults to ones.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, alpha: float = 1.0, beta: float = 1.0,
                 gamma: float = 1.0, delta: float = 1.0, epsilon: float = 1.0, zeta: float = 1.0,
                 variance: np.ndarray = None) -> None:
        """Initialize the Triple-Stage Re-uploading Map v4 feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            layers (int): Number of layers (default: 8, yielding 80 feature encodings).
            alpha (float): Scaling factor for RZ rotations in sub-layer 2 (default: 1.0).
            beta (float): Scaling factor for RX rotations in sub-layer 1 (default: 1.0).
            gamma (float): Scaling factor for RY rotations in sub-layer 1 (default: 1.0).
            delta (float): Scaling factor for RX rotations in sub-layer 2 (default: 1.0).
            epsilon (float): Scaling factor for RY rotations in sub-layer 3 (default: 1.0).
            zeta (float): Scaling factor for RZ rotations in sub-layer 3 (default: 1.0).
            variance (np.ndarray): Non-trainable PCA variance factors (expected shape (80,)); if None, defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.epsilon = epsilon
        self.zeta = zeta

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
        """Construct the quantum circuit for the Triple-Stage Re-uploading Map v4.

        For each layer l (0 ≤ l < layers):
          1. Sub-layer 1 (Rot^(1)_l):
             For each qubit j (0 ≤ j < n_qubits):
                - Compute feature index: index = l * n_qubits + ((j + l) % n_qubits)
                - Apply RX with angle = beta * variance[index] * x[index]
                - Apply RY with angle = gamma * variance[index] * x[index]
          2. Apply a minimal local entanglement block (U_local_min):
             For each qubit j, apply a CZ gate between qubit j and its neighbor ((j+1) mod n_qubits).
          3. Sub-layer 2 (Rot^(2)_l):
             For each qubit j, using the same feature index, apply:
                - RZ with angle = alpha * variance[index] * x[index]
                - RX with angle = delta * variance[index] * x[index]
          4. Apply another minimal local entanglement block (U_local_min) as above.
          5. Sub-layer 3 (Rot^(3)_l):
             For each qubit j, again using the same feature index, apply:
                - RY with angle = epsilon * variance[index] * x[index]
                - RZ with angle = zeta * variance[index] * x[index]
          6. Global Entanglement Block (U_global):
             Apply CZ gates for every pair of qubits (i, k) with i < k.
          7. Refined Cyclic Permutation (U_perm^(ref)):
             Apply a cyclic permutation operator via a series of SWAP gates to redistribute feature indices.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80

        for l in range(self.layers):
            # Sub-layer 1: Rot^(1)_l: RX then RY rotations
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index %= num_features
                angle_rx = self.beta * self.variance[feature_index] * x[feature_index]
                angle_ry = self.gamma * self.variance[feature_index] * x[feature_index]
                qml.RX(phi=angle_rx, wires=[j])
                qml.RY(phi=angle_ry, wires=[j])

            # Minimal Local Entanglement Block (U_local_min): Ring of CZ gates
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_q])

            # Sub-layer 2: Rot^(2)_l: RZ then RX rotations
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index %= num_features
                angle_rz = self.alpha * self.variance[feature_index] * x[feature_index]
                angle_rx_2 = self.delta * self.variance[feature_index] * x[feature_index]
                qml.RZ(phi=angle_rz, wires=[j])
                qml.RX(phi=angle_rx_2, wires=[j])

            # Apply second Minimal Local Entanglement Block (U_local_min): Ring of CZ gates
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_q])

            # Sub-layer 3: Rot^(3)_l: RY then RZ rotations
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index %= num_features
                angle_ry_3 = self.epsilon * self.variance[feature_index] * x[feature_index]
                angle_rz_3 = self.zeta * self.variance[feature_index] * x[feature_index]
                qml.RY(phi=angle_ry_3, wires=[j])
                qml.RZ(phi=angle_rz_3, wires=[j])

            # Global Entanglement Block (U_global): All-to-all CZ gates
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])

            # Refined Cyclic Permutation Operator (U_perm^(ref)): Implemented via SWAP gates
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
