import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TripleStageReUploadingMapV4(BaseFeatureMap):
    """Triple-Stage Re-uploading Map v4 feature map.

    This feature map partitions the 80-dimensional PCA-reduced input into 8 sequential layers for a 10-qubit device.
    Each layer is divided into three re-uploading sub-layers with interleaved minimal local entanglement blocks, followed
    by a dense global entanglement block and a refined cyclic permutation operator.

    In each layer l (0-indexed):
      - Sub-layer 1 (Rot^(1)_l): For each qubit j, compute the feature index as
            f(l, j) = l * n_qubits + ((j + l) mod n_qubits),
        and apply an RX gate with angle = beta * variance[f(l,j)] * x[f(l,j)] followed by an
        RY gate with angle = gamma * variance[f(l,j)] * x[f(l,j)].

      - Then, apply a minimal local entanglement block (U_local_min) by executing CZ gates between each qubit and its
        immediate neighbor (ring configuration).

      - Sub-layer 2 (Rot^(2)_l): For each qubit (using the same feature index), apply an RY gate with angle =
            delta * variance[f(l,j)] * x[f(l,j)] followed by an RZ gate with angle = alpha * variance[f(l,j)] * x[f(l,j)].

      - Apply a second minimal local entanglement block (U_local_min) as above.

      - Global Entanglement Block (U_global): Apply full all-to-all CZ connectivity among all qubits.

      - Refined Cyclic Permutation (U_perm^(ref)): Finally, apply a cyclic permutation operator via SWAP gates to
        redistribute the feature mapping for the next layer.

    The overall unitary is given by:
      |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_perm^(ref)(l) · U_global · ( U_local_min · Rot^(2)_l · Rot^(1)_l ) ] |0⟩^(⊗10).

    Hyperparameters:
      n_qubits : int        - Number of qubits (default: 10).
      layers   : int        - Number of layers (default: 8, yielding 80 feature encodings).
      alpha    : float      - Scaling factor for RZ rotations in sub-layer 2 (default: 1.0).
      beta     : float      - Scaling factor for RX rotations in sub-layer 1 (default: 1.0).
      gamma    : float      - Scaling factor for RY rotations in sub-layer 1 (default: 1.0).
      delta    : float      - Scaling factor for RY rotations in sub-layer 2 (default: 1.0).
      variance : np.ndarray - Fixed, non-trainable PCA variance factors (expected shape (80,)); if None, defaults to ones.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8,
                 alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0,
                 delta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Triple-Stage Re-uploading Map v4 feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            layers (int): Number of layers (default: 8, yielding 80 feature encodings).
            alpha (float): Scaling factor for RZ rotations in sub-layer 2 (default: 1.0).
            beta (float): Scaling factor for RX rotations in sub-layer 1 (default: 1.0).
            gamma (float): Scaling factor for RY rotations in sub-layer 1 (default: 1.0).
            delta (float): Scaling factor for RY rotations in sub-layer 2 (default: 1.0).
            variance (np.ndarray): Non-trainable PCA variance factors (expected shape (80,)); if None, a vector of ones is used.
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
        """Construct the quantum circuit for the Triple-Stage Re-uploading Map v4.

        For each layer l (0 ≤ l < layers):
          1. Sub-layer 1 (Rot^(1)_l):
             For each qubit j (0 ≤ j < n_qubits):
               - Compute feature index: index = l * n_qubits + ((j + l) % n_qubits)
               - Apply RX with angle = beta * variance[index] * x[index]
               - Apply RY with angle = gamma * variance[index] * x[index]
          2. Minimal Local Entanglement (U_local_min):
             For each qubit j, apply a CZ gate between qubit j and its neighbor ((j+1) mod n_qubits).
          3. Sub-layer 2 (Rot^(2)_l):
             For each qubit j (using the same feature index), apply:
               - RY with angle = delta * variance[index] * x[index]
               - RZ with angle = alpha * variance[index] * x[index]
          4. Apply a second Minimal Local Entanglement Block (U_local_min) as in step 2.
          5. Global Entanglement (U_global):
             For every pair of qubits (i, k) with i < k, apply a CZ gate.
          6. Refined Cyclic Permutation (U_perm^(ref)):
             Apply SWAP gates in a chain to cyclically permute the qubit ordering.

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
                # Apply RX then RY
                qml.RX(phi=self.beta * self.variance[feature_index] * x[feature_index], wires=[j])
                qml.RY(phi=self.gamma * self.variance[feature_index] * x[feature_index], wires=[j])
            
            # Minimal Local Entanglement Block (U_local_min): Ring of CZ gates
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_q])
            
            # Sub-layer 2: Rot^(2)_l: RY then RZ rotations
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index %= num_features
                qml.RY(phi=self.delta * self.variance[feature_index] * x[feature_index], wires=[j])
                qml.RZ(phi=self.alpha * self.variance[feature_index] * x[feature_index], wires=[j])
            
            # Second Minimal Local Entanglement Block (U_local_min): Ring of CZ gates
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_q])
            
            # Global Entanglement Block (U_global): All-to-all CZ gates
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])
            
            # Refined Cyclic Permutation Operator (U_perm^(ref)) via SWAP gates
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
