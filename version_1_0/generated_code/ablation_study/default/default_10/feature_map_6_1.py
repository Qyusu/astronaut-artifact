import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridDenseLocalGlobalReUploadingMap(BaseFeatureMap):
    """Hybrid Dense Local-Global Re-uploading Map feature map.

    This feature map partitions the 80 PCA-reduced features into 8 sequential layers on a 10-qubit device.
    In each layer, every qubit undergoes an RY gate followed by an RX gate, with rotation angles computed
    as linear functions of the input feature values scaled by fixed, non-trainable PCA variance factors.
    This linear encoding emphasizes high-variance contributions without adding trainable parameters.

    After the rotations, the circuit implements a two-stage entanglement process:
      1. A first local entanglement sub-layer (U_local1) using a ring of CNOT gates captures nearest-neighbor
         correlations.
      2. A dense global entanglement sub-layer (U_global) with full all-to-all CZ connectivity reinforces
         non-local interactions.
      3. A second local entanglement sub-layer (U_local2) with nearest-neighbor CZ gates further enhances
         localized mixing.

    Additionally, a precomputed data-aware cyclic permutation operator U_perm^(MI)(l) is applied between the
    rotation and entanglement stages to cyclically reassign feature indices across qubits between layers, thus
    ensuring a balanced distribution of high-variance features. Optionally, an error mitigation operator
    (U_mit), such as one based on Bit Flip Tolerance strategies, can be inserted to counteract noise effects.

    The overall unitary for the feature map is given by:

      |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_local2 · U_global · U_local1 · (Optional: U_mit) · U_perm^(MI)(l) · ⨂₍ⱼ₌₀₎⁹ ( R_y(γ · λ_{π(l,j)} · x_{π(l,j)})  R_x(β · λ_{π(l,j)} · x_{π(l,j)}) ) ] |0⟩^(⊗10),

    where the cyclic permutation mapping for layer l and qubit j is defined as:

      π(l, j) = l * n_qubits + ((j + l) mod n_qubits),

    with λ representing the fixed PCA variance factors, γ and β are scaling parameters, and the optional
    error mitigation operator is applied if enabled.

    Hyperparameters:
      n_qubits    : int        - Number of qubits (default: 10).
      layers      : int        - Number of layers (default: 8, yielding 80 feature encodings).
      gamma       : float      - Scaling factor for RY rotations (default: 1.0).
      beta        : float      - Scaling factor for RX rotations (default: 1.0).
      variance    : np.ndarray - PCA variance factors for each feature (expected shape (80,));
                                  if None, a vector of ones is used.
      use_mitigation : bool    - Flag to apply an optional error mitigation operator (default: False).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, gamma: float = 1.0, beta: float = 1.0, 
                 variance: np.ndarray = None, use_mitigation: bool = False) -> None:
        """Initialize the Hybrid Dense Local-Global Re-uploading Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of layers. Default is 8 (total features = 80).
            gamma (float): Scaling factor for RY rotations. Default is 1.0.
            beta (float): Scaling factor for RX rotations. Default is 1.0.
            variance (np.ndarray): PCA variance factors (shape (80,)). If None, uses a vector of ones.
            use_mitigation (bool): Whether to apply the optional error mitigation operator. Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.gamma = gamma
        self.beta = beta
        self.use_mitigation = use_mitigation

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
        """Construct the quantum circuit for the Hybrid Dense Local-Global Re-uploading Map.
        
        For each layer l (0 ≤ l < layers), the following operations are applied sequentially:
          1. Data Encoding: For each qubit j, compute the feature index using the cyclic mapping:
                 π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
             then apply an RY rotation followed by an RX rotation with angles:
                 angle_RY = gamma * variance[π(l, j)] * x[π(l, j)],
                 angle_RX = beta * variance[π(l, j)] * x[π(l, j)].
          2. Data-Aware Permutation: Apply a cyclic permutation operator using SWAP gates to reassign feature indices.
          3. Optional Error Mitigation: If enabled, apply an identity operation as a placeholder for error mitigation.
          4. Local Entanglement (U_local1): Apply a ring of CNOT gates to entangle adjacent qubits.
          5. Global Entanglement (U_global): Apply an all-to-all CZ gate network to entangle all qubits.
          6. Local Entanglement (U_local2): Apply a second ring of nearest-neighbor CZ gates for further mixing.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80

        for l in range(self.layers):
            # Stage 1: Data Encoding via rotations
            for j in range(self.n_qubits):
                # Compute the permuted feature index using cyclic mapping:
                # π(l, j) = l * n_qubits + ((j + l) mod n_qubits)
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index = feature_index % num_features

                angle_ry = self.gamma * self.variance[feature_index] * x[feature_index]
                angle_rx = self.beta * self.variance[feature_index] * x[feature_index]
                qml.RY(phi=angle_ry, wires=[j])
                qml.RX(phi=angle_rx, wires=[j])

            # Stage 2: Data-Aware Cyclic Permutation Operator
            # Implemented as a series of SWAP gates to cyclically rotate the qubit ordering
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])

            # Stage 3: Optional Error Mitigation Operator (Placeholder for Bit Flip Tolerance strategies)
            if self.use_mitigation:
                for j in range(self.n_qubits):
                    qml.Identity(wires=[j])

            # Stage 4: First Local Entanglement Sub-layer (U_local1) using a ring of CNOT gates
            for j in range(self.n_qubits):
                next_j = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_j])

            # Stage 5: Global Entanglement Sub-layer (U_global) with all-to-all CZ connectivity
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])

            # Stage 6: Second Local Entanglement Sub-layer (U_local2) using a ring of CZ gates
            for j in range(self.n_qubits):
                next_j = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_j])
