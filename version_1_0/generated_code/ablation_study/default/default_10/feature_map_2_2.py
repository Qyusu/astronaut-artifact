import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class WeightedCyclicGlobalConnectivityMap(BaseFeatureMap):
    """Weighted Cyclic Global Connectivity Map feature map.

    This feature map divides the 80-dimensional input vector cyclically into 8 segments, with each segment
    corresponding to one encoding layer on a 10-qubit system. In each layer, every qubit receives two rotation
    gates, RX and RZ, whose rotation angles are computed as linear functions of the corresponding input feature
    and scaled by non-trainable PCA variance factors. After the rotations, a local entanglement block is applied
    using nearest-neighbor CZ gates arranged in a ring to connect adjacent qubits. This is followed by a cyclic
    permutation layer that mixes feature representations across qubits. In addition, at layer 4 an extra global
    entanglement block featuring full all-to-all CZ connectivity is introduced to capture non-local correlations.

    The overall circuit is defined as:

        |Φ(x)⟩ = (∏_{l=0}^{7} [ U_{perm}^{(l)} · U_{local}^{(l)} ]) |0⟩^(⊗10),

    where
        U_{local}^{(l)} = ( ⊗_{j=1}^{10} ( RX(α · λ_{10*l+j} · x_{10*l+j}) · RZ(β · λ_{10*l+j} · x_{10*l+j}) ) ) · U_{CZ}^{(l)},
    with U_{CZ}^{(l)} comprising nearest-neighbor CZ gates, and U_{perm}^{(l)} being the cyclic permutation operator
    implemented via SWAP gates. At l = 4, an additional global entanglement block is applied:
        U_{global} = ∏_{i < k} CZ_{i,k}.

    Hyperparameters:
      n_qubits: int
          Number of qubits; default is 10.
      layers: int
          Number of layers; default is 8 (yielding 80 feature encodings).
      alpha: float
          Scaling factor for the RX rotations; default is 1.0.
      beta: float
          Scaling factor for the RZ rotations; default is 1.0.
      variance: np.ndarray or None
          Non-trainable PCA variance factors for each feature (expected shape (80,)).
          If None, a vector of ones is used.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Weighted Cyclic Global Connectivity Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            layers (int, optional): Number of encoding layers. Default is 8.
            alpha (float, optional): Scaling factor for RX rotations. Default is 1.0.
            beta (float, optional): Scaling factor for RZ rotations. Default is 1.0.
            variance (np.ndarray, optional): PCA variance factors for each of the 80 features. If None, uses ones.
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

        total_features = self.n_qubits * self.layers
        if total_features != 80:
            print(f"Warning: n_qubits * layers = {total_features} != 80. The input vector will be cycled through if necessary.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Weighted Cyclic Global Connectivity Map.
        
        For each layer l (0 to 7), the circuit performs the following operations:
          1. Encodes 10 features using RX and RZ rotations on each qubit, with angles computed as:
             angle_RX = α * λ * x and angle_RZ = β * λ * x, where λ is the PCA variance factor for the feature.
          2. Applies a local entanglement block using nearest-neighbor CZ gates in a ring configuration.
          3. At layer l = 4, an additional global entanglement block with full all-to-all CZ connectivity is applied.
          4. Applies a cyclic permutation (using SWAP gates) to mix feature representations across qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80

        for l in range(self.layers):
            # Step 1: Data encoding with RX and RZ rotations
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + j
                if feature_index >= num_features:
                    feature_index = feature_index % num_features
                lambda_factor = self.variance[feature_index]
                angle_rx = self.alpha * lambda_factor * x[feature_index]
                angle_rz = self.beta * lambda_factor * x[feature_index]

                qml.RX(phi=angle_rx, wires=[j])
                qml.RZ(phi=angle_rz, wires=[j])
            
            # Step 2: Local entanglement block using nearest-neighbor CZ gates (ring configuration)
            for j in range(self.n_qubits):
                next_j = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_j])
            
            # Step 3: At layer 4, apply additional global entanglement block with full all-to-all CZ connectivity
            if l == 4:
                for i in range(self.n_qubits - 1):
                    for k in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, k])
            
            # Step 4: Cyclic permutation operator implemented via a series of SWAP gates
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
