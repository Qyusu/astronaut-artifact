import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformOverlapWithMildGlobalMixingFeatureMap(BaseFeatureMap):
    """Uniform Overlap with Mild Global Mixing Feature Map.

    This feature map encodes an 80-dimensional input vector into an 8-layer quantum circuit on a 10-qubit system.
    In each layer (l = 1,...,8), the 10 qubits encode a subset of the input features according to a fixed cyclic permutation
    defined by:

        f(l, i) = (((i - 1) + 7*(l - 1)) mod 80) + 1

    In a 0-indexed implementation (with layer index L = l - 1 and qubit index i from 0 to 9), this becomes:

        feature_index = (i + 7 * L) mod 80

    Each qubit is then rotated via an R_y gate with angle = π * x[feature_index], providing a linear, non-trainable encoding
    of the normalized PCA features.

    Local entanglement is applied in every layer using a nearest-neighbor CZ ring, which connects each qubit to its neighbor (with the
    last qubit wrapping to the first). After processing all layers, a mild global mixing stage is executed by applying CZ gates
    between predetermined qubit pairs (specifically, qubit 1 with 6, 2 with 7, etc.) to introduce sparse long-range correlations.

    The overall unitary operation implemented is:
      U(x) = U_global \prod_{l=1}^{8} \Big[ \Big( \prod_{i=1}^{10} CZ(i, (i mod 10)+1) \Big) \otimes_{i=1}^{10} R_y(π \; x_{(((i-1)+7(l-1)) mod 80)+1} ) \Big],
    where the global entanglement is given by:
      U_global = \prod_{i=1}^{5} CZ(i, i+5) 
    (using 1-indexing; in 0-indexing, this corresponds to entangling qubit 0 with 5, 1 with 6, etc.).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, offset: int = 7) -> None:
        """Initialize the Uniform Overlap with Mild Global Mixing Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8 (total features = n_qubits * num_layers = 80).
            offset (int, optional): Fixed cyclic offset for feature indexing. Default is 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.offset: int = offset
        self.total_features: int = self.n_qubits * self.num_layers  # Expected to be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        The input vector x (of shape (80,)) is divided into 8 layers. For each layer L (0-indexed), the following operations are performed:
          1. For each qubit i (0-indexed), compute the feature index using:
                 feature_index = (i + self.offset * L) % self.total_features
          2. Apply an R_y rotation on qubit i with angle = π * x[feature_index].
          3. Establish local entanglement by applying a nearest-neighbor CZ ring:
                 For each qubit i, entangle it with qubit (i+1) mod n_qubits.
          
        After processing all layers, a mild global mixing stage is applied by entangling predetermined qubit pairs using CZ gates:
                 For i = 0,...,4, apply CZ between qubit i and qubit i+5.
        
        Args:
            x (np.ndarray): Input feature vector with shape (self.total_features,), i.e., (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Process each layer sequentially
        for L in range(self.num_layers):
            # Data encoding: apply R_y rotations based on cyclically permuted features
            for i in range(self.n_qubits):
                feature_index = (i + self.offset * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            
            # Local entanglement: apply a nearest-neighbor CZ ring
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, target])
        
        # Mild global mixing: entangle predetermined qubit pairs
        # For a 10-qubit system, entangle qubit 0 with 5, 1 with 6, 2 with 7, 3 with 8, and 4 with 9
        for i in range(self.n_qubits // 2):
            qml.CZ(wires=[i, i + self.n_qubits // 2])
