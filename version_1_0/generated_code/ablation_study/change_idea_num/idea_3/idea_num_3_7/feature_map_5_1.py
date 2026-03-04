import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HalfCycleQubitReorderingFeatureMap(BaseFeatureMap):
    """Half-Cycle Qubit Reordering Feature Map.

    This feature map encodes an 80-dimensional input vector into an 8-layer quantum circuit on a 10-qubit system.
    The 80 features are uniformly partitioned into 8 layers using a fixed cyclic permutation given by:

        f(l, i) = (((i - 1) + 7*(l - 1)) mod 80) + 1

    In our 0-indexed implementation (with layer index L = l - 1 and qubit index i from 0 to 9), the feature index becomes:

        feature_index = (i + 7 * L) mod 80

    In each layer, every qubit is rotated by an R_y gate with rotation angle π · x[feature_index].
    Local entanglement is created by applying a fixed pattern:
      - For odd-numbered layers (l odd, i.e. when L is even), a CNOT ring is applied (each qubit is entangled with its neighbor, with qubit 10 wrapping to qubit 1).
      - For even-numbered layers (l even, i.e. when L is odd), a CZ ring is applied instead.

    After the first 4 layers, a fixed qubit reordering operator P is applied to mix the encoded features across layers.
    For example, P maps the qubit ordering from (1, 2, ..., 10) to (6, 7, 8, 9, 10, 1, 2, 3, 4, 5), which in 0-indexed form corresponds to swapping
    qubits 0 with 5, 1 with 6, 2 with 7, 3 with 8, and 4 with 9.

    The overall unitary is given by:
      U(x) = (∏_{l=1}^{4} [ U_ent^(l) ⋅ (⊗_{i=1}^{10} R_y(π ⋅ x_{f(l,i)}) ) ]) ⋅ P ⋅ (∏_{l=5}^{8} [ U_ent^(l) ⋅ (⊗_{i=1}^{10} R_y(π ⋅ x_{f(l,i)}) ) ])
    where U_ent^(l) is a CNOT ring for odd layers and a CZ ring for even layers.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, offset: int = 7) -> None:
        """Initialize the Half-Cycle Qubit Reordering Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8 (implying a total of 80 features).
            offset (int, optional): Fixed cyclic offset used in feature indexing. Default is 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.offset = offset
        self.total_features = self.n_qubits * self.num_layers  # Expected to be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Half-Cycle Qubit Reordering Feature Map.
        
        The input x is assumed to be an 80-dimensional numpy array.
        The circuit is constructed in two parts:
          1. For layers 1 to 4 (0-indexed layers 0 to 3):
             - For each layer L and each qubit i, compute the feature index as:
                     feature_index = (i + self.offset * L) % self.total_features
             - Apply an R_y rotation with angle π * x[feature_index] on qubit i.
             - Apply a local entangling layer:
                   * If L is even (i.e. layer l is odd), use a CNOT ring.
                   * If L is odd (i.e. layer l is even), use a CZ ring.
          2. Apply a fixed qubit reordering operator P to reshuffle the qubits.
          3. For layers 5 to 8 (0-indexed layers 4 to 7): repeat the encoding and local entanglement as above.
        
        Args:
            x (np.ndarray): Input feature vector with shape (self.total_features,), i.e., (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Process the first half of the layers (layers 1 to 4, corresponding to L = 0,1,2,3)
        for L in range(self.num_layers // 2):
            # Data encoding: apply R_y rotations based on cyclically permuted features
            for i in range(self.n_qubits):
                feature_index = (i + self.offset * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            
            # Local entanglement layer:
            # Use CNOT ring for odd-numbered layers (l odd, i.e. when L is even) and CZ ring for even-numbered layers (when L is odd)
            if L % 2 == 0:
                # CNOT ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # CZ ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
        
        # Apply the fixed qubit reordering operator P
        self.apply_qubit_reordering()
        
        # Process the second half of the layers (layers 5 to 8, corresponding to L = 4,5,6,7)
        for L in range(self.num_layers // 2, self.num_layers):
            # Data encoding: apply R_y rotations
            for i in range(self.n_qubits):
                feature_index = (i + self.offset * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            
            # Local entanglement layer
            if L % 2 == 0:
                # CNOT ring for odd layers (l odd)
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # CZ ring for even layers (l even)
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])

    def apply_qubit_reordering(self) -> None:
        """Apply the fixed qubit reordering operator P.
        
        This operator reorders the qubits from the original order (0, 1, ..., 9) to (5, 6, 7, 8, 9, 0, 1, 2, 3, 4) by swapping
        qubit 0 with 5, 1 with 6, 2 with 7, 3 with 8, and 4 with 9.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, i + self.n_qubits // 2])
