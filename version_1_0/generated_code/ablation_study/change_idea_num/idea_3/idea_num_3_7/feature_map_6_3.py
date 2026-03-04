import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualOffsetWithLightweightGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Dual-Offset with Lightweight Global Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into an 8-layer quantum circuit on a 10-qubit system.
    The input features are partitioned using a dual-offset cyclic permutation. For each layer l (with l = 1,...,8) and qubit i (with i = 1,...,10),
    the feature index is computed as follows (using 1-indexing):

        f(l, i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1,

    where δ(l) = 7 for odd layers and δ(l) = 9 for even layers. In this implementation using 0-indexing (with layer index L = l - 1
    and qubit index i from 0 to 9), the feature index is given by:

        feature_index = (i + δ * L) mod 80

    with δ = 7 when L is even (corresponding to odd layers) and δ = 9 when L is odd (corresponding to even layers).

    In each layer:
      - If the layer is odd (l odd, i.e. L even), each qubit is rotated using an R_y gate with an angle of π·x[feature_index].
      - If the layer is even (l even, i.e. L odd), each qubit is rotated using an R_y gate with angle π·x[feature_index]
        followed immediately by an R_z gate with the same angle.

    Local entanglement is applied via a nearest-neighbor ring:
      - In odd layers (l odd, L even), a CNOT gate connects each qubit i to qubit (i+1) mod 10.
      - In even layers (l even, L odd), a CZ gate connects each qubit i to qubit (i+1) mod 10.

    After processing the first 4 layers, a fixed qubit reordering operator P is applied to remix the qubit assignments.
    For example, P maps the qubit order from (0, 1, ..., 9) to (5,6,7,8,9,0,1,2,3,4) via SWAP operations.

    Finally, a lightweight global entanglement operator U_global applies CZ gates between selected qubit pairs,
    with S = {(1,5), (2,6), (3,7), (4,8), (9,10)} in 1-indexed notation, which corresponds to {(0,4), (1,5), (2,6), (3,7), (8,9)} in 0-indexed form.

    The overall unitary is given by:
      U(x) = U_global * [ (∏_{l=1}^{4} [ U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) ] )  P  (∏_{l=5}^{8} [ U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) ] ) ],
    where R(l,i) is defined as:
      - R(l,i) = R_y(π·x[feature_index]) for odd layers,
      - R(l,i) = R_y(π·x[feature_index]) · R_z(π·x[feature_index]) for even layers;
    and U_ent^(l) is the local entangling operator (CNOT ring for odd layers, CZ ring for even layers).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 9) -> None:
        """Initialize the Dual-Offset with Lightweight Global Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers in the circuit. Default is 8 (total features = 80).
            odd_offset (int, optional): Offset used in odd layers (l odd). Default is 7.
            even_offset (int, optional): Offset used in even layers (l even). Default is 9.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.odd_offset = odd_offset
        self.even_offset = even_offset
        self.total_features = n_qubits * num_layers  # Expected to be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Integrated Hybrid Feature Map with Reordering and Global Mixing.

        Args:
            x (np.ndarray): Input feature vector with shape (80,). The features should be normalized.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Process the first half of the layers (layers 1 to 4, corresponding to L = 0,1,2,3)
        for L in range(self.num_layers // 2):
            # For each qubit in layer L
            for i in range(self.n_qubits):
                if L % 2 == 0:
                    # Odd layer (l odd): use odd_offset
                    delta = self.odd_offset
                    feature_index = (i + delta * L) % self.total_features
                    angle = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])
                else:
                    # Even layer (l even): use even_offset
                    delta = self.even_offset
                    feature_index = (i + delta * L) % self.total_features
                    angle = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])
                    qml.RZ(phi=angle, wires=[i])
            
            # Apply local entanglement for layer L
            if L % 2 == 0:
                # Odd layer: use CNOT ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # Even layer: use CZ ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
        
        # Apply fixed qubit reordering operator P after the first 4 layers
        self.apply_qubit_reordering()
        
        # Process the second half of the layers (layers 5 to 8, corresponding to L = 4,5,6,7)
        for L in range(self.num_layers // 2, self.num_layers):
            for i in range(self.n_qubits):
                if L % 2 == 0:
                    # Odd layer (l odd): use odd_offset
                    delta = self.odd_offset
                    feature_index = (i + delta * L) % self.total_features
                    angle = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])
                else:
                    # Even layer (l even): use even_offset
                    delta = self.even_offset
                    feature_index = (i + delta * L) % self.total_features
                    angle = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])
                    qml.RZ(phi=angle, wires=[i])
            
            if L % 2 == 0:
                # Odd layer: use CNOT ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # Even layer: use CZ ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
        
        # Apply lightweight global entanglement operator U_global
        # Selected qubit pairs in 1-indexing: (1,5), (2,6), (3,7), (4,8), (9,10)
        # In 0-indexing, these correspond to: (0,4), (1,5), (2,6), (3,7), (8,9)
        global_pairs = [[0, 4], [1, 5], [2, 6], [3, 7], [8, 9]]
        for pair in global_pairs:
            qml.CZ(wires=pair)
            
    def apply_qubit_reordering(self) -> None:
        """Apply a fixed mid-cycle qubit reordering operator P.

        This operator reorders the qubits from the original order (0, 1, ..., 9) to (5, 6, 7, 8, 9, 0, 1, 2, 3, 4) using SWAP gates.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, i + self.n_qubits // 2])
