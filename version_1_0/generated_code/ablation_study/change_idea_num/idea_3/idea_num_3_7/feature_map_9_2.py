import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualOffsetStandardizedFeatureMap(BaseFeatureMap):
    """Dual-Offset Standardized Feature Map.

    This feature map encodes an 80-dimensional (PCA-reduced) input vector into an 8-layer quantum circuit on a 10-qubit device.
    The input features are partitioned across 8 layers via a cyclic permutation with two offsets. For each layer l (1-indexed) and qubit i (1-indexed),
    the feature index is defined as:

        f(l, i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1,

    where δ(l) = 7 for odd layers and δ(l) = 11 for even layers. In this implementation using 0-indexing (with layer index L = l - 1 and qubit index i in {0,...,9}),
    the effective feature index is computed as:

        feature_index = (i + δ * L) mod 80,

    with δ = 7 when L is even (corresponding to odd layers) and δ = 11 when L is odd (corresponding to even layers).

    In odd layers, each qubit is subjected to an R_y rotation with angle π·x[feature_index].
    In even layers, each qubit receives an R_y rotation (angle π·x[feature_index]) followed immediately by an R_z rotation (angle π·x[feature_index])
    to capture complementary phase information.

    Local entanglement is implemented via a nearest-neighbor ring: a CNOT ring is applied in odd layers and a CZ ring in even layers.

    After processing the first 4 layers, a fixed qubit reordering operator P is applied to remix the qubit order; for example,
    P maps the qubit ordering from (0, 1, ..., 9) to (5, 6, 7, 8, 9, 0, 1, 2, 3, 4).

    Finally, a fixed global entanglement stage U_global applies CZ gates on predetermined qubit pairs, namely S = {(0,5), (1,6), (2,7), (3,8), (4,9)}.

    The overall unitary transformation is given by:

        U(x) = U_global · [ (∏_{l=1}^{4} (U_ent^(l) ⊗ (⊗_{i=0}^{9} R(l,i))) ) · P · (∏_{l=5}^{8} (U_ent^(l) ⊗ (⊗_{i=0}^{9} R(l,i))) ) ],

    where for each layer l:
      - R(l,i) = R_y(π·x[feature_index])               if l is odd (L even)
      - R(l,i) = R_y(π·x[feature_index]) · R_z(π·x[feature_index])  if l is even (L odd)
    and
      - U_ent^(l) = ∏_{i=0}^{9} CNOT(i, (i+1) mod 10)   if l is odd (L even)
      - U_ent^(l) = ∏_{i=0}^{9} CZ(i, (i+1) mod 10)      if l is even (L odd).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 11) -> None:
        """Initialize the Dual-Offset Standardized Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8 (implying total features = 80).
            odd_offset (int, optional): Offset used for feature indexing in odd layers. Default is 7.
            even_offset (int, optional): Offset used for feature indexing in even layers. Default is 11.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.odd_offset = odd_offset
        self.even_offset = even_offset
        self.total_features = n_qubits * num_layers  # Expected to be 80
        
        # Fixed qubit reordering operator P: maps (0,1,...,9) to (5,6,7,8,9,0,1,2,3,4)
        self.permutation = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
        
        # Fixed global entanglement set S in 0-indexed notation: {(0,5), (1,6), (2,7), (3,8), (4,9)}
        self.global_pairs = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Dual-Offset Standardized Feature Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). It should be normalized (e.g., to [0, 1]).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Process layers 1 to 4 (0-indexed layers 0 to 3)
        for L in range(0, self.num_layers // 2):
            self._apply_layer(L, x)
        
        # Apply the fixed qubit reordering operator P
        self._apply_permutation(self.permutation)
        
        # Process layers 5 to 8 (0-indexed layers 4 to 7)
        for L in range(self.num_layers // 2, self.num_layers):
            self._apply_layer(L, x)
        
        # Apply the fixed global entanglement operator U_global
        self._apply_global_entanglement()

    def _apply_layer(self, L: int, x: np.ndarray) -> None:
        """Apply data encoding and local entanglement for layer L (0-indexed).

        Args:
            L (int): Layer index (0 ≤ L < 8).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Determine the offset (delta) based on layer parity
        if L % 2 == 0:
            # When L is even (corresponding to odd layers in 1-indexing), use odd_offset
            delta = self.odd_offset
        else:
            # When L is odd (corresponding to even layers in 1-indexing), use even_offset
            delta = self.even_offset
        
        # Data encoding: for each qubit i
        for i in range(self.n_qubits):
            feature_index = (i + delta * L) % self.total_features
            angle = np.pi * x[feature_index]
            qml.RY(phi=angle, wires=[i])
            if L % 2 == 1:
                # In even layers (L odd): apply additional R_z rotation
                qml.RZ(phi=angle, wires=[i])
        
        # Local entanglement: apply a nearest-neighbor ring
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            if L % 2 == 0:
                # In odd layers (L even): use a CNOT ring
                qml.CNOT(wires=[i, target])
            else:
                # In even layers (L odd): use a CZ ring
                qml.CZ(wires=[i, target])

    def _apply_permutation(self, permutation: list) -> None:
        """Apply a fixed qubit reordering operator using SWAP gates via cycle decomposition.

        Args:
            permutation (list): A list of length n_qubits representing the new qubit ordering.
        """
        n = self.n_qubits
        visited = [False] * n
        for i in range(n):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = permutation[j]
                if len(cycle) > 1:
                    # Decompose the cycle into SWAP operations
                    for idx in range(len(cycle) - 1, 0, -1):
                        qml.SWAP(wires=[cycle[0], cycle[idx]])

    def _apply_global_entanglement(self) -> None:
        """Apply the fixed global entanglement operator U_global.

        This operator applies CZ gates on the predetermined qubit pairs in the set S:
            S = {(0,5), (1,6), (2,7), (3,8), (4,9)} (0-indexed).
        """
        for pair in self.global_pairs:
            qml.CZ(wires=pair)
