import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MidCycleGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Mid-Cycle Global Entanglement Feature Map.
    
    This feature map encodes an 80-dimensional PCA-reduced input into an 8-layer quantum circuit on a 10-qubit device.
    The 80 input features are distributed uniformly across 8 layers via a dual-offset cyclic permutation. For each layer l (1 ≤ l ≤ 8) and qubit i (1 ≤ i ≤ 10),
    the feature index is defined as:

         f(l, i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1,

    where δ(l) = 7 for odd layers and δ(l) = 11 for even layers. In our 0-indexed implementation (with layer index L = l - 1 and qubit index i in {0, …, 9}),
    the effective feature index is computed as:

         feature_index = (i + δ * L) mod 80,

    with δ = 7 when L is even (corresponding to odd layers) and δ = 11 when L is odd (corresponding to even layers).

    In odd layers, each qubit is rotated by an R_y gate with angle π · x[feature_index].
    In even layers, each qubit is rotated by an R_y gate with angle π · x[feature_index] followed immediately by an R_z gate with the same angle
    to capture complementary phase information.

    Local entanglement is implemented via a nearest-neighbor ring: CNOT gates are used in odd layers, and CZ gates in even layers.

    After processing the first 4 layers, a fixed qubit reordering operator P is applied to remix the qubit order. For example, P remaps the qubit ordering
    from (0, 1, …, 9) to (5, 6, 7, 8, 9, 0, 1, 2, 3, 4) using SWAP operations.

    Immediately thereafter, a fixed global entanglement stage U_global is applied, which applies CZ gates on predetermined qubit pairs
    S = { (0,5), (1,6), (2,7), (3,8), (4,9) } to integrate global correlations in a non-trainable way.

    The overall unitary transformation is given by:

      U(x) = [ (∏_{l=1}^{4} U_ent^(l) ⊗ (⊗_{i=0}^{9} R(l,i)) )  ·  P  ·  U_global  ·  (∏_{l=5}^{8} U_ent^(l) ⊗ (⊗_{i=0}^{9} R(l,i)) ) ],

    where the single-qubit rotation R(l,i) is defined as:
      - R(l,i) = R_y(π · x[feature_index])                  if l is odd
      - R(l,i) = R_y(π · x[feature_index]) · R_z(π · x[feature_index])  if l is even,

    and the local entanglement U_ent^(l) is implemented as:
      - U_ent^(l) = ∏_{i=0}^{9} CNOT(i, (i+1) mod 10)           if l is odd
      - U_ent^(l) = ∏_{i=0}^{9} CZ(i, (i+1) mod 10)             if l is even.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 11) -> None:
        """Initialize the Mid-Cycle Global Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8 (yielding a total of 80 features).
            odd_offset (int, optional): Offset for feature indexing in odd layers. Default is 7.
            even_offset (int, optional): Offset for feature indexing in even layers. Default is 11.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.odd_offset = odd_offset
        self.even_offset = even_offset
        self.total_features = n_qubits * num_layers  # Expected to be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Mid-Cycle Global Entanglement Feature Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). It is assumed to be normalized.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")

        # Apply the first block: layers 1 to 4 (0-indexed layers 0 to 3)
        for L in range(self.num_layers // 2):
            self._apply_layer(L, x)

        # Apply fixed qubit reordering operator P
        self._apply_reordering()

        # Apply fixed global entanglement operator U_global
        self._apply_global_entanglement()

        # Apply the second block: layers 5 to 8 (0-indexed layers 4 to 7)
        for L in range(self.num_layers // 2, self.num_layers):
            self._apply_layer(L, x)

    def _apply_layer(self, L: int, x: np.ndarray) -> None:
        """Apply data encoding and local entanglement for layer L.

        Args:
            L (int): 0-indexed layer number (0 ≤ L < 8).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Determine the offset to use based on layer parity
        if L % 2 == 0:
            # For odd layers (l odd), use odd_offset = 7
            delta = self.odd_offset
        else:
            # For even layers (l even), use even_offset = 11
            delta = self.even_offset

        # Data encoding: for each qubit i
        for i in range(self.n_qubits):
            feature_index = (i + delta * L) % self.total_features
            angle = np.pi * x[feature_index]
            # Apply R_y rotation for all layers
            qml.RY(phi=angle, wires=[i])
            # In even layers (L odd), additionally apply R_z rotation
            if L % 2 == 1:
                qml.RZ(phi=angle, wires=[i])

        # Local entanglement: apply a nearest-neighbor ring
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            if L % 2 == 0:
                # Odd layers: use CNOT gates
                qml.CNOT(wires=[i, target])
            else:
                # Even layers: use CZ gates
                qml.CZ(wires=[i, target])

    def _apply_reordering(self) -> None:
        """Apply a fixed qubit reordering operator P.

        This operator reorders the qubits from (0, 1, …, 9) to (5, 6, 7, 8, 9, 0, 1, 2, 3, 4),
        which can be implemented by applying SWAP gates between qubit pairs (0,5), (1,6), (2,7), (3,8), and (4,9).
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, i + self.n_qubits // 2])

    def _apply_global_entanglement(self) -> None:
        """Apply the fixed global entanglement operator U_global.

        This operator applies CZ gates between the qubit pairs in the set S:
            S = { (0,5), (1,6), (2,7), (3,8), (4,9) } (in 0-indexed notation).
        """
        global_pairs = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]
        for pair in global_pairs:
            qml.CZ(wires=pair)
