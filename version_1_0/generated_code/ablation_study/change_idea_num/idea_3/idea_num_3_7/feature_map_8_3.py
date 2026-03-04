import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MidCycleGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Mid-Cycle Global Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input into an 8-layer quantum circuit on a 10-qubit device.
    The 80 features are partitioned using a dual-offset scheme. For each layer l (1 ≤ l ≤ 8) and qubit i (1 ≤ i ≤ 10),
    the feature index is defined as:

      f(l, i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1,

    where δ(l) = 7 for odd layers and δ(l) = 11 for even layers. In this implementation using 0-indexing (with layer index L = l - 1
    and qubit index i in {0,...,9}), the effective feature index is computed as:

      feature_index = (i + δ · L) mod 80,

    with δ = 7 when L is even (corresponding to odd layers) and δ = 11 when L is odd (corresponding to even layers).

    In odd layers, each qubit is rotated by an R_y gate with an angle π · x[feature_index].
    In even layers, each qubit is rotated by an R_y gate with angle π · x[feature_index] followed by an R_z gate with the same angle.

    Local entanglement is applied via a nearest-neighbor ring: using CNOT gates for odd layers and CZ gates for even layers.

    After processing the first 4 layers, a fixed qubit reordering operator P is applied (reordering (0,1,...,9) to (5,6,7,8,9,0,1,2,3,4)),
    followed immediately by a fixed global entanglement stage that applies CZ gates on predetermined qubit pairs:
      S = {(0,5), (1,6), (2,7), (3,8), (4,9)}.

    The overall unitary is:
      U(x) = [ (∏_{l=1}^{4} U_ent^(l) ⊗ (⊗_{i=0}^{9} R(l,i)) ) · P · U_global · (∏_{l=5}^{8} U_ent^(l) ⊗ (⊗_{i=0}^{9} R(l,i)) ) ],
    where R(l,i) and U_ent^(l) follow the rules above.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 11) -> None:
        """Initialize the Mid-Cycle Global Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8 (total features = 80).
            odd_offset (int, optional): Offset for odd layers. Default is 7.
            even_offset (int, optional): Offset for even layers. Default is 11.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.odd_offset = odd_offset
        self.even_offset = even_offset
        self.total_features = n_qubits * num_layers  # Expected to be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). It should be normalized appropriately.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Process the first 4 layers (0-indexed layers 0 to 3)
        for L in range(self.num_layers // 2):
            self._apply_layer(L, x)
        
        # Apply fixed qubit reordering operator P
        self._apply_reordering()
        
        # Apply fixed global entanglement operator U_global
        self._apply_global_entanglement()
        
        # Process the last 4 layers (0-indexed layers 4 to 7)
        for L in range(self.num_layers // 2, self.num_layers):
            self._apply_layer(L, x)

    def _apply_layer(self, L: int, x: np.ndarray) -> None:
        """Apply data encoding and local entanglement for layer L.

        Args:
            L (int): The 0-indexed layer number.
            x (np.ndarray): The input feature vector of shape (80,).
        """
        # Determine offset based on layer parity
        if L % 2 == 0:
            # Odd layer in 1-indexing; use odd_offset
            delta = self.odd_offset
        else:
            # Even layer in 1-indexing; use even_offset
            delta = self.even_offset

        # Data encoding
        for i in range(self.n_qubits):
            feature_index = (i + delta * L) % self.total_features
            angle = np.pi * x[feature_index]
            qml.RY(phi=angle, wires=[i])
            if L % 2 == 1:
                # Even layer: additional R_z rotation
                qml.RZ(phi=angle, wires=[i])

        # Local entanglement: nearest-neighbor ring
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            if L % 2 == 0:
                # Odd layer: use CNOT gate
                qml.CNOT(wires=[i, target])
            else:
                # Even layer: use CZ gate
                qml.CZ(wires=[i, target])

    def _apply_reordering(self) -> None:
        """Apply the fixed qubit reordering operator P.

        This operator reorders the qubits from (0, 1, ..., 9) to (5, 6, 7, 8, 9, 0, 1, 2, 3, 4) using SWAP gates.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, i + self.n_qubits // 2])

    def _apply_global_entanglement(self) -> None:
        """Apply the fixed global entanglement operator U_global.

        This operator applies CZ gates on the predetermined qubit pairs:
          (0,5), (1,6), (2,7), (3,8), (4,9).
        """
        global_pairs = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]
        for pair in global_pairs:
            qml.CZ(wires=pair)
