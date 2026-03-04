import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MidCycleGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Mid-Cycle Global Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into an 8-layer quantum circuit on a 10-qubit device.
    The input features are uniformly distributed across 8 layers via a dual-offset cyclic permutation. For each layer l (1 ≤ l ≤ 8)
    and qubit i (1 ≤ i ≤ 10), the feature index is defined as:

        f(l, i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1,

    where δ(l) = 7 for odd layers and δ(l) = 11 for even layers. In this implementation using 0-indexing (with layer index L = l - 1
    and qubit index i ∈ {0, …, 9}), the effective feature index is computed as:

        feature_index = (i + δ * L) mod 80

    using δ = 7 when L is even (i.e. for odd layers) and δ = 11 when L is odd (i.e. for even layers).

    In odd layers, each qubit is rotated by an R_y gate with angle π · x[feature_index].
    In even layers, each qubit is rotated by an R_y gate with angle 1.5π · x[feature_index] followed immediately by an R_z gate
    with the same angle to capture complementary phase information.

    Local entanglement is implemented via a nearest-neighbor ring: CNOT gates are used in odd layers, and CZ gates in even layers.

    The circuit is divided into two blocks, separated by a fixed mid-cycle reordering and global entanglement stage. Specifically:
      - Group 1 (layers 1–2, i.e. 0-indexed layers 0–1): encode and apply local entanglement, then apply a global entanglement stage U_global^(1).
      - Group 2 (layers 3–4, i.e. 0-indexed layers 2–3): encode and apply local entanglement, then apply a fixed qubit reordering operator P.
      - Group 3 (layers 5–6, i.e. 0-indexed layers 4–5): encode and apply local entanglement, then apply a second global entanglement stage U_global^(2).
      - Group 4 (layers 7–8, i.e. 0-indexed layers 6–7): encode and apply local entanglement.

    The fixed global entanglement stages U_global^(1) and U_global^(2) apply CZ gates on the predetermined qubit pairs
        S = {(1,6), (2,7), (3,8), (4,9), (5,10)} in 1-indexed notation, i.e. {(0,5), (1,6), (2,7), (3,8), (4,9)} in 0-indexing.

    The fixed qubit reordering operator P remaps the computational basis order from (0,1,…,9) to (5,6,7,8,9,0,1,2,3,4),
    corresponding to the 1-indexed mapping (1,2,…,10) → (6,7,8,9,10,1,2,3,4,5).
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

        # Group 1: Layers 1–2 (0-indexed layers 0 and 1)
        for L in range(0, 2):
            self._apply_layer(L, x)
        self._apply_global_entanglement()  # Global entanglement stage U_global^(1)

        # Group 2: Layers 3–4 (0-indexed layers 2 and 3)
        for L in range(2, 4):
            self._apply_layer(L, x)
        self._apply_permutation()  # Fixed qubit reordering operator P

        # Group 3: Layers 5–6 (0-indexed layers 4 and 5)
        for L in range(4, 6):
            self._apply_layer(L, x)
        self._apply_global_entanglement()  # Global entanglement stage U_global^(2)

        # Group 4: Layers 7–8 (0-indexed layers 6 and 7)
        for L in range(6, 8):
            self._apply_layer(L, x)

    def _apply_layer(self, L: int, x: np.ndarray) -> None:
        """Apply data encoding and local entanglement for layer L.

        Args:
            L (int): 0-indexed layer number (0 ≤ L < 8).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Determine the offset and rotation scaling based on layer parity
        if L % 2 == 0:
            # Odd layers in 1-indexing: use odd_offset (δ = 7) and rotation angle scaling = π
            delta = self.odd_offset
            rotation_scale = np.pi
        else:
            # Even layers in 1-indexing: use even_offset (δ = 11) and rotation angle scaling = 1.5π
            delta = self.even_offset
            rotation_scale = 1.5 * np.pi

        # For each qubit i in {0,.., n_qubits-1}
        for i in range(self.n_qubits):
            feature_index = (i + delta * L) % self.total_features
            angle = rotation_scale * x[feature_index]
            qml.RY(phi=angle, wires=[i])
            if L % 2 == 1:
                qml.RZ(phi=angle, wires=[i])

        # Apply local entanglement using a nearest-neighbor ring
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            if L % 2 == 0:
                # Odd layers (L even): use CNOT gates
                qml.CNOT(wires=[i, target])
            else:
                # Even layers (L odd): use CZ gates
                qml.CZ(wires=[i, target])

    def _apply_permutation(self) -> None:
        """Apply the fixed qubit reordering operator P.

        This operator remaps the qubits from the order (0, 1, ..., 9) to (5, 6, 7, 8, 9, 0, 1, 2, 3, 4) using SWAP gates.
        """
        permutation = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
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
                    for idx in range(len(cycle) - 1, 0, -1):
                        qml.SWAP(wires=[cycle[0], cycle[idx]])

    def _apply_global_entanglement(self) -> None:
        """Apply the fixed global entanglement operator U_global.

        This operator applies CZ gates on the predetermined qubit pairs:
          S = {(0,5), (1,6), (2,7), (3,8), (4,9)} (in 0-indexed notation).
        """
        global_pairs = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]
        for pair in global_pairs:
            qml.CZ(wires=pair)
