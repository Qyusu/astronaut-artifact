import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedFeatureMapWithSingleReordering(BaseFeatureMap):
    """Simplified Feature Map with Single Reordering and No Global Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input vector into an 8-layer quantum circuit on a 10-qubit device.
    The 80 features are partitioned across 8 layers using a dual-offset scheme. For each layer l (with 1 ≤ l ≤ 8) and each qubit i (with 1 ≤ i ≤ 10),
    the feature index is defined as
        f(l,i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1,
    where δ(l) = 7 for odd layers and δ(l) = 11 for even layers. In this 0-indexed implementation (with layer index L = l - 1 and qubit index i from 0 to 9),
    the effective feature index is computed as:
        feature_index = (i + δ * L) mod 80,
    with δ = 7 when L is even (corresponding to odd layers) and δ = 11 when L is odd (corresponding to even layers).

    In odd layers, each qubit is rotated by an R_y gate with an angle π·x[feature_index].
    In even layers, each qubit is rotated by an R_y gate with an angle π·x[feature_index] followed immediately by an R_z gate with the same angle
    to capture complementary phase details.

    Local entanglement is achieved via a nearest-neighbor ring: using CNOT gates for odd layers and CZ gates for even layers.
    After processing the first 4 layers, a fixed qubit reordering operator P is applied to remix the qubit ordering.
    For example, P maps the qubit order from (0, 1, ..., 9) to (5, 6, 7, 8, 9, 0, 1, 2, 3, 4) using SWAP gates.
    No global entanglement stage is used in this design.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 11) -> None:
        """Initialize the Simplified Feature Map with Single Reordering and No Global Entanglement.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8 (total features = 80).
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
        """Construct the quantum circuit for the Simplified Feature Map with Single Reordering.

        Args:
            x (np.ndarray): Input data array of shape (80,). The features should be normalized appropriately.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")

        # Process layers 1 to 4 (0-indexed layers 0, 1, 2, 3)
        for L in range(0, self.num_layers // 2):
            self._apply_layer(L, x)

        # Apply fixed qubit reordering operator P after layer 4
        self._apply_reordering()

        # Process layers 5 to 8 (0-indexed layers 4, 5, 6, 7)
        for L in range(self.num_layers // 2, self.num_layers):
            self._apply_layer(L, x)

    def _apply_layer(self, L: int, x: np.ndarray) -> None:
        """Apply data encoding and local entanglement for a single layer L.

        Args:
            L (int): 0-indexed layer number (0 ≤ L < 8).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Determine the offset for the current layer
        if L % 2 == 0:
            # Odd layers in 1-indexing: use odd_offset = 7
            delta = self.odd_offset
        else:
            # Even layers in 1-indexing: use even_offset = 11
            delta = self.even_offset

        # Data encoding: for each qubit i (0-indexed)
        for i in range(self.n_qubits):
            feature_index = (i + delta * L) % self.total_features
            angle = np.pi * x[feature_index]
            if L % 2 == 0:
                # For odd layers, apply only R_y rotation
                qml.RY(phi=angle, wires=[i])
            else:
                # For even layers, apply R_y followed by R_z rotation
                qml.RY(phi=angle, wires=[i])
                qml.RZ(phi=angle, wires=[i])

        # Local entanglement: apply a nearest-neighbor ring
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            if L % 2 == 0:
                # For odd layers, use a CNOT ring
                qml.CNOT(wires=[i, target])
            else:
                # For even layers, use a CZ ring
                qml.CZ(wires=[i, target])

    def _apply_reordering(self) -> None:
        """Apply the fixed qubit reordering operator P after layer 4.

        This operator reorders the qubits from the order (0, 1, ..., 9)
        to (5, 6, 7, 8, 9, 0, 1, 2, 3, 4) by applying SWAP gates on the following pairs:
          (0, 5), (1, 6), (2, 7), (3, 8), (4, 9).
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, i + self.n_qubits // 2])
