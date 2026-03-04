import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualOffsetWithLightweightGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Dual-Offset with Lightweight Global Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into an 8-layer quantum circuit on a 10-qubit system.
    The input features are partitioned using a dual-offset strategy. For each layer l (1-indexed) and qubit i (1-indexed),
    the feature index is defined as:

      f(l, i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1,

    where δ(l) = 7 when l is odd and δ(l) = 11 when l is even. In this 0-indexed implementation (with layer index L = l - 1
    and qubit index i ranging from 0 to 9), the feature index is computed as:

      feature_index = (i + δ · L) mod 80,

    with δ = 7 for layers with L even (odd layers in 1-indexing) and δ = 11 for layers with L odd (even layers in 1-indexing).

    In each layer:
      - Odd layers: each qubit is rotated using an R_y gate with angle π · x[feature_index].
      - Even layers: each qubit is rotated using an R_y gate with angle π · x[feature_index] and then by an R_z gate
        with the same angle to incorporate additional phase information.

    Local entanglement is applied via a nearest-neighbor ring:
      - For odd layers (L even), a ring of CNOT gates is used.
      - For even layers (L odd), a ring of CZ gates is employed.

    Finally, a lightweight global entanglement operator U_global is applied, consisting of CZ gates between selected qubit pairs:
      S = {(0,5), (1,6), (2,7), (3,8), (4,9)}.

    The overall unitary is given by:
      U(x) = U_global · ∏_{l=1}^{8} [ U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) ],
    where R(l,i) is defined as above and U_ent^(l) is the local entanglement operator for layer l.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 11) -> None:
        """Initialize the Dual-Offset with Lightweight Global Entanglement Feature Map.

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
        """Construct the quantum circuit for the Dual-Offset with Lightweight Global Entanglement Feature Map.

        Args:
            x (np.ndarray): Input feature vector with shape (80,). It should be normalized appropriately.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Process each layer
        for L in range(self.num_layers):
            if L % 2 == 0:
                # For odd layers (l odd, L even): use odd_offset (7) and apply only R_y rotation
                delta = self.odd_offset
                for i in range(self.n_qubits):
                    feature_index = (i + delta * L) % self.total_features
                    angle = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])
            else:
                # For even layers (l even, L odd): use even_offset (11) and apply R_y followed by R_z
                delta = self.even_offset
                for i in range(self.n_qubits):
                    feature_index = (i + delta * L) % self.total_features
                    angle = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])
                    qml.RZ(phi=angle, wires=[i])
            
            # Apply local entanglement for this layer
            if L % 2 == 0:
                # Odd layers: use a CNOT ring connecting qubit i to (i+1) mod n_qubits
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # Even layers: use a CZ ring connecting qubit i to (i+1) mod n_qubits
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
        
        # Apply lightweight global entanglement: CZ gates between qubit pairs (0,5), (1,6), (2,7), (3,8), (4,9)
        for i in range(self.n_qubits // 2):
            qml.CZ(wires=[i, i + self.n_qubits // 2])
