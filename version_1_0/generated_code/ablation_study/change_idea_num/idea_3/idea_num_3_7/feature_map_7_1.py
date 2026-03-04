import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Adaptive Global Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into an 8-layer quantum circuit on a 10-qubit system.
    Features are assigned using a dual-offset cyclic permutation. For each layer l (1-indexed) and qubit i (1-indexed), the feature index is computed by

        f(l, i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1,

    where δ(l) = 7 for odd layers and δ(l) = 9 for even layers. In this 0-indexed implementation (layer index L = l - 1 and qubit index i in {0,...,9}),
    the effective feature index is computed as:

        feature_index = (i + δ * L) mod 80,

    with δ = 7 when L is even (i.e., l odd) and δ = 9 when L is odd (i.e., l even).

    In odd layers, each qubit is rotated using an R_y gate with angle π · x[feature_index].
    In even layers, each qubit is rotated by R_y(π · x[feature_index]) followed immediately by an R_z(π · x[feature_index]) to capture additional phase information.

    Local entanglement is applied via a nearest-neighbor ring:
      - In odd layers (l odd), a CNOT ring is used (each qubit entangled with its neighbor, with wraparound).
      - In even layers (l even), a CZ ring is used instead.

    Finally, an adaptive global entanglement operator U_global^adaptive is applied.
    This operator applies CZ gates between qubit pairs specified in a fixed set S_adapt, which is determined from offline PCA correlation analysis.
    By default, S_adapt is set to [[0, 4], [1, 5], [2, 6], [3, 7], [8, 9]] (in 0-indexed notation).

    The overall unitary is thus given by:

        U(x) = U_global^adaptive · ∏_{l=1}^{8} [ U_ent^(l) ⊗ ( ⊗_{i=1}^{10} R(l,i) ) ],

    where for each layer l:
      - R(l,i) = R_y(π · x[f(l,i)]) for odd layers
      - R(l,i) = R_y(π · x[f(l,i)]) · R_z(π · x[f(l,i)]) for even layers
    and
      - U_ent^(l) = ∏_{i=1}^{10} CNOT(i, (i mod 10)+1) for odd layers
      - U_ent^(l) = ∏_{i=1}^{10} CZ(i, (i mod 10)+1) for even layers
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 9, s_adapt: list = None) -> None:
        """Initialize the Adaptive Global Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers in the circuit. Default is 8 (total features = 80).
            odd_offset (int, optional): Offset for feature indexing in odd layers. Default is 7.
            even_offset (int, optional): Offset for feature indexing in even layers. Default is 9.
            s_adapt (list, optional): The set of qubit pairs for adaptive global entanglement (0-indexed).
                Default is [[0, 4], [1, 5], [2, 6], [3, 7], [8, 9]].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.odd_offset = odd_offset
        self.even_offset = even_offset
        self.total_features = n_qubits * num_layers  # Expected to be 80
        if s_adapt is None:
            self.s_adapt = [[0, 4], [1, 5], [2, 6], [3, 7], [8, 9]]
        else:
            if not all(len(pair) == 2 for pair in s_adapt):
                raise ValueError("Each element in s_adapt must be a pair of qubit indices.")
            self.s_adapt = s_adapt

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Global Entanglement Feature Map.

        Args:
            x (np.ndarray): Input feature vector with shape (80,). The features should be normalized.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")

        # Process each layer (using 0-indexed layer index L = l - 1, for l = 1,...,8)
        for L in range(self.num_layers):
            # Determine the appropriate offset based on the layer parity
            if L % 2 == 0:
                # Odd layer in 1-indexing: use odd_offset
                delta = self.odd_offset
            else:
                # Even layer in 1-indexing: use even_offset
                delta = self.even_offset
            
            # Data encoding for layer L
            for i in range(self.n_qubits):
                feature_index = (i + delta * L) % self.total_features
                angle = np.pi * x[feature_index]
                # Apply R_y rotation
                qml.RY(phi=angle, wires=[i])
                # For even layers (L odd), additionally apply an R_z rotation
                if L % 2 == 1:
                    qml.RZ(phi=angle, wires=[i])
            
            # Local entanglement for layer L
            if L % 2 == 0:
                # Odd layer (1-indexed odd): apply a CNOT ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # Even layer (1-indexed even): apply a CZ ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
        
        # Apply the adaptive global entanglement operator U_global^adaptive
        for pair in self.s_adapt:
            qml.CZ(wires=pair)
