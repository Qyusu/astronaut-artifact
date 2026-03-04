import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridAdaptiveMultiStageReorderingAndGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Hybrid Adaptive Multi-Stage Reordering and Global Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into an 8-layer quantum circuit on a 10-qubit device.
    Features are assigned using a dual-offset cyclic permutation defined as:

      f(l, i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1,

    where δ(l) = 7 for odd layers and δ(l) = 9 for even layers. In our 0-indexed implementation (with layer index L = l - 1
    and qubit index i ∈ {0, ..., 9}), the effective feature index is computed as:

      feature_index = (i + δ * L) mod 80,

    with δ = 7 when L is even (corresponding to odd layers) and δ = 9 when L is odd (corresponding to even layers).

    In each layer:
      - For odd layers (l odd, i.e. L even), each qubit is rotated by an R_y gate with angle π · x[feature_index].
      - For even layers (l even, i.e. L odd), each qubit is rotated by an R_y gate with angle π · x[feature_index] followed
        immediately by an R_z gate with the same angle to incorporate complementary phase information.

    Local entanglement is applied via a nearest-neighbor ring:
      - Odd layers use a CNOT ring.
      - Even layers use a CZ ring.

    Fixed qubit reordering operators are applied after layers 3 and 6 to remix the qubit-feature assignments.
    In this implementation, P₁ reorders qubits from (0, 1, ..., 9) to (3, 4, 5, 6, 7, 8, 9, 0, 1, 2) and P₂ reorders them to
    (6, 7, 8, 9, 0, 1, 2, 3, 4, 5).

    Finally, an adaptive global entanglement operator U_global^adaptive applies CZ gates between qubit pairs specified in a set S_adapt,
    which is determined via offline PCA correlation analysis. By default, S_adapt is set to [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]].

    The overall unitary is given by:

      U(x) = U_global^adaptive · [ (∏_{l=1}^{3} [ U_ent^(l) ⊗ (⊗_{i=0}^{9} R(l,i)) ] ) · P₁ ·
             (∏_{l=4}^{6} [ U_ent^(l) ⊗ (⊗_{i=0}^{9} R(l,i)) ] ) · P₂ ·
             (∏_{l=7}^{8} [ U_ent^(l) ⊗ (⊗_{i=0}^{9} R(l,i)) ] ) ],

    where for each layer l:
      - R(l,i) = R_y(π·x[feature_index]) for odd layers,
      - R(l,i) = R_y(π·x[feature_index]) · R_z(π·x[feature_index]) for even layers;
    and
      - U_ent^(l) = ∏_{i=0}^{9} CNOT(i, (i+1) mod 10) for odd layers,
      - U_ent^(l) = ∏_{i=0}^{9} CZ(i, (i+1) mod 10) for even layers.
    """
    
    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 9, s_adapt: list = None) -> None:
        """Initialize the Hybrid Adaptive Multi-Stage Reordering and Global Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers in the circuit. Default is 8 (total features = 80).
            odd_offset (int, optional): Offset for feature indexing in odd layers. Default is 7.
            even_offset (int, optional): Offset for feature indexing in even layers. Default is 9.
            s_adapt (list, optional): List of qubit pairs (0-indexed) for adaptive global entanglement.
                Default is [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.odd_offset = odd_offset
        self.even_offset = even_offset
        self.total_features = n_qubits * num_layers  # Expected to be 80
        
        # Define fixed qubit reordering operators (using 0-indexed notation)
        # P₁: reorders qubits from (0, 1, ..., 9) to (3, 4, 5, 6, 7, 8, 9, 0, 1, 2)
        self.P1 = [3, 4, 5, 6, 7, 8, 9, 0, 1, 2]
        # P₂: reorders qubits from (0, 1, ..., 9) to (6, 7, 8, 9, 0, 1, 2, 3, 4, 5)
        self.P2 = [6, 7, 8, 9, 0, 1, 2, 3, 4, 5]
        
        # Define the adaptive global entanglement set; default is [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]
        if s_adapt is None:
            self.s_adapt = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]
        else:
            self.s_adapt = s_adapt

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        Args:
            x (np.ndarray): Input feature vector with shape (80,). Features should be normalized.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Group 1: Layers 1 to 3 (0-indexed: 0, 1, 2)
        for L in range(0, 3):
            self._apply_layer(L, x)
        
        # Apply the first fixed reordering operator P₁
        self._apply_permutation(self.P1)
        
        # Group 2: Layers 4 to 6 (0-indexed: 3, 4, 5)
        for L in range(3, 6):
            self._apply_layer(L, x)
        
        # Apply the second fixed reordering operator P₂
        self._apply_permutation(self.P2)
        
        # Group 3: Layers 7 to 8 (0-indexed: 6, 7)
        for L in range(6, 8):
            self._apply_layer(L, x)
        
        # Apply the adaptive global entanglement operator U_global^adaptive
        for pair in self.s_adapt:
            qml.CZ(wires=pair)

    def _apply_layer(self, L: int, x: np.ndarray) -> None:
        """Apply the encoding and local entanglement for layer L (0-indexed).

        Args:
            L (int): The 0-indexed layer number.
            x (np.ndarray): The input feature vector.
        """
        for i in range(self.n_qubits):
            if L % 2 == 0:
                # Odd layer (l odd): use odd_offset (δ = 7)
                delta = self.odd_offset
                feature_index = (i + delta * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            else:
                # Even layer (l even): use even_offset (δ = 9)
                delta = self.even_offset
                feature_index = (i + delta * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
                qml.RZ(phi=angle, wires=[i])
        
        # Local entanglement: apply a nearest-neighbor ring
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            if L % 2 == 0:
                # Odd layer: apply CNOT
                qml.CNOT(wires=[i, target])
            else:
                # Even layer: apply CZ
                qml.CZ(wires=[i, target])

    def _apply_permutation(self, permutation: list) -> None:
        """Apply a fixed qubit reordering operator via SWAP gates using cycle decomposition.

        Args:
            permutation (list): A list representing the target permutation of qubits.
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
                    for idx in range(len(cycle) - 1, 0, -1):
                        qml.SWAP(wires=[cycle[0], cycle[idx]])
