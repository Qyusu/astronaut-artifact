import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedDualOffsetWithMultiStageQubitReorderingFeatureMap(BaseFeatureMap):
    """Optimized Dual-Offset with Multi-Stage Qubit Reordering Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into an 8-layer quantum circuit on a 10-qubit device.
    Features are assigned using a dual-offset cyclic permutation defined as:

      f(l, i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1

    where δ(l) = 7 for odd layers and δ(l) = 11 for even layers. In this 0-indexed implementation (with layer index L = l - 1
    and qubit index i in {0,...,9}), the effective feature index is computed as:

      feature_index = (i + δ * L) mod 80

    with δ = 7 when L is even (corresponding to odd layers) and δ = 11 when L is odd (corresponding to even layers).

    In each layer:
      - For odd layers (l odd, i.e. L even): each qubit is rotated by an R_y gate with angle π · x[feature_index].
      - For even layers (l even, i.e. L odd): each qubit is rotated by an R_y gate with angle π · x[feature_index] followed
        immediately by an R_z gate with the same angle.

    Local entanglement is implemented with a nearest-neighbor ring:
      - For odd layers, a CNOT ring is applied.
      - For even layers, a CZ ring is used.

    Fixed qubit reordering operators are applied after layers 3 and 6 to remix qubit-feature assignments.
    For instance, a reordering P₁ maps the qubit order from (0, 1, ..., 9) to (3, 4, 5, 6, 7, 8, 9, 0, 1, 2) and reordering P₂
    maps (0, 1, ..., 9) to (6, 7, 8, 9, 0, 1, 2, 3, 4, 5).

    Finally, a lightweight global entanglement operator U_global applies CZ gates between selected qubit pairs
    S_fixed = {(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)} in 0-indexed notation.

    The overall unitary is given by:

      U(x) = U_global · [ (∏_{l=1}^{3} [ U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) ] ) · P₁ · (∏_{l=4}^{6} [ U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) ] ) · P₂ · (∏_{l=7}^{8} [ U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) ] ) ],

    where
      R(l,i) =
        { R_y(π · x[feature_index])                               if l is odd
          R_y(π · x[feature_index]) · R_z(π · x[feature_index])       if l is even }
    and
      U_ent^(l) =
        { ∏_{i=1}^{10} CNOT(i, (i mod 10) + 1)                      if l is odd
          ∏_{i=1}^{10} CZ(i, (i mod 10) + 1)                        if l is even }.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 11) -> None:
        """Initialize the Optimized Dual-Offset with Multi-Stage Qubit Reordering Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers in the circuit. Default is 8 (total features = 80).
            odd_offset (int, optional): Offset for odd layers (l odd). Default is 7.
            even_offset (int, optional): Offset for even layers (l even). Default is 11.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.odd_offset = odd_offset
        self.even_offset = even_offset
        self.total_features = n_qubits * num_layers  # Should be 80 by default
        
        # Define fixed qubit reordering operators (0-indexed permutations)
        # P1: maps (0,1,...,9) to (3,4,5,6,7,8,9,0,1,2)
        self.P1 = [3, 4, 5, 6, 7, 8, 9, 0, 1, 2]
        # P2: maps (0,1,...,9) to (6,7,8,9,0,1,2,3,4,5)
        self.P2 = [6, 7, 8, 9, 0, 1, 2, 3, 4, 5]
        
        # Define global entanglement set S_fixed; in 0-indexing: (0,5), (1,6), (2,7), (3,8), (4,9)
        self.S_fixed = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Dual-Offset with Multi-Stage Qubit Reordering Feature Map.

        Args:
            x (np.ndarray): Input feature vector with shape (80,). Features should be normalized.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Group the 8 layers into three groups:
        # Group 1: layers 1 to 3 (0-indexed: L = 0, 1, 2)
        for L in range(0, 3):
            self._apply_layer(L, x)
        
        # Apply first fixed qubit reordering operator P1
        self._apply_permutation(self.P1)
        
        # Group 2: layers 4 to 6 (0-indexed: L = 3, 4, 5)
        for L in range(3, 6):
            self._apply_layer(L, x)
        
        # Apply second fixed qubit reordering operator P2
        self._apply_permutation(self.P2)
        
        # Group 3: layers 7 to 8 (0-indexed: L = 6, 7)
        for L in range(6, 8):
            self._apply_layer(L, x)
        
        # Apply global entanglement operator U_global
        for pair in self.S_fixed:
            qml.CZ(wires=pair)

    def _apply_layer(self, L: int, x: np.ndarray) -> None:
        """Apply the encoding and local entanglement for a single layer L (0-indexed).

        Args:
            L (int): The 0-indexed layer number.
            x (np.ndarray): The input feature vector.
        """
        # Data encoding: for each qubit i, compute feature index and apply rotations
        for i in range(self.n_qubits):
            if L % 2 == 0:
                # Odd layer in 1-indexing; use odd_offset = 7
                delta = self.odd_offset
                feature_index = (i + delta * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            else:
                # Even layer in 1-indexing; use even_offset = 11
                delta = self.even_offset
                feature_index = (i + delta * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
                qml.RZ(phi=angle, wires=[i])

        # Local entanglement: apply a nearest-neighbor ring
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            if L % 2 == 0:
                # Odd layer: use CNOT
                qml.CNOT(wires=[i, target])
            else:
                # Even layer: use CZ
                qml.CZ(wires=[i, target])

    def _apply_permutation(self, permutation: list) -> None:
        """Apply a fixed qubit permutation using SWAP gates via cycle decomposition.

        Args:
            permutation (list): A list of length n_qubits representing the target ordering of qubits.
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
