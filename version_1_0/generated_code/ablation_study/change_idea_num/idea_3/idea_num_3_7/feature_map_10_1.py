import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualOffsetStandardizedFeatureMap(BaseFeatureMap):
    """Dual-Offset Standardized Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into an 8-layer quantum circuit on a 10-qubit device.
    The 80 input features are partitioned across 8 layers using a dual-offset cyclic permutation. For each layer l (1 ≤ l ≤ 8) and qubit i (1 ≤ i ≤ 10),
    the feature index is defined as:

         f(l, i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1,

    where δ(l) = 7 for odd layers and δ(l) = 11 for even layers. In a 0-indexed implementation (with layer index L = l - 1 and qubit index i ∈ {0, …, 9}),
    the effective feature index is computed as:

         feature_index = (i + δ * L) mod 80,

    using δ = 7 when L is even (corresponding to odd layers) and δ = 11 when L is odd (corresponding to even layers).

    In odd layers, each qubit is rotated by an R_y gate with angle π · x[feature_index].
    In even layers, each qubit is rotated by an R_y gate with angle 1.5π · x[feature_index] followed immediately by an R_z gate
    with the same angle to capture additional phase information.

    Local entanglement is implemented via a nearest-neighbor ring, with odd layers using a CNOT ring and even layers using a CZ ring.

    Furthermore, the circuit is divided into four groups of layers:
      - Group 1: Layers 1–2 (0-indexed layers 0–1)
      - Group 2: Layers 3–4 (0-indexed layers 2–3)
      - Group 3: Layers 5–6 (0-indexed layers 4–5)
      - Group 4: Layers 7–8 (0-indexed layers 6–7)

    After Group 1, a fixed qubit reordering operator P₂ is applied, which, for example, remaps the qubit order from (0,1,…,9)
    to (2,3,4,5,6,7,8,9,0,1) (corresponding to (1,2,…,10) → (3,4,…,10,1,2) in 1-indexed notation). 
    After Group 2, a fixed reordering operator P₄ is applied (e.g., (0,1,…,9) → (5,6,7,8,9,0,1,2,3,4)),
    and after Group 3, a fixed reordering operator P₆ is applied (e.g., (0,1,…,9) → (8,9,0,1,2,3,4,5,6,7)).

    Each reordering is immediately followed by a fixed global entanglement stage U_global that applies CZ gates on the predetermined
    qubit pairs S = {(0,5), (1,6), (2,7), (3,8), (4,9)}.

    The overall unitary is then given by:

      U(x) = U_global · [ (∏_{l=1}^{2} U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) )  P₂  U_global  (∏_{l=3}^{4} U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) )  P₄  U_global
             (∏_{l=5}^{6} U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) )  P₆  U_global  (∏_{l=7}^{8} U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) ) ].

    Here, for each layer l:
      - R(l,i) = R_y(π · x[feature_index])                     if l is odd (L even),
      - R(l,i) = R_y(1.5π · x[feature_index])·R_z(1.5π · x[feature_index])  if l is even (L odd),
    and the local entanglement operator U_ent^(l) is given by:
      - U_ent^(l) = ∏_{i=0}^{9} CNOT(i, (i+1) mod 10)             if l is odd (L even),
      - U_ent^(l) = ∏_{i=0}^{9} CZ(i, (i+1) mod 10)                if l is even (L odd).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 11) -> None:
        """Initialize the Dual-Offset Standardized Feature Map.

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
        self.total_features = n_qubits * num_layers  # Should be 80

        # Define fixed qubit reordering operators as lists (0-indexed):
        # P₂: (0,...,9) -> (2,3,4,5,6,7,8,9,0,1)
        self.P2 = [2, 3, 4, 5, 6, 7, 8, 9, 0, 1]
        # P₄: (0,...,9) -> (5,6,7,8,9,0,1,2,3,4)
        self.P4 = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
        # P₆: (0,...,9) -> (8,9,0,1,2,3,4,5,6,7)
        self.P6 = [8, 9, 0, 1, 2, 3, 4, 5, 6, 7]

        # Define fixed global entanglement set S (0-indexed): {(0,5), (1,6), (2,7), (3,8), (4,9)}
        self.S_fixed = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Offset Standardized Feature Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). It should be normalized (e.g., to [0, 1]).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")

        # Group 1: Layers 1-2 (0-indexed: 0, 1)
        self._apply_group(0, 1, x)
        self._apply_permutation(self.P2)
        self._apply_global_entanglement()
        
        # Group 2: Layers 3-4 (0-indexed: 2, 3)
        self._apply_group(2, 3, x)
        self._apply_permutation(self.P4)
        self._apply_global_entanglement()
        
        # Group 3: Layers 5-6 (0-indexed: 4, 5)
        self._apply_group(4, 5, x)
        self._apply_permutation(self.P6)
        self._apply_global_entanglement()
        
        # Group 4: Layers 7-8 (0-indexed: 6, 7)
        self._apply_group(6, 7, x)

    def _apply_group(self, start_L: int, end_L: int, x: np.ndarray) -> None:
        """Apply a group of layers from start_L to end_L (inclusive).

        Args:
            start_L (int): Starting layer index (0-indexed).
            end_L (int): Ending layer index (0-indexed).
            x (np.ndarray): Input feature vector.
        """
        for L in range(start_L, end_L + 1):
            self._apply_layer(L, x)

    def _apply_layer(self, L: int, x: np.ndarray) -> None:
        """Apply data encoding and local entanglement for layer L (0-indexed).

        Args:
            L (int): Layer index (0 ≤ L < 8).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Determine offset (delta) based on layer parity
        if L % 2 == 0:
            # Odd layer in 1-indexing: use odd_offset (7) and rotation angle = π*x
            delta = self.odd_offset
            rotation_scale = np.pi
        else:
            # Even layer in 1-indexing: use even_offset (11) and rotation angle = 1.5π*x
            delta = self.even_offset
            rotation_scale = 1.5 * np.pi

        # Data encoding: apply single-qubit rotations on each qubit
        for i in range(self.n_qubits):
            feature_index = (i + delta * L) % self.total_features
            angle = rotation_scale * x[feature_index]
            qml.RY(phi=angle, wires=[i])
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

    def _apply_permutation(self, permutation: list) -> None:
        """Apply a fixed qubit reordering operator using SWAP gates via cycle decomposition.

        Args:
            permutation (list): A list of length n_qubits representing the target ordering.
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

    def _apply_global_entanglement(self) -> None:
        """Apply the fixed global entanglement operator U_global.

        This operator applies CZ gates on the fixed qubit pairs:
            S = {(0,5), (1,6), (2,7), (3,8), (4,9)} in 0-indexed notation.
        """
        for pair in [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]:
            qml.CZ(wires=pair)
