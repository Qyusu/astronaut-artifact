import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedFrequentReorderingDistributedGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Enhanced Frequent Reordering & Distributed Global Entanglement with Variable Scaling Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into an 8-layer quantum circuit on a 10-qubit device.
    The input features are partitioned across 8 layers using a dual-offset cyclic permutation. For each layer l (1 ≤ l ≤ 8) and each qubit i (1 ≤ i ≤ 10),
    the feature index is defined as:

        f(l, i) = (((i - 1) + δ(l) * (l - 1)) mod 80) + 1,

    where δ(l) = 7 for odd layers and δ(l) = 11 for even layers. In our 0-indexed implementation (with layer index L = l - 1 and qubit index i in {0,...,9}),
    the effective feature index is:

        feature_index = (i + δ * L) mod 80,

    using δ = 7 when L is even (i.e. for odd layers) and δ = 11 when L is odd (i.e. for even layers).

    The single-qubit rotations R(l,i) are scaled in groups: for layers 1–2 and 5–6 the scaling factor is π, and for layers 3–4 and 7–8 the scaling factor is 1.5π.
    Thus, for an odd layer (l odd, i.e. L even):
        R(l,i) = R_y(π * x[feature_index]),
    while for an even layer (l even, i.e. L odd):
        R(l,i) = R_y(1.5π * x[feature_index]) followed by R_z(1.5π * x[feature_index]).

    Local entanglement U_ent^(l) is implemented via a nearest-neighbor ring:
      - For odd layers (L even): use a ring of CNOT gates.
      - For even layers (L odd): use a ring of CZ gates.

    The circuit is partitioned into four groups:
      Group 1: Layers 1–2 (0-indexed L = 0, 1)
      Group 2: Layers 3–4 (L = 2, 3)
      Group 3: Layers 5–6 (L = 4, 5)
      Group 4: Layers 7–8 (L = 6, 7)

    After each of the first three groups, a fixed qubit reordering operator is applied, immediately followed by a fixed global entanglement stage.
    For example, the fixed reordering operators may be defined (in 0-indexed notation) as:
      P2: (0,1,...,9) → (2,3,4,5,6,7,8,9,0,1)
      P4: (0,1,...,9) → (5,6,7,8,9,0,1,2,3,4)
      P6: (0,1,...,9) → (8,9,0,1,2,3,4,5,6,7)
    The fixed global entanglement operator U_global applies CZ gates on the qubit pairs given by
      S = [[0,5], [1,6], [2,7], [3,8], [4,9]].

    The overall unitary is constructed as:

      U(x) = [ Group1  P2  U_global  Group2  P4  U_global  Group3  P6  U_global  Group4 ],

    where each group is the sequential application of the layers in that group.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 11):
        """Initialize the Enhanced Frequent Reordering & Distributed Global Entanglement Feature Map.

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
        self.total_features = n_qubits * num_layers  # Should equal 80
        
        # Fixed qubit reordering operators (0-indexed):
        self.P2 = [2, 3, 4, 5, 6, 7, 8, 9, 0, 1]  # P2 corresponding to (1,2,...,10) -> (3,4,...,10,1,2)
        self.P4 = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]  # P4 corresponding to (1,2,...,10) -> (6,7,...,10,1,2,3,4,5)
        self.P6 = [8, 9, 0, 1, 2, 3, 4, 5, 6, 7]  # P6 corresponding to (1,2,...,10) -> (9,10,1,2,3,4,5,6,7,8)
        
        # Fixed global entanglement set S (0-indexed):
        self.S_fixed = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Features are assumed normalized.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Group 1: Layers 1-2 (0-indexed: L = 0,1)
        self._apply_group(0, 1, x)
        self._apply_permutation(self.P2)
        self._apply_global_entanglement()
        
        # Group 2: Layers 3-4 (0-indexed: L = 2,3)
        self._apply_group(2, 3, x)
        self._apply_permutation(self.P4)
        self._apply_global_entanglement()
        
        # Group 3: Layers 5-6 (0-indexed: L = 4,5)
        self._apply_group(4, 5, x)
        self._apply_permutation(self.P6)
        self._apply_global_entanglement()
        
        # Group 4: Layers 7-8 (0-indexed: L = 6,7)
        self._apply_group(6, 7, x)

    def _apply_group(self, start_L: int, end_L: int, x: np.ndarray) -> None:
        """Apply a group of consecutive layers from start_L to end_L (inclusive).

        Args:
            start_L (int): Starting layer index (0-indexed).
            end_L (int): Ending layer index (0-indexed).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        for L in range(start_L, end_L + 1):
            self._apply_layer(L, x)

    def _apply_layer(self, L: int, x: np.ndarray) -> None:
        """Apply data encoding and local entanglement for layer L.

        Args:
            L (int): 0-indexed layer number (0 ≤ L < 8).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Determine delta and rotation scaling based on layer parity
        if L % 2 == 0:
            # For odd layers (l odd, L even): use odd_offset and scaling = π
            delta = self.odd_offset
            scale = np.pi
        else:
            # For even layers (l even, L odd): use even_offset and scaling = 1.5π
            delta = self.even_offset
            scale = 1.5 * np.pi

        # Apply single-qubit rotations for each qubit i
        for i in range(self.n_qubits):
            feature_index = (i + delta * L) % self.total_features
            angle = scale * x[feature_index]
            qml.RY(phi=angle, wires=[i])
            if L % 2 == 1:
                qml.RZ(phi=angle, wires=[i])
        
        # Apply local entanglement as a nearest-neighbor ring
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
            permutation (list): A list of length equal to the number of qubits representing the target ordering.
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

        This operator applies CZ gates on the fixed qubit pairs, given in 0-indexing as:
            S = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]].
        """
        for pair in [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]:
            qml.CZ(wires=pair)
