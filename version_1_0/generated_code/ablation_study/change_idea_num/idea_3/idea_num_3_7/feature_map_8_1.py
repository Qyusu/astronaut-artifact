import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StandardizedGlobalEntanglementWithSingleReorderingFeatureMap(BaseFeatureMap):
    """Standardized Global Entanglement with Single Reordering Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into an 8-layer quantum circuit on a 10-qubit device.
    The input is partitioned into 8 layers via a cyclic permutation defined by

      f(l, i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1,

    where δ(l) = 7 for odd layers and δ(l) = 11 for even layers. In this implementation using 0-indexing (with layer index L = l - 1
    and qubit index i ∈ {0, …, 9}), the effective feature index is computed as

      feature_index = (i + δ * L) mod 80,

    with δ = 7 when L is even (i.e. l is odd) and δ = 11 when L is odd (i.e. l is even).

    In odd layers, each qubit is rotated by an R_y gate with angle π·x[feature_index].
    In even layers, each qubit is rotated by R_y(π·x[feature_index]) followed by R_z(π·x[feature_index]) to capture complementary phase information.

    Local entanglement is implemented via a nearest-neighbor ring: using CNOT gates for odd layers and CZ gates for even layers.

    After the first 4 layers, a fixed qubit reordering operator P is applied to remix the qubit order.
    For example, P maps the qubit order (0,1,…,9) to (5,6,7,8,9,0,1,2,3,4).

    Finally, a fixed global entanglement stage U_global is applied, consisting of CZ gates on predetermined qubit pairs:
      S = { (0,5), (1,6), (2,7), (3,8), (4,9) }.

    The overall unitary is given by:

      U(x) = U_global ⋅ [ (∏_{l=1}^{4} [ U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) ] ) ⋅ P ⋅ (∏_{l=5}^{8} [ U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) ] ) ],

    where for each layer l:
      R(l, i) =
          { R_y(π·x[feature_index])                                if l is odd
            R_y(π·x[feature_index]) ⋅ R_z(π·x[feature_index])          if l is even }
      and
      U_ent^(l) =
          { ∏_{i=1}^{10} CNOT(i, (i mod 10)+1)                       if l is odd
            ∏_{i=1}^{10} CZ(i, (i mod 10)+1)                         if l is even }.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 11) -> None:
        """Initialize the Standardized Global Entanglement with Single Reordering Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers in the circuit. Default is 8 (total features = 80).
            odd_offset (int, optional): Offset for feature indexing in odd layers (l odd). Default is 7.
            even_offset (int, optional): Offset for feature indexing in even layers (l even). Default is 11.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.odd_offset = odd_offset
        self.even_offset = even_offset
        self.total_features = n_qubits * num_layers  # Should be 80
        
        # Define the fixed qubit reordering operator P: mapping (0,1,...,9) -> (5,6,7,8,9,0,1,2,3,4)
        self.P = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
        
        # Define the global entanglement set S (in 0-indexed notation):
        # (0,5), (1,6), (2,7), (3,8), (4,9)
        self.S_fixed = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Standardized Global Entanglement with Single Reordering Feature Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Assumed to be normalized to [0,1].
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Process layers 1 to 4 (0-indexed layers 0,1,2,3)
        for L in range(0, self.num_layers // 2):
            self._apply_layer(L, x)
        
        # Apply fixed qubit reordering operator P after the first 4 layers
        self._apply_permutation(self.P)
        
        # Process layers 5 to 8 (0-indexed layers 4,5,6,7)
        for L in range(self.num_layers // 2, self.num_layers):
            self._apply_layer(L, x)
        
        # Apply the fixed global entanglement operator U_global
        for pair in self.S_fixed:
            qml.CZ(wires=pair)

    def _apply_layer(self, L: int, x: np.ndarray) -> None:
        """Apply the data encoding and local entanglement for a single layer L (0-indexed).

        Args:
            L (int): The 0-indexed layer index.
            x (np.ndarray): The input feature vector.
        """
        # Determine the offset based on layer parity (using 0-indexing):
        # If L is even => layer l is odd, so use odd_offset; if L is odd => layer l is even, so use even_offset.
        if L % 2 == 0:
            delta = self.odd_offset
        else:
            delta = self.even_offset
        
        # Data encoding for each qubit in layer L
        for i in range(self.n_qubits):
            feature_index = (i + delta * L) % self.total_features
            angle = np.pi * x[feature_index]
            # Apply R_y rotation
            qml.RY(phi=angle, wires=[i])
            # For even layers (L odd), additionally apply R_z rotation
            if L % 2 == 1:
                qml.RZ(phi=angle, wires=[i])
        
        # Local entanglement for layer L: nearest-neighbor ring
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            if L % 2 == 0:
                # Odd layers (l odd): use CNOT gates
                qml.CNOT(wires=[i, target])
            else:
                # Even layers (l even): use CZ gates
                qml.CZ(wires=[i, target])

    def _apply_permutation(self, permutation: list) -> None:
        """Apply a fixed qubit permutation operator using SWAP gates via cycle decomposition.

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
                    # Decompose the cycle into SWAP operations
                    for idx in range(len(cycle) - 1, 0, -1):
                        qml.SWAP(wires=[cycle[0], cycle[idx]])
