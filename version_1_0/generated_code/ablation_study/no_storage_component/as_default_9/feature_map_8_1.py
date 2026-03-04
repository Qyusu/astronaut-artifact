import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualPermutationLayerDependentLocalEntanglementFeatureMap(BaseFeatureMap):
    """
    Dual-Permutation Layer-Dependent Local Entanglement Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input into a 10-qubit system by dividing the input 
    into 8 sequential layers. Each layer maps 10 features using dual rotations with angles computed as π·x, where:
      - For even-indexed layers, the rotation sequence is RY followed by RZ.
      - For odd-indexed layers, the sequence is RZ followed by RY.
    After the rotations in each layer, a layer-dependent local entanglement block is applied. The local entanglement
    is implemented via CZ gates acting between qubits partitioned into two groups. The grouping pattern varies by layer
    as follows:
      * For layers 0 and 1:  A^(0) = [0, 1, 2, 3, 4],         B^(0) = [5, 6, 7, 8, 9]
      * For layers 2 and 3:  A^(1) = [0, 2, 4, 6, 8],         B^(1) = [1, 3, 5, 7, 9]
      * For layers 4 and 5:  A^(2) = [1, 2, 3, 4, 5],         B^(2) = [6, 7, 8, 9, 0]
      * For layers 6 and 7:  A^(3) = [0, 2, 4, 6, 8],         B^(3) = [1, 3, 5, 7, 9]

    The overall circuit is constructed in three blocks:
      1. Block 1 (layers 0–3): Apply U_layer(l) and the corresponding E_local for l = 0, 1, 2, 3.
      2. Apply a fixed cyclic permutation operator P₁, then a global all-to-all CZ block E_global.
      3. Block 2 (layers 4–5): Apply U_layer(l) and E_local for l = 4, 5, then apply a second fixed cyclic permutation operator P₂
         followed by another global all-to-all CZ block.
      4. Block 3 (layers 6–7): Apply U_layer(l) and E_local for l = 6, 7, then conclude with a final global all-to-all CZ block.

    Formally, the unitary is defined as:
      U(x) = (∏ₗ₌₀³ [U_layer(l) · E_local^(p(l))]) · P₁ · E_global · (∏ₗ₌₄⁵ [U_layer(l) · E_local^(p(l))]) · P₂ · E_global · (∏ₗ₌₆⁷ [U_layer(l) · E_local^(p(l))]) · E_global,
    where U_layer(l) applies the appropriate dual rotations and E_local^(p(l)) applies CZ gates between every pair (i, j)
    with i ∈ A^(p(l)) and j ∈ B^(p(l)).

    All rotations use a linear mapping with angle = π * feature, assuming input features are normalized to [0, 1].
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Dual-Permutation Layer-Dependent Local Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits to use (default is 10). The input is assumed to be 80-dimensional (8 layers of 10 features each).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8

    def _get_local_groups(self, layer: int):
        """
        Determine the local grouping pattern for a given layer.

        Returns:
            A tuple (A, B) where A is the list of qubits in the first group and B is the list in the second group.
            The grouping pattern p(l) is defined as:
              - For l in {0,1}:   A = [0, 1, 2, 3, 4],           B = [5, 6, 7, 8, 9]
              - For l in {2,3}:   A = [0, 2, 4, 6, 8],           B = [1, 3, 5, 7, 9]
              - For l in {4,5}:   A = [1, 2, 3, 4, 5],           B = [6, 7, 8, 9, 0]
              - For l in {6,7}:   A = [0, 2, 4, 6, 8],           B = [1, 3, 5, 7, 9]
        """
        if layer in [0, 1]:
            A = [0, 1, 2, 3, 4]
            B = [5, 6, 7, 8, 9]
        elif layer in [2, 3]:
            A = [0, 2, 4, 6, 8]
            B = [1, 3, 5, 7, 9]
        elif layer in [4, 5]:
            A = [1, 2, 3, 4, 5]
            B = [6, 7, 8, 9, 0]
        elif layer in [6, 7]:
            A = [0, 2, 4, 6, 8]
            B = [1, 3, 5, 7, 9]
        else:
            raise ValueError("Layer index must be between 0 and 7.")
        return A, B

    def apply_layer(self, layer: int, x: np.ndarray) -> None:
        """
        Apply the dual rotations and local entanglement for a given layer.

        For each qubit j, the rotation angle is computed as π * x[10*layer + j].
        If the layer is even, apply RY then RZ; if odd, apply RZ then RY.
        Then, apply the local entanglement block E_local by applying CZ gates between qubits in groups A and B
        as determined by the layer-dependent grouping pattern.

        Args:
            layer (int): The layer index (0-based).
            x (np.ndarray): Input data array of shape (80,).
        """
        start_idx = layer * self.n_qubits
        # Apply dual rotations
        for j in range(self.n_qubits):
            angle = np.pi * x[start_idx + j]
            if layer % 2 == 0:
                qml.RY(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            else:
                qml.RZ(phi=angle, wires=[j])
                qml.RY(phi=angle, wires=[j])
        
        # Apply local entanglement block E_local^{(p(l))}
        group_A, group_B = self._get_local_groups(layer)
        for a in group_A:
            for b in group_B:
                qml.CZ(wires=[a, b])

    def apply_permutation(self) -> None:
        """
        Apply a fixed cyclic permutation operator via a SWAP network to reorder the qubits.

        This function performs a cyclic left shift by one position, transforming the qubit order from
        [0,1,2,...,9] to [1,2,3,...,9,0].
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def global_entanglement(self) -> None:
        """
        Apply a global all-to-all CZ entanglement block across all qubits.

        This applies CZ gates between every distinct pair of qubits (i, j) with i < j.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dual-Permutation Layer-Dependent Local Entanglement Feature Map.

        The input x is expected to be an 80-dimensional NumPy array (8 layers of 10 features each).
        The circuit is assembled in three stages:
          1. Process layers 0 to 3: Apply U_layer(l) and E_local for l = 0,1,2,3.
          2. Apply permutation operator P₁, then global entanglement (E_global).
          3. Process layers 4 and 5: Apply U_layer(l) and E_local for l = 4,5, then apply permutation operator P₂, 
             then global entanglement (E_global).
          4. Process layers 6 and 7: Apply U_layer(l) and E_local for l = 6,7, then apply a final global entanglement (E_global).

        Returns:
            None. (The circuit is constructed via PennyLane operations.)
        """
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input data must be {self.n_qubits * self.n_layers}-dimensional for a {self.n_qubits}-qubit system.")
        
        # Stage 1: Process layers 0 to 3
        for layer in range(0, 4):
            self.apply_layer(layer, x)
        
        # Apply first permutation operator P₁
        self.apply_permutation()
        
        # Apply first global entanglement block
        self.global_entanglement()
        
        # Stage 2: Process layers 4 and 5
        for layer in range(4, 6):
            self.apply_layer(layer, x)
        
        # Apply second permutation operator P₂
        self.apply_permutation()
        
        # Apply second global entanglement block
        self.global_entanglement()
        
        # Stage 3: Process layers 6 and 7
        for layer in range(6, 8):
            self.apply_layer(layer, x)
        
        # Apply final global entanglement block
        self.global_entanglement()
