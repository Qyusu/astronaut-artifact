import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SinglePermutationVariableLocalEntanglementFeatureMap(BaseFeatureMap):
    """
    Single-Permutation Variable Local Entanglement Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input into a 10-qubit system by partitioning the input
    into 8 layers. Each layer maps 10 features onto the qubits via dual rotations with angles set as π·x.
    The rotation order alternates between layers: even layers perform RY followed by RZ, while odd layers perform
    RZ followed by RY. Local entanglement is applied after the rotations via CZ gates between predefined
    qubit groupings. For layers 0–4, a standard bipartite grouping is used with A = [0,1,2,3,4] and B = [5,6,7,8,9].
    For layers 5–7, an alternative grouping is used with A = [0,2,4,6,8] and B = [1,3,5,7,9].
    After processing the first five layers (layers 0–4), a fixed cyclic permutation operator (P) is applied to
    reorder the qubits, immediately followed by a global all-to-all CZ entanglement block (E_global) that
    diffuses phase information across the entire register. Finally, layers 5–7 are processed and the circuit
    concludes with a second global CZ entanglement block.

    The overall unitary is given by:
      U(x) = (∏ₗ₌₀⁴ [U_layer(l) · E_local^A(l)]) · P · E_global · (∏ₗ₌₅⁷ [U_layer(l) · E_local^B(l)]) · E_global,
    where
      U_layer(l) = { ⨂₍ⱼ₌₀₎⁹ R_Y(π·x₍₁₀l₊ⱼ₎) R_Z(π·x₍₁₀l₊ⱼ₎)  if l is even,
                     ⨂₍ⱼ₌₀₎⁹ R_Z(π·x₍₁₀l₊ⱼ₎) R_Y(π·x₍₁₀l₊ⱼ₎)  if l is odd },
      E_local^A(l) uses A = [0,1,2,3,4] and B = [5,6,7,8,9],
      E_local^B(l) uses A = [0,2,4,6,8] and B = [1,3,5,7,9],
      P is a fixed cyclic permutation operator, and
      E_global = ∏₍₀ ≤ i < j ≤ 9₎ CZ_{ij}.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Single-Permutation Variable Local Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits (default is 10). The input is assumed to be 80-dimensional (8 layers of 10 features each).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8

    def apply_layer(self, layer: int, x: np.ndarray, grouping: str) -> None:
        """
        Apply the dual rotation encoding and local entanglement for a given layer.

        For each qubit j in the layer (0 ≤ j < n_qubits), compute the rotation angle as π * x[10*layer + j].
        If the layer is even, apply RY followed by RZ; if odd, apply RZ followed by RY.

        Then, apply the local entanglement block:
          - For grouping 'A' (used for layers 0–4): set A = [0, 1, 2, 3, 4] and B = [5, 6, 7, 8, 9].
          - For grouping 'B' (used for layers 5–7): set A = [0, 2, 4, 6, 8] and B = [1, 3, 5, 7, 9].

        Args:
            layer (int): The layer index (0-based).
            x (np.ndarray): Input data array of shape (80,).
            grouping (str): The local grouping type ('A' or 'B').
        """
        start_idx = layer * self.n_qubits
        for j in range(self.n_qubits):
            angle = np.pi * x[start_idx + j]
            if layer % 2 == 0:
                qml.RY(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            else:
                qml.RZ(phi=angle, wires=[j])
                qml.RY(phi=angle, wires=[j])

        if grouping == 'A':
            group_A = [0, 1, 2, 3, 4]
            group_B = [5, 6, 7, 8, 9]
        elif grouping == 'B':
            group_A = [0, 2, 4, 6, 8]
            group_B = [1, 3, 5, 7, 9]
        else:
            raise ValueError("Grouping must be either 'A' or 'B'.")

        for a in group_A:
            for b in group_B:
                qml.CZ(wires=[a, b])

    def apply_permutation(self) -> None:
        """
        Apply a fixed cyclic permutation operator P via a SWAP network to reorder the qubits.

        This implementation performs a cyclic left shift by one position by sequentially swapping adjacent qubits.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def global_entanglement(self) -> None:
        """
        Apply a global all-to-all CZ entanglement block E_global across all qubits.

        CZ gates are applied between every distinct pair of qubits (i, j) with i < j.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Single-Permutation Variable Local Entanglement Feature Map.

        The input x must be an 80-dimensional NumPy array (8 layers of 10 features each).
        The circuit is assembled as follows:
          1. Process layers 0–4: For each layer l in {0,1,2,3,4}, apply U_layer(l) and E_local^A(l).
          2. Apply a fixed cyclic permutation operator P.
          3. Apply a global all-to-all CZ entanglement block E_global.
          4. Process layers 5–7: For each layer l in {5,6,7}, apply U_layer(l) and E_local^B(l).
          5. Apply a final global all-to-all CZ entanglement block E_global.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input data must be {self.n_qubits * self.n_layers}-dimensional for a {self.n_qubits}-qubit system.")

        # Process layers 0 to 4 with standard grouping (A)
        for layer in range(0, 5):
            self.apply_layer(layer, x, grouping='A')

        # Apply fixed cyclic permutation operator P after layer 4
        self.apply_permutation()

        # Apply intermediate global entanglement (E_global)
        self.global_entanglement()

        # Process layers 5 to 7 with alternate grouping (B)
        for layer in range(5, 8):
            self.apply_layer(layer, x, grouping='B')

        # Apply final global entanglement (E_global)
        self.global_entanglement()
