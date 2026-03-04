import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SinglePermutationIntermediateGlobalDiffusionFeatureMap(BaseFeatureMap):
    """
    Single-Permutation Intermediate Global Diffusion Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input into a 10-qubit system via 8 sequential layers.
    Each layer encodes 10 features using dual rotations with fixed angles (π·x), where:
      - Even-numbered layers (l even) apply RY followed by RZ rotations.
      - Odd-numbered layers (l odd) apply RZ followed by RY rotations.
    Following the rotations in each layer, a local bipartite entanglement block (E_local) is applied by partitioning the 10 qubits
    into two cyclic groups:
       A(l) = { (l + i) mod 10 for i = 0,...,4 } and
       B(l) = {0, 1, …, 9} \ A(l),
    with CZ gates applied between every qubit in A(l) and every qubit in B(l).

    The circuit is assembled as follows:
      1. Process layers 0 to 4: For each layer l (0 ≤ l ≤ 4), apply U_layer(l) and E_local(l).
      2. Insert an intermediate global all-to-all CZ entanglement block (E_global^mid) to diffuse phase information across qubits.
      3. Process layers 5 and 6: For each layer l (5 ≤ l ≤ 6), apply U_layer(l) and E_local(l).
      4. Apply a fixed cyclic permutation operator (P) to reorder the qubits.
      5. Process layer 7: Apply U_layer(7) and E_local(7).
      6. Conclude with a final global all-to-all CZ entanglement block (E_global^final).

    All rotations use a linear mapping with angle = π * (feature value), assuming the input features are normalized
    to [0, 1].
    """
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Single-Permutation Intermediate Global Diffusion Feature Map.

        Args:
            n_qubits (int): Number of qubits (default is 10). The input data is assumed to be 80-dimensional
                            (i.e., 8 layers of n_qubits features each).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8

    def apply_layer(self, layer: int, x: np.ndarray) -> None:
        """
        Apply the dual rotation encoding and local bipartite entanglement for a given layer.

        For layer l:
          - Encode 10 features using dual rotations:
              * If l is even: apply RY then RZ (angle = π * x).
              * If l is odd:  apply RZ then RY (angle = π * x).
          - Apply the local entanglement block E_local(l) by partitioning the qubits into two groups:
              A(l) = { (l + i) mod n_qubits for i in 0,...,4 }
              B(l) = {0, 1, …, n_qubits-1} \ A(l)
            and then applying CZ gates between every qubit in A(l) and every qubit in B(l).

        Args:
            layer (int): The layer index (0-based).
            x (np.ndarray): Input data array of shape (80,).
        """
        start_idx: int = layer * self.n_qubits
        
        # Apply dual rotations to each qubit in the layer
        for qubit in range(self.n_qubits):
            feature_index: int = start_idx + qubit
            angle: float = np.pi * x[feature_index]
            if layer % 2 == 0:
                # Even layer: RY then RZ
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])
            else:
                # Odd layer: RZ then RY
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
        
        # Define local entanglement block E_local(l)
        group_A = [(layer + i) % self.n_qubits for i in range(self.n_qubits // 2)]
        group_B = [q for q in range(self.n_qubits) if q not in group_A]
        for a in group_A:
            for b in group_B:
                qml.CZ(wires=[a, b])

    def global_entanglement(self) -> None:
        """
        Apply a global all-to-all CZ entanglement block across all qubits.

        This function implements both the intermediate global entanglement (E_global^mid) and the final global entanglement
        (E_global^final).
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def apply_permutation(self) -> None:
        """
        Apply a fixed cyclic permutation operator P to reorder the qubits.

        This operator is implemented as a single cyclic left-shift via a sequence of SWAP gates.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Single-Permutation Intermediate Global Diffusion Feature Map.

        The input x must be an 80-dimensional NumPy array, corresponding to 8 layers of 10 features each.
        The circuit is assembled as follows:
          1. For layers 0 to 4: apply U_layer(l) and E_local(l) for each layer.
          2. Apply a global all-to-all CZ entanglement block (E_global^mid).
          3. For layers 5 and 6: apply U_layer(l) and E_local(l) for each layer.
          4. Apply a fixed cyclic permutation operator P.
          5. Process layer 7: apply U_layer(7) and E_local(7).
          6. Apply a final global all-to-all CZ entanglement block (E_global^final).

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input data must be {self.n_qubits * self.n_layers}-dimensional for a {self.n_qubits}-qubit system.")
        
        # Process layers 0 to 4
        for layer in range(0, 5):
            self.apply_layer(layer, x)

        # Apply intermediate global entanglement (E_global^mid)
        self.global_entanglement()

        # Process layers 5 and 6
        for layer in range(5, 7):
            self.apply_layer(layer, x)

        # Apply the fixed cyclic permutation operator P after layer 6
        self.apply_permutation()

        # Process layer 7
        self.apply_layer(7, x)

        # Apply final global entanglement (E_global^final)
        self.global_entanglement()
