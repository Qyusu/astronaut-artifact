import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SparsePermutationGlobalEntanglementFeatureMap(BaseFeatureMap):
    """
    Sparse Permutation Global Entanglement Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state on a 10-qubit system via 8 sequential layers.
    In each layer, 10 features are encoded with dual rotations parameterized by π*x:
      - For even-numbered layers, each qubit undergoes an RY rotation followed by an RZ rotation.
      - For odd-numbered layers, the rotation order is reversed (RZ then RY).
    After the rotations in each layer, a local entanglement block (E_local) is applied. For layer l, the qubits are partitioned
    into two groups based on a cyclic criterion:
       A(l) = { (l + i) mod 10, for i = 0,...,4 } and
       B(l) = {0, 1, ..., 9} \ A(l),
    with CZ gates applied between every qubit in A(l) and every qubit in B(l).

    After processing the first four layers (l = 0, 1, 2, 3), a fixed, non-trainable permutation operator (P) is applied to re-order
    the qubits. This is followed by a mid-circuit global all-to-all CZ entanglement block (E_global^mid).
    Subsequently, layers 4 to 7 are processed in an analogous manner, and a final global all-to-all CZ entanglement block (E_global^final)
    is appended at the end of the circuit.
    """
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Sparse Permutation Global Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits used (default is 10). The input is assumed to be 80-dimensional (8 layers of 10 features each).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8  # 80-dimensional input divided into 8 layers
        
        # Define the fixed permutation operator P.
        # Here, we choose a permutation that swaps qubits in the first half with those in the second half.
        # For a 10-qubit system, this corresponds to swapping qubits (0,5), (1,6), (2,7), (3,8), and (4,9).
        self.permutation_pairs = [(i, i + self.n_qubits // 2) for i in range(self.n_qubits // 2)]

    def apply_permutation(self) -> None:
        """
        Apply the fixed permutation operator P using SWAP gates.
        """
        for (wire1, wire2) in self.permutation_pairs:
            qml.SWAP(wires=[wire1, wire2])
            
    def global_entanglement(self) -> None:
        """
        Apply a global all-to-all CZ entanglement block across all qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
                
    def apply_layer(self, layer: int, x: np.ndarray) -> None:
        """
        Apply the dual rotation encoding and local entanglement for a single layer.

        For layer l:
          - The layer encodes 10 features (from x) using dual rotations. The rotation order is:
              * Even layers: RY then RZ
              * Odd layers: RZ then RY
          - Following the rotations, a local entanglement block E_local(l) is applied.
            The qubits are partitioned into two groups based on a cyclic criterion:
              A(l) = { (l + i) mod n_qubits for i in range(n_qubits//2) } and
              B(l) = all qubits not in A(l).
            CZ gates are then applied between every qubit in A(l) and every qubit in B(l).

        Args:
            layer (int): The layer index (0-based).
            x (np.ndarray): Input data array of shape (80,).
        """
        start_index: int = layer * self.n_qubits
        
        # Dual rotation encoding for each qubit in the layer
        for qubit in range(self.n_qubits):
            idx: int = start_index + qubit
            angle: float = np.pi * x[idx]
            if layer % 2 == 0:
                # Even layer: apply RY then RZ
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])
            else:
                # Odd layer: apply RZ then RY
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
        
        # Local entanglement block E_local(l)
        group_A = [(layer + i) % self.n_qubits for i in range(self.n_qubits // 2)]
        group_B = [q for q in range(self.n_qubits) if q not in group_A]
        for a in group_A:
            for b in group_B:
                qml.CZ(wires=[a, b])
                
    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Sparse Permutation Global Entanglement Feature Map.

        The input x is expected to be an 80-dimensional NumPy array with values in [0, 1].
        The circuit is structured as follows:
          1. Process layers 0 to 3 by applying dual rotations and local entanglement blocks for each layer.
          2. Apply a fixed permutation operator P (non-trainable) after layer 3.
          3. Apply a mid-circuit global all-to-all CZ entanglement block.
          4. Process layers 4 to 7 similarly (dual rotations followed by local entanglement).
          5. Apply a final global all-to-all CZ entanglement block.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input data must be {self.n_qubits * self.n_layers}-dimensional for a {self.n_qubits}-qubit system.")
        
        # Process the first four layers (layers 0 to 3)
        for layer in range(4):
            self.apply_layer(layer, x)
            
        # Apply the fixed permutation operator P after layer 3
        self.apply_permutation()
        
        # Apply mid-circuit global all-to-all CZ entanglement block
        self.global_entanglement()
        
        # Process the remaining layers (layers 4 to 7)
        for layer in range(4, 8):
            self.apply_layer(layer, x)
            
        # Apply the final global all-to-all CZ entanglement block
        self.global_entanglement()
