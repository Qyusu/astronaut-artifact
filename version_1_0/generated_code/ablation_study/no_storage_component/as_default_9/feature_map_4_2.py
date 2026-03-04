import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicPermutationBipartiteFeatureMapWithFrequentGlobalDiffusion(BaseFeatureMap):
    """
    Cyclic Permutation Bipartite Feature Map with Frequent Global Diffusion

    This feature map encodes an 80-dimensional input into a quantum state using 8 layers on a 10-qubit system.
    Each layer processes 10 features and applies dual rotations with an alternating order:
      - For even-numbered layers, each qubit is rotated with RY followed by RZ (with angles π·x).
      - For odd-numbered layers, the order is reversed (RZ then RY), with the same π scaling.
    After the rotations in each layer, a local bipartite entanglement block is applied. The local entanglement
    partitions the qubits into two groups based on a cyclic criterion:
       A(l) = { (l + i) mod 10, for i = 0,...,4 } and B(l) = {0,1,...,9} \ A(l),
    with CZ gates applied between each qubit in group A and each qubit in group B.

    Between layers, a fixed cyclic permutation operator P is applied, which cyclically shifts qubit positions.
    Furthermore, after every two layers a full global all-to-all CZ entanglement block is applied to mix the phase
    information, and a final global entanglement block concludes the circuit.

    The overall unitary transformation is given by:
      U(x) = [∏_{k=0}^{3} ( P · U_{2k}(x) · P · U_{2k+1}(x) · (∏_{0 ≤ i < j ≤ 9} CZ_{ij}) )] · (∏_{0 ≤ i < j ≤ 9} CZ_{ij}),
    where
      U_{l}(x) = [ ⨂_{j=0}^{9} R_{*}(π·x_{10l+j}) ] · E_{local}(l),
      R_{*} = { R_Y followed by R_Z if l is even, R_Z followed by R_Y if l is odd },
      and E_{local}(l) = ∏_{i ∈ A(l), j ∈ B(l)} CZ_{ij}, with A(l) = {(l+i) mod 10: i=0,...,4}.
    """
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Cyclic Permutation Bipartite Feature Map with Frequent Global Diffusion.

        Args:
            n_qubits (int): Number of qubits to use (default is 10). The input dimension is assumed to be a multiple of n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def apply_permutation(self) -> None:
        """
        Apply the fixed cyclic permutation operator P by performing a series of SWAP gates.
        This cyclically shifts the qubit positions left by one.
        """
        # For a cyclic permutation (left-shift by one), sequentially swap qubits 0<->1, 1<->2, ..., (n_qubits-2)<->(n_qubits-1).
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def global_entanglement(self) -> None:
        """
        Apply a global all-to-all CZ entanglement block across all qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def apply_layer(self, layer: int, x: np.ndarray) -> None:
        """
        Apply the dual rotation encoding and local bipartite entanglement for a single layer.

        For layer l:
          - Encodes 10 features (from x) using dual rotations. The rotation order is alternating:
              * Even layers: RY then RZ
              * Odd layers : RZ then RY
          - Applies local entanglement E_local(l) by partitioning qubits into two groups:
              A(l) = { (l + i) mod n_qubits for i in range(n_qubits//2) }
              B(l) = remaining qubits
            and applying CZ gates between every qubit in A(l) and every qubit in B(l).

        Args:
            layer (int): The layer index (0-based).
            x (np.ndarray): Input data array of shape (80,).
        """
        start_idx: int = layer * self.n_qubits
        # Dual rotation encoding using π·x as angle
        for qubit in range(self.n_qubits):
            feature_index: int = start_idx + qubit
            angle: float = np.pi * x[feature_index]
            if layer % 2 == 0:
                # Even layer: apply RY then RZ
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])
            else:
                # Odd layer: apply RZ then RY
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
        
        # Local bipartite entanglement: partition qubits into A(l) and B(l)
        group_A = [(layer + i) % self.n_qubits for i in range(self.n_qubits // 2)]
        group_B = [q for q in range(self.n_qubits) if q not in group_A]
        for a in group_A:
            for b in group_B:
                qml.CZ(wires=[a, b])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Cyclic Permutation Bipartite Feature Map with Frequent Global Diffusion.

        The input x should be an 80-dimensional NumPy array (8 layers of 10 features each).
        The circuit is structured in 4 blocks (k = 0, 1, 2, 3), each processing 2 layers:
          1. Apply a fixed cyclic permutation operator P.
          2. Process the even-indexed layer U_{2k}(x): dual rotations followed by local bipartite entanglement.
          3. Apply the cyclic permutation operator P again.
          4. Process the odd-indexed layer U_{2k+1}(x).
          5. Apply a global all-to-all CZ entanglement block.
        After all blocks, a final global all-to-all CZ entanglement block is applied.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) % self.n_qubits != 0 or (len(x) // self.n_qubits) != 8:
            raise ValueError(f"Input data must be 80-dimensional (8 layers of {self.n_qubits} features) for a {self.n_qubits}-qubit system.")

        n_layers: int = len(x) // self.n_qubits  # Should be 8

        # Process layers in blocks of 2 (k = 0,1,2,3)
        for k in range(4):
            even_layer: int = 2 * k
            odd_layer: int = 2 * k + 1
            
            # Apply permutation operator before the even layer
            self.apply_permutation()
            
            # Process even-indexed layer: U_{2k}(x) (RY then RZ encoding)
            self.apply_layer(even_layer, x)
            
            # Apply permutation operator after even layer
            self.apply_permutation()
            
            # Process odd-indexed layer: U_{2k+1}(x) (RZ then RY encoding)
            self.apply_layer(odd_layer, x)
            
            # After each block of two layers, apply a global all-to-all CZ entanglement block
            self.global_entanglement()
        
        # Apply a final global all-to-all CZ entanglement block at the end
        self.global_entanglement()
