import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MinimalistInterleavedPermutationFeatureMap(BaseFeatureMap):
    """
    Minimalist Interleaved Permutation Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state using 8 layers on a 10-qubit system.
    Each layer processes 10 features using dual rotations parameterized by π·x. The rotation order alternates with the layer index:
      - Even layers (l even) apply RY followed by RZ.
      - Odd layers (l odd) apply RZ followed by RY.
    After the rotations in each layer, a local bipartite entanglement block (E_local) is applied.
    For layer l, the qubits are partitioned into two groups via a cyclic rule:
      A(l) = { (l + i) mod 10 for i = 0,...,4 }
      B(l) = {0,1,...,9} \ A(l).
    After processing the first four layers (l = 0,...,3), a fixed cyclic permutation operator P is applied to re-order the qubits.
    Finally, a global all-to-all CZ entanglement block (E_global^final) is applied to ensure complete inter-qubit mixing.

    The overall unitary is given by:
      U(x) = [∏_{l=0}^{3} (U_layer(l) · E_local(l))] · P · [∏_{l=4}^{7} (U_layer(l) · E_local(l))] · E_global^{final},
    where
      U_layer(l) = { ⨂_{j=0}^{9} R_Y(π·x_{10l+j}) R_Z(π·x_{10l+j})   if l is even,
                        ⨂_{j=0}^{9} R_Z(π·x_{10l+j}) R_Y(π·x_{10l+j})   if l is odd }.
    """
    
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Minimalist Interleaved Permutation Feature Map.

        Args:
            n_qubits (int): Number of qubits to use (default is 10). The input is assumed to be 80-dimensional,
                            composed of 8 layers of n_qubits features each.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8  # 80-dimensional input divided into 8 layers
        
    def apply_layer(self, layer: int, x: np.ndarray) -> None:
        """
        Apply the dual rotation encoding and local entanglement (E_local) for a given layer.

        For layer l:
          - Encodes 10 features (from x) with a dual rotation:
              * If l is even: apply RY then RZ with angles π·x.
              * If l is odd: apply RZ then RY with angles π·x.
          - Applies a local entanglement block E_local(l) by partitioning the qubits into two groups:
              A(l) = { (layer + i) mod n_qubits for i = 0,...,4 }
              B(l) = {0,1,...,n_qubits-1} \ A(l),
            and applying CZ gates between every qubit in A(l) and every qubit in B(l).

        Args:
            layer (int): The layer index (0-based).
            x (np.ndarray): Input data array of shape (80,).
        """
        start_idx: int = layer * self.n_qubits
        
        # Apply dual rotations for each qubit in the layer
        for qubit in range(self.n_qubits):
            feature_index: int = start_idx + qubit
            angle: float = np.pi * x[feature_index]
            if layer % 2 == 0:
                # Even layer: RY followed by RZ
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])
            else:
                # Odd layer: RZ followed by RY
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
        
        # Apply local bipartite entanglement block E_local(l)
        group_A = [ (layer + i) % self.n_qubits for i in range(5) ]
        group_B = [ q for q in range(self.n_qubits) if q not in group_A ]
        for a in group_A:
            for b in group_B:
                qml.CZ(wires=[a, b])
                
    def apply_permutation(self) -> None:
        """
        Apply a fixed cyclic permutation operator P to re-order the qubits.

        This implementation performs a cyclic left-shift by one position using a sequence of SWAP gates.
        For a 10-qubit system, it swaps qubits (0,1), then (1,2), ..., then (8,9).
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])
            
    def global_entanglement(self) -> None:
        """
        Apply a global all-to-all CZ entanglement block (E_global^final) across all qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
                
    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Minimalist Interleaved Permutation Feature Map.

        The input x is expected to be an 80-dimensional NumPy array with values in [0, 1].
        The circuit is built as follows:
          1. For layers 0 to 3:
               - Apply dual rotations and local entanglement block E_local(l) for each layer.
          2. Apply a fixed cyclic permutation operator P.
          3. For layers 4 to 7:
               - Apply dual rotations and local entanglement block E_local(l) for each layer.
          4. Apply a final global all-to-all CZ entanglement block E_global^final.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input data must be {self.n_qubits * self.n_layers}-dimensional for a {self.n_qubits}-qubit system.")
        
        # Process layers 0 to 3
        for layer in range(4):
            self.apply_layer(layer, x)
            
        # Apply the fixed cyclic permutation operator P after layer 3
        self.apply_permutation()
        
        # Process layers 4 to 7
        for layer in range(4, self.n_layers):
            self.apply_layer(layer, x)
            
        # Apply the final global all-to-all CZ entanglement block
        self.global_entanglement()
