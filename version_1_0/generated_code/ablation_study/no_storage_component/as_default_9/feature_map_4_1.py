import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationEnhancedFrequentGlobalEntanglementFeatureMap(BaseFeatureMap):
    """
    Permutation Enhanced Frequent Global Entanglement Feature Map

    This feature map partitions an 80-dimensional input into 8 layers, each corresponding to a 10-qubit register.
    For even-numbered layers, each qubit undergoes an RY rotation followed by an RZ rotation (with angles π·x),
    while for odd-numbered layers the rotation order is reversed (RZ then RY). After each layer, a fixed
    permutation operator P is applied to deterministically scramble the qubit positions. Furthermore, after
    every two layers, a global all-to-all CZ entanglement block is inserted, and a final global entanglement
    block is applied at the end. This design is intended to enhance cross-layer correlations and promote robust
    phase diffusion, thereby improving the discriminative power of QSVM kernels.
    
    The overall unitary transformation is given by:
      U(x) = [∏_(k=0)^3 ( P · U_{2k}(x) · P · U_{2k+1}(x) · (∏_(0≤i<j≤9) CZ_{ij} ) )] · (∏_(0≤i<j≤9) CZ_{ij} ),
    where
      U_l(x) = { ⨂_(j=0)^9 R_Y(π x_{10l+j}) R_Z(π x_{10l+j})   if l is even,
                 ⨂_(j=0)^9 R_Z(π x_{10l+j}) R_Y(π x_{10l+j})   if l is odd }.
    """
    
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Permutation Enhanced Frequent Global Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits to use (default is 10). The input dimension is assumed to be a multiple of n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Define the fixed permutation operator P as a set of disjoint SWAP gates.
        # Here, we choose a permutation that swaps qubits in the first half with those in the second half.
        # For a 10-qubit system, this corresponds to swapping (0,5), (1,6), (2,7), (3,8), and (4,9).
        self.permutation_pairs = [(i, i + self.n_qubits // 2) for i in range(self.n_qubits // 2)]
        
    def apply_permutation(self) -> None:
        """
        Apply the fixed permutation operator P on the qubits using SWAP gates.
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
                
    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Permutation Enhanced Frequent Global Entanglement Feature Map.

        The input x is expected to be an 80-dimensional NumPy array with values normalized to [0, 1].
        The circuit is composed as follows:
          1. The input is partitioned into 8 layers (each with 10 features).
          2. For each block k (k = 0,1,2,3):
               a. Apply permutation operator P.
               b. Process layer 2k (even layer) by applying for each qubit:
                  RY(π·x) followed by RZ(π·x).
               c. Apply permutation operator P.
               d. Process layer 2k+1 (odd layer) by applying for each qubit:
                  RZ(π·x) followed by RY(π·x).
               e. Apply a global all-to-all CZ entanglement block.
          3. After all 8 layers, apply a final global all-to-all CZ entanglement block.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not a multiple of the number of qubits ({self.n_qubits}).")

        n_layers: int = len(x) // self.n_qubits  # Expected to be 8
        if n_layers != 8:
            raise ValueError("Input data must be 80-dimensional for a 10-qubit system (8 layers of 10 features each).")
        
        # Process the layers in blocks of 2 layers
        for k in range(4):
            even_layer: int = 2 * k     
            odd_layer: int = 2 * k + 1
            
            # Apply permutation operator before processing the even layer
            self.apply_permutation()
            
            # Process the even layer: apply RY then RZ to each qubit
            start_idx_even: int = even_layer * self.n_qubits
            for qubit in range(self.n_qubits):
                feature_index: int = start_idx_even + qubit
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])
            
            # Apply permutation operator after the even layer
            self.apply_permutation()
            
            # Process the odd layer: apply RZ then RY to each qubit
            start_idx_odd: int = odd_layer * self.n_qubits
            for qubit in range(self.n_qubits):
                feature_index: int = start_idx_odd + qubit
                angle: float = np.pi * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
            
            # After each pair of layers, apply a global all-to-all CZ entanglement block
            self.global_entanglement()
            
        # Apply a final global all-to-all CZ entanglement block at the end
        self.global_entanglement()
