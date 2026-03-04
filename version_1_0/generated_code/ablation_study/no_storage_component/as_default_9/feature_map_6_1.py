import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualPermutationMultiStageGlobalDiffusionFeatureMap(BaseFeatureMap):
    """
    Dual-Permutation Multi-Stage Global Diffusion Feature Map

    This feature map encodes an 80-dimensional PCA-reduced MNIST input into a quantum state on a 10-qubit system.
    The input is divided into 8 layers, each processing 10 features via dual rotations with a fixed π scaling.

    For each layer l:
      - Even-numbered layers (l even) apply RY followed by RZ rotations (angle = π·x).
      - Odd-numbered layers (l odd) apply RZ followed by RY rotations (angle = π·x).
      - Each layer is also paired with a local bipartite entanglement block E_local(l), which is implemented
        by partitioning the qubits into two groups based on a cyclic rule:
            A(l) = { (l+i) mod 10 : i = 0,...,4 }
            B(l) = {0,1,...,9} \ A(l)
        and applying CZ gates between every qubit in A(l) and every qubit in B(l).

    The overall circuit is structured as follows:
      1. Process layers 0 to 3: for each layer, apply U_layer(l) and E_local(l).
      2. Apply a fixed cyclic permutation operator P₁ (to re-order the qubits) after layer 3.
      3. Process layer 4: apply U_layer(4) and E_local(4).
      4. Apply an intermediate global all-to-all CZ entanglement block E_global^mid.
      5. Process layers 5 and 6: for each layer, apply U_layer(l) and E_local(l).
      6. Apply a second fixed cyclic permutation operator P₂.
      7. Process layer 7: apply U_layer(7) and E_local(7).
      8. Apply a final global all-to-all CZ entanglement block E_global^final.

    The global entanglement blocks are defined as the product over all pairs of qubits (i < j) of CZ gates.
    The fixed permutation operators are implemented via cyclic swaps.

    All rotations use a linear mapping: angle = π * (feature value), assuming the input is normalized.
    """
    def __init__(self, n_qubits: int = 10, p1_shift: int = 1, p2_shift: int = 1) -> None:
        """
        Initialize the Dual-Permutation Multi-Stage Global Diffusion Feature Map.

        Args:
            n_qubits (int): Number of qubits (default is 10). The input is assumed to be 80-dimensional
                            (8 layers of n_qubits features each).
            p1_shift (int): Cyclic shift amount for the first permutation operator P₁ (default is 1).
            p2_shift (int): Cyclic shift amount for the second permutation operator P₂ (default is 1).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8
        self.p1_shift: int = p1_shift
        self.p2_shift: int = p2_shift
        
    def apply_layer(self, layer: int, x: np.ndarray) -> None:
        """
        Apply the dual rotation encoding and local entanglement for a given layer.

        For layer l:
          - The layer encodes 10 features (from x) via dual rotations:
              * If l is even: apply RY then RZ with angle = π*x.
              * If l is odd:  apply RZ then RY with angle = π*x.
          - Then apply the local entanglement block E_local(l) where the qubits are partitioned as:
              A(l) = { (l + i) mod n_qubits for i = 0,...,4 }
              B(l) = {0, 1, ..., n_qubits-1} \ A(l)
            and CZ gates are applied between each pair (i, j) with i in A(l) and j in B(l).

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
        
        # Apply local bipartite entanglement: partition qubits into groups A and B
        group_A = [ (layer + i) % self.n_qubits for i in range(self.n_qubits // 2) ]
        group_B = [ q for q in range(self.n_qubits) if q not in group_A ]
        for a in group_A:
            for b in group_B:
                qml.CZ(wires=[a, b])
                
    def global_entanglement(self) -> None:
        """
        Apply a global all-to-all CZ entanglement block across all qubits.

        This is used for both the intermediate (E_global^mid) and final (E_global^final) global diffusion stages.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
                
    def apply_permutation(self, shift: int) -> None:
        """
        Apply a fixed cyclic permutation operator to re-order the qubits.

        This is implemented by performing a cyclic left-shift by the specified amount using SWAP gates.

        Args:
            shift (int): The number of positions to shift (cyclically).
        """
        # Perform the cyclic permutation by applying the SWAP sequence 'shift' times
        for _ in range(shift):
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dual-Permutation Multi-Stage Global Diffusion Feature Map.

        The input x must be an 80-dimensional NumPy array (8 layers of 10 features each).
        The circuit is constructed as follows:
          1. For layers 0 to 3: apply U_layer(l) and E_local(l) for each layer.
          2. Apply permutation operator P₁ with shift = self.p1_shift.
          3. Process layer 4: apply U_layer(4) and E_local(4).
          4. Apply an intermediate global all-to-all CZ entanglement block (E_global^mid).
          5. For layers 5 and 6: apply U_layer(l) and E_local(l) for each layer.
          6. Apply permutation operator P₂ with shift = self.p2_shift.
          7. Process layer 7: apply U_layer(7) and E_local(7).
          8. Apply a final global all-to-all CZ entanglement block (E_global^final).

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input data must be {self.n_qubits * self.n_layers}-dimensional for a {self.n_qubits}-qubit system.")
            
        # Process layers 0 to 3
        for layer in range(0, 4):
            self.apply_layer(layer, x)
            
        # Apply first permutation operator P₁
        self.apply_permutation(self.p1_shift)
        
        # Process layer 4
        self.apply_layer(4, x)
        
        # Apply intermediate global all-to-all entanglement (E_global^mid)
        self.global_entanglement()
        
        # Process layers 5 and 6
        for layer in range(5, 7):
            self.apply_layer(layer, x)
            
        # Apply second permutation operator P₂
        self.apply_permutation(self.p2_shift)
        
        # Process layer 7
        self.apply_layer(7, x)
        
        # Apply final global all-to-all entanglement (E_global^final)
        self.global_entanglement()
