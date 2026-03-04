import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MidCircuitPermutationWithConsolidatedGlobalDiffusionFeatureMap(BaseFeatureMap):
    """
    Mid-Circuit Permutation with Consolidated Global Diffusion Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input into a 10-qubit system through 8 sequential layers.
    Each layer processes 10 features using dual rotations with fixed angles (π·x):
      - Even-numbered layers apply RY followed by RZ.
      - Odd-numbered layers apply RZ followed by RY.
    After the rotations in each layer, a local bipartite entanglement block (E_local) is implemented using CZ gates.
    For layer l, qubits are partitioned into two cyclic groups:
      A(l) = { (l + i) mod 10 : i = 0, …, 4 }
      B(l) = {0, 1, …, 9} \ A(l),
    and CZ gates are applied between each qubit in A(l) and every qubit in B(l).
    The circuit structure is as follows:
      1. Apply layers 0 to 3: For each layer l (0 ≤ l ≤ 3), perform U_layer(l) and E_local(l).
      2. Apply a fixed cyclic permutation operator P (via an optimized SWAP network) to reorder the qubits.
      3. Immediately apply a consolidated global all-to-all CZ entanglement block (E_global) to diffuse phase information.
      4. Apply layers 4 to 7: For each layer l (4 ≤ l ≤ 7), perform U_layer(l) and E_local(l).

    The overall unitary is given by:
      U(x) = (∏_{l=0}^{3} [U_layer(l) · E_local(l)]) · P · E_global · (∏_{l=4}^{7} [U_layer(l) · E_local(l)])

    All rotations use angle = π * (feature value), assuming inputs are normalized to [0, 1].
    """
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Mid-Circuit Permutation with Consolidated Global Diffusion Feature Map.

        Args:
            n_qubits (int): Number of qubits (default is 10). The input is assumed to be 80-dimensional (8 layers of 10 features each).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8

    def apply_layer(self, layer: int, x: np.ndarray) -> None:
        """
        Apply the dual rotation encoding and local bipartite entanglement for a given layer.

        For layer l:
          - Encode 10 features using dual rotations with angle = π * x_i:
              * If l is even: apply RY then RZ.
              * If l is odd:  apply RZ then RY.
          - Apply the local entanglement block E_local(l):
              Partition qubits into groups A(l) and B(l), where
                A(l) = { (l + i) mod n_qubits for i in range(n_qubits//2) } and
                B(l) = { all qubits not in A(l) }.
              Then apply CZ between every pair (a, b) with a in A(l) and b in B(l).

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
                # Even layer: RY then RZ
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])
            else:
                # Odd layer: RZ then RY
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
        
        # Define the local bipartite entanglement E_local(l)
        group_A = [(layer + i) % self.n_qubits for i in range(self.n_qubits // 2)]
        group_B = [q for q in range(self.n_qubits) if q not in group_A]
        for a in group_A:
            for b in group_B:
                qml.CZ(wires=[a, b])

    def apply_permutation(self) -> None:
        """
        Apply a fixed cyclic permutation operator P to reorder the qubits.

        This is implemented as a cyclic left-shift via a sequence of SWAP gates.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def global_entanglement(self) -> None:
        """
        Apply a consolidated global all-to-all CZ entanglement block across all qubits.

        This applies CZ gates between every distinct pair of qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Mid-Circuit Permutation with Consolidated Global Diffusion Feature Map.

        Args:
            x (np.ndarray): An 80-dimensional input array (8 layers of 10 features each) with values in [0, 1].
        """
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input data must be {self.n_qubits * self.n_layers}-dimensional for a {self.n_qubits}-qubit system.")
        
        # Process layers 0 to 3: Apply dual rotations and local entanglement for each layer
        for layer in range(0, 4):
            self.apply_layer(layer, x)
        
        # Apply fixed cyclic permutation operator P
        self.apply_permutation()
        
        # Apply consolidated global all-to-all CZ entanglement block E_global
        self.global_entanglement()
        
        # Process layers 4 to 7: Reapply dual rotations and local entanglement
        for layer in range(4, 8):
            self.apply_layer(layer, x)
