import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicPermutationAlternatingReuploadingFeatureMap(BaseFeatureMap):
    """Cyclic Permutation Alternating Reuploading Feature Map class.

    This feature map splits an 80-dimensional input vector into 8 blocks of 10 features each, where each block
    corresponds to a distinct layer of the quantum circuit. In each layer j (with j starting at 1):
      - Every qubit receives a rotation gate with an angle given by π multiplied by its assigned feature.
        The rotation gate is chosen based on the parity of the layer number:
          * R_y is applied if j is odd.
          * R_z is applied if j is even.
      - A fully connected entanglement operation is subsequently applied via CZ gates between every pair of
        qubits, ensuring that all qubits share feature information.
      - Finally, a cyclic permutation is implemented using SWAP gates to perform a circular left-shift by a
        fixed number of positions (default is 3). This permutation reorders the qubit indices, promoting richer
        inter-qubit correlations in subsequent layers.

    The overall circuit structure is given by:

      |Φ(x)⟩ = ∏(j=1 to 8) [ U_swap · U_ent^(j) · ∏(i=1 to 10) R_i^(j)(π·x[10*(j-1)+i]) ] |0⟩^(⊗10),

    where U_ent^(j) is the fully connected entanglement layer and U_swap represents the cyclic permutation.

    Default parameters:
      - n_qubits = 10
      - n_layers = 8
      - swap_shift = 3 (circular left shift by 3 positions)
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, swap_shift: int = 3) -> None:
        """Initialize the Cyclic Permutation Alternating Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of encoding layers (blocks). An 80-dimensional input implies 8 layers. Default is 8.
            swap_shift (int): Number of positions for the cyclic permutation implemented via SWAP gates. Default is 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.swap_shift = swap_shift

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Cyclic Permutation Alternating Reuploading Feature Map.
        
        The circuit consists of n_layers sequential blocks. For each layer j (starting from 0 in code, corresponding
        to j+1 mathematically):
          1. For each qubit i, apply a rotation gate with angle π*x[feature_index], where feature_index = j*n_qubits + i.
             The rotation gate is RY if (j+1) is odd, and RZ if (j+1) is even.
          2. Apply a fully connected entanglement layer using CZ gates between every pair of qubits.
          3. Apply a cyclic permutation using SWAP gates to perform a circular left shift by 'swap_shift' positions.
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,). Expected to have 80 features.
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")
        
        for layer in range(self.n_layers):
            # Apply rotation gates based on layer parity
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = np.pi * x[feature_index]
                # (layer+1) odd -> RY, (layer+1) even -> RZ
                if (layer + 1) % 2 == 1:
                    qml.RY(phi=angle, wires=qubit)
                else:
                    qml.RZ(phi=angle, wires=qubit)
            
            # Fully connected entanglement: apply CZ gates between every unique pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
            
            # Apply cyclic permutation using SWAP gates (circular left shift by 'swap_shift' positions)
            # A cyclic left shift by 1 can be achieved by sequential SWAPs along the chain
            for _ in range(self.swap_shift):
                for i in range(self.n_qubits - 1):
                    qml.SWAP(wires=[i, i + 1])
