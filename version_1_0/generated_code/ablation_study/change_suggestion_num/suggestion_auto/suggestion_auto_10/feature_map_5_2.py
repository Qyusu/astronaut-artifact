import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List


class SeedFeatureMap(BaseFeatureMap):
    """
    Optimized Uniform Scaling Map with Higher-Order Extra Rotation

    This feature map encodes an 80-dimensional input (preprocessed via PCA and normalized) by dividing it
    into 8 groups of 10 features, each corresponding to a re-uploading layer on a 10-qubit quantum device.
    Within each layer, every qubit is rotated with a fixed sequence of gates: RX, RZ, and RY, where the
    rotation angles are computed as linear functions of the normalized feature values, scaled by parameters a, b, and c.
    An additional RX rotation is applied with an angle determined by the sum of three pre-selected features
    from each group, scaled by parameter d. Following these rotations, a standardized entanglement block
    (consisting of a ring of nearest-neighbor CNOT gates augmented with a diagonal entanglement pattern)
    is used to mix local and global information. Between layers, a cyclic permutation operator is applied
    to ensure balanced inter-qubit interactions.
    
    The overall circuit for an input x is given by:
      |Φ(x)⟩ = ∏ₗ₌₁⁸ { P · U_ent^(ring+diag) · (⊗ⱼ₌₁¹⁰ [ RX(a·x_{10(l-1)+j}) · RZ(b·x_{10(l-1)+j}) · RY(c·x_{10(l-1)+j}) · RX(d · Σₖ x_{10(l-1)+jₖ}) ]) } |0⟩^(⊗10)
    where P is a fixed cyclic permutation applied between layers and the indices jₖ are pre-selected indices within
    each group for computing the extra rotation angle.
    """
    def __init__(self, n_qubits: int, 
                 a: float = np.pi/4, 
                 b: float = np.pi/4, 
                 c: float = np.pi/4, 
                 d: float = np.pi/4, 
                 extra_indices: List[int] = None) -> None:
        """
        Initialize the Optimized Uniform Scaling Map with Higher-Order Extra Rotation feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input split into 8 layers).
            a (float): Scaling constant for the RX rotation in the main sequence (default: π/4).
            b (float): Scaling constant for the RZ rotation in the main sequence (default: π/4).
            c (float): Scaling constant for the RY rotation in the main sequence (default: π/4).
            d (float): Scaling constant for the extra RX rotation (default: π/4).
            extra_indices (List[int]): List of three indices (0-indexed) within each feature group to use for the extra rotation.
                                         If None, defaults to [0, 1, 2].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # The number of layers is determined by splitting the 80-dimensional input into groups of n_qubits features
        self.num_layers: int = int(80 / self.n_qubits)
        self.a: float = a
        self.b: float = b
        self.c: float = c
        self.d: float = d
        if extra_indices is None:
            self.extra_indices: List[int] = [0, 1, 2]
        else:
            self.extra_indices: List[int] = extra_indices

    def apply_cyclic_permutation(self) -> None:
        """
        Apply a fixed cyclic permutation operator to rearrange the qubit assignments between layers.

        This operator is implemented as a chain of SWAP gates that cyclically shift the qubit states.
        For qubits labeled [0, 1, 2, ..., n-1], performing SWAP on (0,1), (1,2), ..., (n-2, n-1)
        effectively rotates the qubit ordering, moving the state from qubit 0 to qubit n-1.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def entanglement_block(self) -> None:
        """
        Apply the standardized entanglement block consisting of a ring of nearest-neighbor CNOT gates
        and an additional diagonal entanglement pattern to connect qubits across the circuit.
        """
        # Ring entanglement: connect each qubit to its nearest neighbor in a cyclic ring
        for i in range(self.n_qubits):
            next_qubit = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, next_qubit])
        
        # Diagonal entanglement: connect qubits in a staggered pattern
        half = self.n_qubits // 2
        for i in range(half):
            qml.CNOT(wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Optimized Uniform Scaling Map with Higher-Order Extra Rotation.

        The 80-dimensional input vector is divided into groups of 'n_qubits' features. For each layer l (0 <= l < num_layers):
          - A cyclic permutation operator is applied between layers (l > 0) to rearrange qubit assignments.
          - Each qubit j is encoded with its corresponding feature value via a fixed sequence of rotations:
              RX(a · x), RZ(b · x), and RY(c · x).
          - An additional RX rotation is applied with an angle computed as d multiplied by the sum of three pre-selected
            features from the group (determined by extra_indices).
          - A standardized entanglement block (ring of nearest-neighbor CNOTs plus diagonal entanglement) is then applied.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        for layer in range(self.num_layers):
            # Apply the cyclic permutation between layers (skip for the first layer)
            if layer > 0:
                self.apply_cyclic_permutation()
            
            group_start = layer * self.n_qubits
            
            # For each qubit, apply the fixed sequence of rotations using its corresponding feature
            for qubit in range(self.n_qubits):
                feature_val = x[group_start + qubit]
                qml.RX(phi=self.a * feature_val, wires=[qubit])
                qml.RZ(phi=self.b * feature_val, wires=[qubit])
                qml.RY(phi=self.c * feature_val, wires=[qubit])
            
            # Compute the extra rotation angle based on the sum of three pre-selected features from this group
            extra_sum = 0.0
            for idx in self.extra_indices:
                extra_sum += x[group_start + idx]
            extra_angle = self.d * extra_sum
            
            # Apply the extra RX rotation to all qubits in the layer
            for qubit in range(self.n_qubits):
                qml.RX(phi=extra_angle, wires=[qubit])
            
            # Apply the standardized entanglement block
            self.entanglement_block()
