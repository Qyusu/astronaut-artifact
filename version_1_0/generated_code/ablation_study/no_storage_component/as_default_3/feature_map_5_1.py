import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PermutationEnhancedAlternatingReuploadingFeatureMap(BaseFeatureMap):
    """Permutation-Enhanced Alternating Reuploading Feature Map class.

    This feature map encodes an 80-dimensional PCA-reduced dataset by dividing it into 10 disjoint groups,
    each corresponding to one qubit. For each layer, fixed R_z and R_y rotations are applied to each qubit,
    with rotation angles computed as a weighted sum of the group features. The weights, which may incorporate
    layer-specific calibration factors determined offline, are fixed and non-trainable.

    The entanglement block alternates with layer parity: odd layers implement a ring topology of CNOT gates;
    even layers use a balanced binary tree structure of CNOT gates. In addition, between layers a fixed,
    hardware-aware permutation unitary is applied to reorder the qubits, implemented via a set of SWAP gates.

    The rotation angles for qubit q in layer l are given by:
        θ^(l)_(q,α) = a^(l)_(q,α) * (∑_{i∈G_q} x_i),   α ∈ {z, y},
    where G_q denotes the disjoint feature group for qubit q.

    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        layers (int): Number of layers in the feature map.
        weight_y (np.ndarray): Fixed coefficients for R_y rotations, with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations, with shape (layers, n_qubits).
        permutation_pairs (list of tuple): List of qubit index pairs defining the fixed permutation unitary.
                                          Defaults to [(0,5), (1,6), (2,7), (3,8), (4,9)].
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None,
                 permutation_pairs: list = None) -> None:
        """Initialize the Permutation-Enhanced Alternating Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers in the feature map. Defaults to 2.
            weight_y (np.ndarray, optional): Coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            permutation_pairs (list, optional): List of tuples specifying pairs of qubits to swap for the
                                                permutation unitary. Defaults to [(0,5), (1,6), (2,7), (3,8), (4,9)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        
        # Verify that the 80-dimensional input can be evenly split among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for disjoint feature grouping.")
        self.group_size: int = 80 // self.n_qubits  # Each group contains 8 features
        
        # Set default fixed coefficients if not provided
        if weight_y is None:
            self.weight_y: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            if weight_y.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_y must have shape (layers, n_qubits)")
            self.weight_y = weight_y
        
        if weight_z is None:
            self.weight_z: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            if weight_z.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_z must have shape (layers, n_qubits)")
            self.weight_z = weight_z
        
        # Set default permutation pairs if not provided
        if permutation_pairs is None:
            # Default permutation: swap qubits in the first half with those in the second half
            self.permutation_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.permutation_pairs = permutation_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Permutation-Enhanced Alternating Reuploading Feature Map.
        
        The input 80-dimensional vector is partitioned into 10 disjoint groups (each of size 8).
        For each layer, the following operations are applied:
          1. Local encoding: On each qubit, apply R_z and R_y rotations with angles computed as
             a fixed linear combination of the features in the corresponding group.
          2. Entanglement block: 
             - For odd-numbered layers (1-indexed), apply a ring topology of CNOT gates.
             - For even-numbered layers, apply a balanced binary tree structure of CNOT gates.
          3. Permutation unitary: Apply a fixed permutation via SWAP gates as defined by permutation_pairs.
        
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")
        
        # Iterate over each layer
        for layer in range(self.layers):
            # Local encoding: apply R_z and R_y rotations on each qubit
            for qubit in range(self.n_qubits):
                start_index: int = qubit * self.group_size
                end_index: int = (qubit + 1) * self.group_size
                group_sum: float = float(np.sum(x[start_index:end_index]))
                
                # Compute rotation angles using fixed coefficients
                theta_z: float = float(self.weight_z[layer, qubit] * group_sum)
                theta_y: float = float(self.weight_y[layer, qubit] * group_sum)
                
                qml.RZ(phi=theta_z, wires=[qubit])
                qml.RY(phi=theta_y, wires=[qubit])
            
            # Entanglement block
            effective_layer: int = layer + 1  # Convert to 1-indexed layer number
            if effective_layer % 2 == 1:
                # Odd-numbered layer: ring topology entanglement
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            else:
                # Even-numbered layer: balanced binary tree entanglement
                leaves = list(range(self.n_qubits))
                while len(leaves) > 1:
                    new_leaves = []
                    for i in range(0, len(leaves) - 1, 2):
                        control: int = leaves[i]
                        target: int = leaves[i + 1]
                        qml.CNOT(wires=[control, target])
                        new_leaves.append(control)
                    if len(leaves) % 2 == 1:
                        new_leaves.append(leaves[-1])
                    leaves = new_leaves
            
            # Permutation unitary: apply fixed SWAP gates to reorder the qubits
            for (q1, q2) in self.permutation_pairs:
                qml.SWAP(wires=[q1, q2])
