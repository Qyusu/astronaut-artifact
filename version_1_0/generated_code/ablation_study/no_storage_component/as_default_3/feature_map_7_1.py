import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class IntermediatePermutationAlternatingReuploadingFeatureMap(BaseFeatureMap):
    """Intermediate-Permutation Alternating Reuploading Feature Map class.

    This feature map encodes an 80-dimensional input (PCA-reduced MNIST) by partitioning the features
    into 10 disjoint groups—each group assigned to a specific qubit. For each reuploading layer, fixed R_z
    and R_y rotations encode the group features using pre-calibrated (non-trainable) linear coefficients.
    The entanglement block alternates with layer parity: odd layers use a ring topology to capture cyclic
    inter-qubit correlations, while even layers use a balanced binary tree structure to hierarchically integrate
    information. Additionally, a fixed permutation unitary is applied at each layer to reshuffle the qubit
    ordering, thereby fostering further mixing of information.

    The rotation angles for qubit q in layer l are computed as:
        θ^(l)_(q,z) = a^(l)_(q,z) * (∑_{i∈G_q} x_i)
        θ^(l)_(q,y) = a^(l)_(q,y) * (∑_{i∈G_q} x_i)
    where G_q denotes the disjoint feature group for qubit q, and the coefficients a^(l)_(q,α) are provided
    via fixed non-trainable arrays.

    The overall circuit for layer l applies the following operations in sequence:
      1. Local encoding: each qubit q undergoes R_z and R_y rotations with computed angles.
      2. Entanglement: U_ent^(l) is applied, using a ring topology for odd layers and a balanced binary tree for even layers.
      3. Permutation: U_perm^(l) is applied via fixed SWAP gates to reorder the qubits.

    Attributes:
        n_qubits (int): Number of qubits (default 10).
        layers (int): Number of reuploading layers (default 2).
        weight_y (np.ndarray): Fixed coefficients for R_y rotations, with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations, with shape (layers, n_qubits).
        permutation_pairs (list): List of tuples specifying pairs of qubits to swap for the permutation unitary
                                  (default is [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2, 
                 weight_y: np.ndarray = None, 
                 weight_z: np.ndarray = None, 
                 permutation_pairs: list = None) -> None:
        """Initialize the Intermediate-Permutation Alternating Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of reuploading layers. Defaults to 2.
            weight_y (np.ndarray, optional): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            permutation_pairs (list, optional): List of (int, int) tuples for fixed SWAP gates implementing
                                                the permutation unitary. Defaults to [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers

        # Verify that the 80-dimensional input can be evenly partitioned among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for disjoint feature grouping.")
        self.group_size = 80 // self.n_qubits  # Each group contains 8 features

        # Set fixed rotation coefficients if not provided
        if weight_y is None:
            self.weight_y = np.ones((self.layers, self.n_qubits))
        else:
            if weight_y.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_y must have shape (layers, n_qubits)")
            self.weight_y = weight_y

        if weight_z is None:
            self.weight_z = np.ones((self.layers, self.n_qubits))
        else:
            if weight_z.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_z must have shape (layers, n_qubits)")
            self.weight_z = weight_z

        # Set default permutation pairs if not provided (default: reverse ordering)
        if permutation_pairs is None:
            self.permutation_pairs = [(0, self.n_qubits - 1), (1, self.n_qubits - 2),
                                        (2, self.n_qubits - 3), (3, self.n_qubits - 4),
                                        (4, self.n_qubits - 5)]
        else:
            self.permutation_pairs = permutation_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Intermediate-Permutation Alternating Reuploading Feature Map.

        The input 80-dimensional vector is divided into 10 disjoint groups (each of size 8). For each layer l:
          1. Apply local encoding: on each qubit q, compute the sum of features in group G_q and apply R_z and R_y
             rotations with angles given by:
                 theta_z = weight_z[l, q] * (sum_{i in G_q} x_i)
                 theta_y = weight_y[l, q] * (sum_{i in G_q} x_i)
          2. Apply the entanglement block U_ent^(l):
                 - If l is odd (1-indexed): use a ring topology via CNOT gates.
                 - If l is even: use a balanced binary tree entanglement via CNOT gates.
          3. Apply the fixed permutation unitary U_perm^(l) via SWAP gates based on permutation_pairs.

        Args:
            x (np.ndarray): Input data (80-dimensional vector).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")
        
        # Loop over each reuploading layer
        for layer in range(self.layers):
            # Local encoding: apply fixed R_z and R_y rotations for each qubit
            for q in range(self.n_qubits):
                start = q * self.group_size
                end = (q + 1) * self.group_size
                group_sum = float(np.sum(x[start:end]))
                theta_z = self.weight_z[layer, q] * group_sum
                theta_y = self.weight_y[layer, q] * group_sum
                qml.RZ(phi=theta_z, wires=[q])
                qml.RY(phi=theta_y, wires=[q])
            
            # Entanglement block
            effective_layer = layer + 1  # 1-indexed layer number
            if effective_layer % 2 == 1:
                # Odd layer: ring topology entanglement
                for q in range(self.n_qubits):
                    next_q = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, next_q])
            else:
                # Even layer: balanced binary tree entanglement
                leaves = list(range(self.n_qubits))
                while len(leaves) > 1:
                    new_leaves = []
                    for i in range(0, len(leaves) - 1, 2):
                        control = leaves[i]
                        target = leaves[i + 1]
                        qml.CNOT(wires=[control, target])
                        new_leaves.append(control)
                    if len(leaves) % 2 == 1:
                        new_leaves.append(leaves[-1])
                    leaves = new_leaves
            
            # Intermediate permutation unitary: apply fixed SWAP gates to reshuffle qubit ordering
            for (q1, q2) in self.permutation_pairs:
                qml.SWAP(wires=[q1, q2])
