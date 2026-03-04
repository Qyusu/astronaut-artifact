import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DelayedPermutationAlternatingReuploadingFeatureMap(BaseFeatureMap):
    """Delayed-Permutation Alternating Reuploading Feature Map class.

    This feature map encodes an 80-dimensional, PCA-reduced dataset by partitioning the input into 10 disjoint groups,
    ensuring that each qubit uniquely processes 8 features. For each reuploading layer, fixed R_z and R_y rotations are
    applied, with rotation angles computed as pre-calibrated linear combinations of the grouped features. Odd-numbered
    layers employ a ring entanglement scheme to capture local correlations, while even-numbered layers use a balanced
    binary tree entanglement to extract hierarchical dependencies. The permutation operation is deferred to a single
    final stage, where a fixed permutation unitary is implemented via SWAP gates, reordering the qubits in a hardware-
    efficient manner.

    Rotation angles for qubit q in layer l are given by:
        θ^(l)_(q,z) = a^(l)_(q,z) * (∑_{i∈G_q} x_i)
        θ^(l)_(q,y) = a^(l)_(q,y) * (∑_{i∈G_q} x_i)

    Entanglement block:
        - If l is odd: ring entanglement using CNOT gates connecting each qubit with its neighbor.
        - If l is even: balanced binary tree entanglement using CNOT gates.

    Final permutation unitary (U_perm):
        Implemented via a set of SWAP gates as defined by permutation_pairs.

    Attributes:
        n_qubits (int): Number of qubits (default 10).
        layers (int): Number of reuploading layers.
        weight_y (np.ndarray): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
        permutation_pairs (list): List of qubit index pairs for SWAP gates implementing the final permutation.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None,
                 permutation_pairs: list = None) -> None:
        """Initialize the Delayed-Permutation Alternating Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of reuploading layers. Defaults to 2.
            weight_y (np.ndarray, optional): Coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            permutation_pairs (list, optional): List of (int, int) tuples specifying SWAP gates for the final permutation.
                                                Defaults to reversing the qubit order.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers

        # Ensure that 80 features can be evenly partitioned among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for disjoint feature grouping.")
        self.group_size = 80 // self.n_qubits  # Each group contains 8 features

        # Set default fixed coefficients if not provided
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

        # Set default permutation: reverse qubit ordering via SWAP gates
        if permutation_pairs is None:
            self.permutation_pairs = [(i, self.n_qubits - 1 - i) for i in range(self.n_qubits // 2)]
        else:
            self.permutation_pairs = permutation_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Delayed-Permutation Alternating Reuploading Feature Map.
        
        The 80-dimensional input vector is partitioned into 10 disjoint groups (each of size 8).
        For each layer l:
          1. For each qubit q, compute the sum of features in group G_q and apply fixed R_z and R_y rotations with
             angles:
                 θ^(l)_(q,z) = weight_z[l, q] * (sum_{i in G_q} x_i)
                 θ^(l)_(q,y) = weight_y[l, q] * (sum_{i in G_q} x_i)
          2. Apply an entanglement block:
                 - If l is odd (1-indexed): implement ring entanglement (each qubit entangled with its neighbor via CNOT).
                 - If l is even: implement balanced binary tree entanglement using CNOTs.
        After processing all layers, a final fixed permutation unitary is applied via SWAP gates as defined in permutation_pairs.
        
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")
        
        # Process each reuploading layer
        for layer in range(self.layers):
            # Local encoding: apply fixed R_z and R_y rotations for each qubit
            for q in range(self.n_qubits):
                start_index = q * self.group_size
                end_index = (q + 1) * self.group_size
                group_sum = float(np.sum(x[start_index:end_index]))
                theta_z = self.weight_z[layer, q] * group_sum
                theta_y = self.weight_y[layer, q] * group_sum
                qml.RZ(phi=theta_z, wires=[q])
                qml.RY(phi=theta_y, wires=[q])
            
            # Entanglement block
            effective_layer = layer + 1  # Convert to 1-indexed layer number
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
        
        # Final permutation unitary: apply fixed SWAP gates to reorder the qubits
        for (q1, q2) in self.permutation_pairs:
            qml.SWAP(wires=[q1, q2])
