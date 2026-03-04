import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ExtendedDepthHyperbolicDecayEnhancedPermutationFeatureMap(BaseFeatureMap):
    """Extended-Depth Hyperbolic Decay Enhanced Permutation Feature Map.

    This feature map partitions an 80-dimensional, PCA-reduced input into 10 disjoint groups (each containing 8 features),
    assigning each group to a dedicated qubit. Each qubit is rotated using fixed, non-trainable R_y and R_z gates;
    the rotation angles are computed as a linear combination (weighted sum) of the features in its group and scaled
    by a hyperbolically decaying factor given by

        S_l = S₀ / (1 + k * (l - 1))

    where l is the 1-indexed layer number, S₀ is the initial scaling factor, and k is a decay parameter.
    The circuit is implemented with an increased depth (default 12 layers) and employs alternating entanglement
    patterns: odd layers use a ring topology (via CNOT gates) and even layers use a balanced binary tree structure.
    Additionally, fixed permutation unitaries (implemented via SWAP gates) are applied after selected layers
    (by default after layers 4, 8, and 11) to reshuffle qubit ordering and promote inter-qubit mixing.

    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        layers (int): Number of reuploading layers (default: 12).
        weight_y (np.ndarray): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
        s0 (float): Initial scaling factor S₀ (default: 1.0).
        k (float): Decay parameter for the hyperbolic decay (default: 0.1).
        perm_layers (list): List of 1-indexed layers where permutation unitaries are applied (default: [4, 8, 11]).
        permutation_pairs (list): List of (int, int) tuples for SWAP gates (default: [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 12,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None,
                 s0: float = 1.0, k: float = 0.1,
                 perm_layers: list = None, permutation_pairs: list = None) -> None:
        """Initialize the Extended-Depth Hyperbolic Decay Enhanced Permutation Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of reuploading layers. Defaults to 12.
            weight_y (np.ndarray, optional): Fixed coefficients for R_y rotations, shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Fixed coefficients for R_z rotations, shape (layers, n_qubits).
                                             Defaults to an array of ones.
            s0 (float, optional): Initial scaling factor S₀. Defaults to 1.0.
            k (float, optional): Decay parameter for hyperbolic decay. Defaults to 0.1.
            perm_layers (list, optional): List of 1-indexed layers at which to apply permutation unitaries.
                                          Defaults to [4, 8, 11].
            permutation_pairs (list, optional): List of (int, int) tuples defining SWAP gates for the permutation unitary.
                                                Defaults to [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.s0 = s0
        self.k = k
        self.perm_layers = perm_layers if perm_layers is not None else [4, 8, 11]
        self.permutation_pairs = permutation_pairs if permutation_pairs is not None else [
            (0, n_qubits - 1), (1, n_qubits - 2), (2, n_qubits - 3), (3, n_qubits - 4), (4, n_qubits - 5)
        ]

        # Ensure that the 80-dimensional input can be evenly partitioned among qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for disjoint feature grouping.")
        self.group_size = 80 // self.n_qubits  # Each group has 8 features

        # Set default fixed rotation coefficients if not provided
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

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        # Loop over each reuploading layer
        for layer in range(self.layers):
            effective_layer = layer + 1  # Convert to 1-indexed layer number
            # Compute the hyperbolically decaying scaling factor S_l = S₀ / (1 + k*(l-1))
            S_l = self.s0 / (1 + self.k * (effective_layer - 1))

            # Local encoding: apply fixed R_z and R_y rotations for each qubit
            for q in range(self.n_qubits):
                start_idx = q * self.group_size
                end_idx = (q + 1) * self.group_size
                group_sum = float(np.sum(x[start_idx:end_idx]))
                theta_z = self.weight_z[layer, q] * S_l * group_sum
                theta_y = self.weight_y[layer, q] * S_l * group_sum
                qml.RZ(phi=theta_z, wires=[q])
                qml.RY(phi=theta_y, wires=[q])

            # Entanglement unitary U_ent^(l)
            if effective_layer % 2 == 1:
                # Odd layer: use ring topology
                for q in range(self.n_qubits):
                    next_q = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, next_q])
            else:
                # Even layer: use balanced binary tree entanglement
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

            # Apply permutation unitary if this layer is selected
            if effective_layer in self.perm_layers:
                for (q1, q2) in self.permutation_pairs:
                    qml.SWAP(wires=[q1, q2])
