import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ProgressiveScalingAndMultiPermutationAlternatingFeatureMap(BaseFeatureMap):
    """Progressive Scaling and Multi-Permutation Alternating Feature Map class.

    This feature map partitions an 80-dimensional PCA-reduced MNIST input into 10 disjoint groups (each containing 8 features),
    so that each qubit processes a unique subset of the data. For every layer l, fixed R_z and R_y rotations are applied to
    each qubit. The rotation angles are computed as linear functions of the summed features from each group and are further
    modulated by a progressive calibration factor S_l that decays with depth following
          S_l = S_0 * exp(-γ * (l+1)),
    where S_0 and γ are fixed hyperparameters. 

    After the encoding step in each layer, an entanglement unitary U_ent^(l) is applied. The entanglement structure
    alternates: odd layers employ a ring topology (each qubit is entangled with its neighbor via CNOT gates), while even
    layers use a balanced binary tree to aggregate global correlations. Moreover, every third layer (i.e. when (l+1) mod 3 == 0)
    a fixed, layer-specific permutation unitary U_perm^(l) is interleaved, implemented via a set of SWAP gates, to reshuffle
    the qubit ordering and promote uniform mixing.

    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        layers (int): Number of reuploading layers.
        weight_y (np.ndarray): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
        s0 (float): Initial scaling factor S_0 (default is 1.0).
        gamma (float): Decay rate for the scaling factors (default is 0.1).
        permutation_pairs (list): List of tuples specifying SWAP gate pairs for the permutation unitary.
                                  Default is [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)].
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None,
                 s0: float = 1.0, gamma: float = 0.1,
                 permutation_pairs: list = None) -> None:
        """Initialize the Progressive Scaling and Multi-Permutation Alternating Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of reuploading layers. Defaults to 2.
            weight_y (np.ndarray, optional): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            s0 (float, optional): Initial scaling factor S_0. Defaults to 1.0.
            gamma (float, optional): Decay rate for the scaling factors. Defaults to 0.1.
            permutation_pairs (list, optional): List of (int, int) tuples for SWAP gates in the permutation unitary.
                                                Defaults to [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.s0 = s0
        self.gamma = gamma

        # Ensure that 80 features can be evenly partitioned into disjoint groups
        if 80 % n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for disjoint feature grouping.")
        self.group_size = 80 // n_qubits  # Each group contains 8 features

        # Set default fixed rotation coefficients if not provided
        if weight_y is None:
            self.weight_y = np.ones((layers, n_qubits))
        else:
            if weight_y.shape != (layers, n_qubits):
                raise ValueError("weight_y must have shape (layers, n_qubits)")
            self.weight_y = weight_y

        if weight_z is None:
            self.weight_z = np.ones((layers, n_qubits))
        else:
            if weight_z.shape != (layers, n_qubits):
                raise ValueError("weight_z must have shape (layers, n_qubits)")
            self.weight_z = weight_z

        # Set default permutation pairs if not provided
        if permutation_pairs is None:
            self.permutation_pairs = [(0, n_qubits - 1), (1, n_qubits - 2),
                                        (2, n_qubits - 3), (3, n_qubits - 4),
                                        (4, n_qubits - 5)]
        else:
            self.permutation_pairs = permutation_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must have shape (80,).")

        # Loop over each layer
        for layer in range(self.layers):
            # Compute the progressive scaling factor S_l for this layer
            S_l = self.s0 * np.exp(-self.gamma * (layer + 1))

            # Local encoding: apply fixed R_z and R_y rotations for each qubit
            for q in range(self.n_qubits):
                start_idx = q * self.group_size
                end_idx = (q + 1) * self.group_size
                group_sum = float(np.sum(x[start_idx:end_idx]))
                theta_z = self.weight_z[layer, q] * S_l * group_sum
                theta_y = self.weight_y[layer, q] * S_l * group_sum
                qml.RZ(phi=theta_z, wires=[q])
                qml.RY(phi=theta_y, wires=[q])

            # Entanglement unitary U_ent^(l): alternate between ring and balanced binary tree
            effective_layer = layer + 1  # 1-indexed layer number
            if effective_layer % 2 == 1:
                # Odd layer: ring topology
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

            # Apply a layer-specific permutation unitary every three layers
            if (layer + 1) % 3 == 0:
                for (q1, q2) in self.permutation_pairs:
                    qml.SWAP(wires=[q1, q2])
