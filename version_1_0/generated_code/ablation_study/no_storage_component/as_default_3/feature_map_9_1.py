import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SparsePermutationWithLinearDecayFeatureMap(BaseFeatureMap):
    """Sparse Permutation with Linear Decay Feature Map class.

    This feature map partitions an 80-dimensional PCA-reduced MNIST input into 10 non-overlapping groups,
    so that each qubit (of a 10-qubit simulator) processes a unique subset of 8 features. Each qubit is then
    encoded using fixed R_y and R_z rotations. The rotation angles are computed as linear combinations of the
    features from its group and modulated by a scaling factor S_l that decays linearly with layer depth according
    to the formula:

        S_l = S₀ - δ * (l - 1),

    where l is the layer index (starting at 1), S₀ is the initial scaling factor, and δ is the decay rate.
    The circuit employs an alternating entanglement scheme: odd layers use a ring topology (cyclic CNOT connections),
    while even layers employ a balanced binary tree structure. Additionally, sparse, fixed permutation unitaries
    (implemented via SWAP gates) are interleaved every three layers to reshuffle the qubit ordering and
    improve inter-qubit mixing.

    The overall unitary applied is given by:

      |Φ(x)⟩ = (∏_{l ∈ L_perm} U_perm^(l)) ∏_{l=1}^{L} [ U_ent^(l) ( ⨂_{q=1}^{10} R_z(a^(l)_{q,z} · S_l · Σ_{i∈G_q} x_i) R_y(a^(l)_{q,y} · S_l · Σ_{i∈G_q} x_i) ) ] |0⟩,

    where G_q denotes the disjoint feature group for qubit q.

    Attributes:
        n_qubits (int): Number of qubits (default 10).
        layers (int): Number of reuploading layers (default 3).
        weight_y (np.ndarray): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
        s0 (float): Initial scaling factor S₀ (default 1.0).
        delta (float): Linear decay rate δ (default 0.1).
        permutation_pairs (list): List of (int, int) tuples for SWAP gates used in the permutation unitary.
                                  Default: [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)].
    """

    def __init__(self, n_qubits: int = 10, layers: int = 3,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None,
                 s0: float = 1.0, delta: float = 0.1,
                 permutation_pairs: list = None) -> None:
        """Initialize the Sparse Permutation with Linear Decay Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of reuploading layers. Defaults to 3.
            weight_y (np.ndarray, optional): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            s0 (float, optional): Initial scaling factor S₀. Defaults to 1.0.
            delta (float, optional): Linear decay rate δ. Defaults to 0.1.
            permutation_pairs (list, optional): List of (int, int) tuples for SWAP gates implementing the permutation.
                                                Defaults to [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.s0: float = s0
        self.delta: float = delta

        # Ensure that 80 features can be evenly partitioned among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for disjoint feature grouping.")
        self.group_size: int = 80 // self.n_qubits  # Each group has 8 features

        # Set fixed rotation coefficients for each layer and qubit if not provided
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

        # Set the default permutation pairs if not provided
        if permutation_pairs is None:
            self.permutation_pairs = [(0, self.n_qubits - 1), (1, self.n_qubits - 2),
                                        (2, self.n_qubits - 3), (3, self.n_qubits - 4),
                                        (4, self.n_qubits - 5)]
        else:
            self.permutation_pairs = permutation_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Sparse Permutation with Linear Decay Feature Map.

        The input x (of shape (80,)) is partitioned into 10 disjoint groups (each of size 8). For each layer l (1-indexed):
          - Compute the scaling factor S_l = s0 - delta * (l - 1).
          - For each qubit q, calculate the sum of the features in its group, and apply R_z and R_y rotations with
            angles:
                theta_z = weight_z[l, q] * S_l * (sum_{i in G_q} x_i)
                theta_y = weight_y[l, q] * S_l * (sum_{i in G_q} x_i).
          - Apply the entanglement unitary U_ent^(l): use a ring topology if l is odd, or a balanced binary tree if l is even.
          - Additionally, if l is a permutation layer (every 3rd layer), apply the fixed permutation unitary via SWAPs.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        # Loop over each layer (0-indexed internally; l_effective = layer + 1)
        for layer in range(self.layers):
            l_effective = layer + 1
            # Compute the scaling factor for this layer: S_l = s0 - delta * (l_effective - 1)
            S_l = self.s0 - self.delta * (l_effective - 1)

            # Local encoding for each qubit
            for q in range(self.n_qubits):
                start_idx = q * self.group_size
                end_idx = (q + 1) * self.group_size
                group_sum = float(np.sum(x[start_idx:end_idx]))
                theta_z = self.weight_z[layer, q] * S_l * group_sum
                theta_y = self.weight_y[layer, q] * S_l * group_sum
                qml.RZ(phi=theta_z, wires=[q])
                qml.RY(phi=theta_y, wires=[q])

            # Entanglement block U_ent^(l)
            if l_effective % 2 == 1:
                # Odd layer: ring topology (each qubit entangled with its neighbor)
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

            # Apply sparse permutation unitary every 3 layers
            if l_effective % 3 == 0:
                for (q1, q2) in self.permutation_pairs:
                    qml.SWAP(wires=[q1, q2])
