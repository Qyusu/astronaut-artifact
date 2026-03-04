import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List


class SeedFeatureMap(BaseFeatureMap):
    """
    PCA-Informed Inter-Group Controlled Rotation Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input by first dividing it into 10 groups
    of 8 features each. In each of the 9 re-uploading layers, every qubit (mapped to a group) undergoes
    three single-qubit rotations. The order of these rotations is cyclically permuted across layers so that
    the rotation types (RX, RY, RZ) are applied in a different order. The rotation angles are computed by
    applying fixed linear transformations (with fixed factors gamma, beta, and delta) to the group features.
    
    After the single-qubit rotations, a controlled two-qubit rotation block is applied. For each qubit, a
    CRZ gate is applied between it and its nearest neighbor, with an angle determined as a weighted average
    of the (normalized) features from the two groups. 
    
    Next, a PCA-informed predetermined permutation operator (precomputed offline and stored in pca_perm)
    is applied to reorder the qubits such that those hosting highly correlated features become adjacent.
    
    Finally, an entanglement block is applied which alternates between a ring (nearest-neighbor CZ gates) topology
    and a fully connected topology across layers, thus promoting both local and global mixing of quantum states.

    The full circuit is constructed as:

        |Φ(x)⟩ = ∏_{l=1}^{9} [ P^(l) · U_ent^(l) · U_CR^(l) · ( ⊗_{j=1}^{10} R_{π_l(1)}(γ·x_{g(l,j)})
                    R_{π_l(2)}(β·x_{g(l,j)}) R_{π_l(3)}(δ·x_{g(l,j)}) ) ] |0⟩^(⊗10)

    where the function g(l,j) selects the feature from group j in a cyclic manner over the 8 features in that group.
    Note: Input features x are assumed to be in [0, 1] and are normalized inside the circuit to [-π, π].
    """

    def __init__(self, n_qubits: int, gamma: float = np.pi/4, beta: float = np.pi/4, delta: float = np.pi/4, cr_factor: float = np.pi/10) -> None:
        """
        Initialize the PCA-Informed Inter-Group Controlled Rotation Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 in the target simulator).
            gamma (float): Scaling factor for the first rotation in the layer (default: π/4).
            beta (float): Scaling factor for the second rotation in the layer (default: π/4).
            delta (float): Scaling factor for the third rotation in the layer (default: π/4).
            cr_factor (float): Scaling factor for controlled rotation angles (default: π/10).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Number of layers for re-uploading
        self.num_layers: int = 9
        self.gamma: float = gamma
        self.beta: float = beta
        self.delta: float = delta
        self.cr_factor: float = cr_factor

        # Precomputed PCA-informed permutation operator as a list.
        # This permutation reorders the qubits such that highly correlated features become adjacent.
        # For a 10-qubit system, a sample permutation is provided; otherwise, use the identity permutation.
        if self.n_qubits == 10:
            self.pca_perm: List[int] = [2, 5, 8, 1, 4, 7, 0, 3, 6, 9]
        else:
            self.pca_perm: List[int] = list(range(self.n_qubits))

        # Define the cyclic orders for single-qubit rotations across layers.
        # Each element in the list is a list of three rotation gates in a particular cyclic order.
        # The rotation angles are assigned fixed factors: first gate uses gamma, second uses beta, third uses delta.
        self.rotation_orders = [
            [qml.RX, qml.RY, qml.RZ],
            [qml.RY, qml.RZ, qml.RX],
            [qml.RZ, qml.RX, qml.RY]
        ]

    def apply_pca_permutation(self) -> None:
        """
        Apply the PCA-informed permutation operator to reorder qubits.

        The permutation is provided as a list (self.pca_perm) where the i-th element indicates the original wire
        that should be moved to the i-th position. This function computes the inverse permutation and decomposes
        it into cycles, applying SWAP gates for each cycle.
        """
        n = self.n_qubits
        target = self.pca_perm  # target new order: position i should get qubit from wire target[i]

        # Compute the inverse permutation: for each original wire i, determine its new position.
        inv_perm = [0] * n
        for new_pos, original in enumerate(target):
            inv_perm[original] = new_pos

        visited = [False] * n
        # Decompose the permutation defined by inv_perm (mapping: i -> inv_perm[i]) into cycles
        for i in range(n):
            if not visited[i]:
                cycle = []
                current = i
                while not visited[current]:
                    visited[current] = True
                    cycle.append(current)
                    current = inv_perm[current]
                # For cycles longer than 1, perform swaps to implement the cycle
                if len(cycle) > 1:
                    # Swap the first element with every other element in the cycle
                    for j in range(1, len(cycle)):
                        qml.SWAP(wires=[cycle[0], cycle[j]])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the PCA-Informed Inter-Group Controlled Rotation Feature Map.

        The 80-dimensional input x is divided into 10 groups containing 8 features each. For each re-uploading
        layer l (from 1 to 9):
          - Each qubit j (0 <= j < 10) encodes a group feature taken from index = 8*j + ((l-1) mod 8).
            The feature value is normalized from [0,1] to [-π, π] and then used in three single-qubit rotations.
            The order of these rotations is dictated by a cyclic permutation across layers.
          - A controlled two-qubit rotation block is applied, where for each qubit i, a CRZ gate acts between
            qubit i and its neighbor (i+1 mod n_qubits) with an angle computed as cr_factor times the
            average of the normalized features from the two qubits.
          - A PCA-informed predetermined permutation operator is then applied via SWAP gates, reordering the
            qubits as specified in self.pca_perm.
          - Finally, an entanglement block is executed which alternates between a ring topology (nearest-neighbor CZ gates)
            and a fully connected topology (CZ gates between every pair of qubits), depending on the layer index.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # Loop over each of the 9 re-uploading layers (l = 1, ..., 9)
        for l in range(1, self.num_layers + 1):
            # Select the rotation order for this layer based on cyclic permutation: index 0,1,2 repeated.
            rot_order = self.rotation_orders[(l - 1) % len(self.rotation_orders)]

            # Single-qubit rotations for each qubit (each representing a group)
            for qubit in range(self.n_qubits):
                # Determine the feature index for group qubit in layer l; cycles over the 8 features in each group
                # g(l,j) = 8 * qubit + ((l - 1) mod 8)
                feature_index = 8 * qubit + ((l - 1) % 8)
                # Retrieve the feature and normalize it from [0, 1] to [-π, π]
                feature = x[feature_index]
                scaled_feature = (feature - 0.5) * 2 * np.pi

                # Apply three single-qubit rotations in the cyclic order
                # First rotation uses factor gamma, second uses beta, third uses delta
                rot_order[0](phi=self.gamma * scaled_feature, wires=[qubit])
                rot_order[1](phi=self.beta * scaled_feature, wires=[qubit])
                rot_order[2](phi=self.delta * scaled_feature, wires=[qubit])

            # Controlled two-qubit rotation block
            # For each qubit i, apply a CRZ gate with its nearest neighbor (i+1 mod n_qubits)
            for i in range(self.n_qubits):
                j = (i + 1) % self.n_qubits
                # Recompute the normalized features for qubits i and j in this layer
                feature_i = x[8 * i + ((l - 1) % 8)]
                feature_j = x[8 * j + ((l - 1) % 8)]
                scaled_i = (feature_i - 0.5) * 2 * np.pi
                scaled_j = (feature_j - 0.5) * 2 * np.pi
                angle = self.cr_factor * ((scaled_i + scaled_j) / 2)
                qml.CRZ(phi=angle, wires=[i, j])

            # Apply the PCA-informed predetermined permutation operator
            self.apply_pca_permutation()

            # Entanglement block: alternate topology based on layer index
            # For odd layers, apply a ring (nearest-neighbor) entanglement using CZ gates
            # For even layers, apply a fully connected entanglement (CZ between all pairs of qubits)
            if l % 2 == 1:
                for i in range(self.n_qubits):
                    next_qubit = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, next_qubit])
            else:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
