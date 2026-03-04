import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SelectivePermutationDeepAlternatingFeatureMap(BaseFeatureMap):
    """Selective Permutation Deep Alternating Feature Map with Mild Hyperbolic Decay

    This feature map partitions an 80-dimensional PCA-reduced MNIST input into 10 non-overlapping groups (each of 8 features),
    assigning each group to a dedicated qubit. For each layer l, each qubit is rotated by fixed R_z and R_y gates. The
    rotation angles are computed as a linear combination of the features in the corresponding group and modulated by a
    layer-specific scaling factor S_l defined by a mild hyperbolic decay function:

        S_l = S₀ / (1 + k*(l - 1))

    where S₀ is the initial scaling factor and k is the decay parameter.

    The circuit is constructed with multiple reuploading layers that alternate their entanglement structure:
      - For odd layers (l odd), a ring topology is employed via CNOT gates.
      - For even layers (l even), a balanced binary tree entanglement is applied.
    Furthermore, fixed permutation unitaries are selectively inserted after key layers (for instance, after layer 4 and
    layer 8) to reshuffle the qubit ordering and enhance inter-qubit mixing.

    The overall unitary is given by:

      |Φ(x)⟩ = (∏_{l ∈ L'_perm} U_perm^(l)) ∏_{l=1}^{L} [ U_ent^(l) ( ⨂_{q=1}^{10} R_z(b^(l)_{q,z} · S_l · Σ_(i∈G_q) x_i) R_y(b^(l)_{q,y} · S_l · Σ_(i∈G_q) x_i) ) ] |0⟩,

    where G_q denotes the disjoint feature group for qubit q, and the coefficients b^(l)_{q,z} and b^(l)_{q,y} are fixed
    non-trainable parameters.

    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        layers (int): Number of reuploading layers (default: 8).
        weight_y (np.ndarray): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
        s0 (float): Initial scaling factor S₀ (default: 1.0).
        k (float): Decay parameter for the hyperbolic decay (default: 0.1).
        perm_layers (list): List of layer indices (1-indexed) at which the permutation unitary is applied (default: [4, 8]).
        permutation_pairs (list): List of (int, int) tuples for SWAP gates implementing the permutation unitary (default: [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None,
                 s0: float = 1.0, k: float = 0.1,
                 perm_layers: list = None, permutation_pairs: list = None) -> None:
        """Initialize the Selective Permutation Deep Alternating Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of reuploading layers. Defaults to 8.
            weight_y (np.ndarray, optional): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            s0 (float, optional): Initial scaling factor S₀. Defaults to 1.0.
            k (float, optional): Decay parameter for the hyperbolic decay. Defaults to 0.1.
            perm_layers (list, optional): List of 1-indexed layer numbers at which to apply permutation unitaries.
                                          Defaults to [4, 8].
            permutation_pairs (list, optional): List of (int, int) tuples for SWAP gates to implement the permutation unitary.
                                                Defaults to [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.s0 = s0
        self.k = k
        self.perm_layers = perm_layers if perm_layers is not None else [4, 8]
        self.permutation_pairs = permutation_pairs if permutation_pairs is not None else [(0, n_qubits - 1),
                                                                                          (1, n_qubits - 2),
                                                                                          (2, n_qubits - 3),
                                                                                          (3, n_qubits - 4),
                                                                                          (4, n_qubits - 5)]

        # Check that 80 features can be evenly divided among the qubits
        if 80 % n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for disjoint feature grouping.")
        self.group_size = 80 // n_qubits  # Each group contains 8 features

        # Set default rotation coefficients if not provided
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

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Selective Permutation Deep Alternating Feature Map.

        The input vector x (of shape (80,)) is partitioned into 10 disjoint groups (each of size 8).
        For each layer l (1-indexed), the following steps are performed:
          1. Compute the layer-specific scaling factor S_l = s0 / (1 + k*(l - 1)).
          2. For each qubit q, compute the sum of features from group G_q and apply fixed R_z and R_y rotations with angles:
                theta_z = weight_z[l-1, q] * S_l * (sum_{i in G_q} x_i)
                theta_y = weight_y[l-1, q] * S_l * (sum_{i in G_q} x_i)
          3. Apply an entanglement unitary U_ent^(l): use a ring topology for odd layers and a balanced binary tree for even layers.
          4. If l is in perm_layers, apply a fixed permutation unitary via SWAP gates defined by permutation_pairs.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        for layer in range(self.layers):
            l_effective = layer + 1  # Convert to 1-indexed layer number
            # Compute the layer-specific scaling factor with mild hyperbolic decay
            S_l = self.s0 / (1 + self.k * (l_effective - 1))

            # Local encoding for each qubit
            for q in range(self.n_qubits):
                start_idx = q * self.group_size
                end_idx = (q + 1) * self.group_size
                group_sum = float(np.sum(x[start_idx:end_idx]))
                theta_z = self.weight_z[layer, q] * S_l * group_sum
                theta_y = self.weight_y[layer, q] * S_l * group_sum
                qml.RZ(phi=theta_z, wires=[q])
                qml.RY(phi=theta_y, wires=[q])

            # Entanglement unitary U_ent^(l)
            if l_effective % 2 == 1:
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

            # Apply fixed permutation unitary at selected layers
            if l_effective in self.perm_layers:
                for (q1, q2) in self.permutation_pairs:
                    qml.SWAP(wires=[q1, q2])
