import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LayerSpecificPermutationAndCalibrationReuploadingFeatureMap(BaseFeatureMap):
    """Layer-Specific Permutation and Calibration Reuploading Feature Map class.

    This feature map partitions an 80-dimensional PCA-reduced MNIST input into 10 disjoint groups, each of 8 features,
    so that every qubit processes an independent subset of the data. Each group's features are first normalized (zero-centering
    and scaling) to produce x'_i values. Then, for each layer, fixed R_z and R_y rotations are applied to each qubit
    with rotation angles computed as

        θ^(l)_(q,z) = a^(l)_(q,z) · S_l · (Σ_(i∈G_q) x'_i)
        θ^(l)_(q,y) = a^(l)_(q,y) · S_l · (Σ_(i∈G_q) x'_i)

    where a^(l)_(q,α) are fixed non-trainable coefficients provided in weight_z and weight_y, and S_l is a layer-specific
    scaling factor (calibrated so that early layers use higher values and later layers lower values). After encoding, a
    fixed permutation unitary U_perm^(l) is applied (implemented via SWAP gates) to reshuffle the qubit ordering in a
    layer-specific manner. The circuit then applies an entangling unitary U_ent^(l) that alternates by layer: odd layers
    employ a ring topology while even layers use a balanced binary tree.

    Attributes:
        n_qubits (int): Number of qubits (default 10).
        layers (int): Number of reuploading layers (default 2).
        weight_y (np.ndarray): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
        scaling_factors (np.ndarray): Layer-dependent scaling factors S_l with shape (layers,).
                                      Default: linearly spaced from 1.0 to 0.8.
        permutation_pairs (list): List of lists containing tuples of qubit index pairs for SWAP gates implementing
                                  the layer-specific permutation. Default: same fixed permutation for each layer
                                  that reverses the qubit order, e.g. [(0,9), (1,8), (2,7), (3,6), (4,5)].
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None,
                 scaling_factors: np.ndarray = None, permutation_pairs: list = None) -> None:
        """Initialize the Layer-Specific Permutation and Calibration Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of reuploading layers. Defaults to 2.
            weight_y (np.ndarray, optional): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            scaling_factors (np.ndarray, optional): Layer-dependent scaling factors S_l with shape (layers,).
                                                    Defaults to a linear schedule from 1.0 to 0.8.
            permutation_pairs (list, optional): A list of length 'layers', where each element is a list of (int, int) tuples
                                                that define the SWAP gates for the permutation unitary.
                                                Defaults to the same permutation for each layer: [(0, n_qubits-1),
                                                (1, n_qubits-2), (2, n_qubits-3), (3, n_qubits-4), (4, n_qubits-5)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        
        # Ensure 80 features can be evenly partitioned among the qubits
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
        
        # Set default scaling factors if not provided; default: linearly spaced from 1.0 to 0.8
        if scaling_factors is None:
            self.scaling_factors = np.linspace(1.0, 0.8, num=self.layers)
        else:
            if scaling_factors.shape != (self.layers,):
                raise ValueError("scaling_factors must have shape (layers,)")
            self.scaling_factors = scaling_factors
        
        # Set default permutation pairs if not provided
        default_perm = [(0, self.n_qubits - 1), (1, self.n_qubits - 2),
                        (2, self.n_qubits - 3), (3, self.n_qubits - 4),
                        (4, self.n_qubits - 5)]
        if permutation_pairs is None:
            # Use the same fixed permutation for each layer
            self.permutation_pairs = [default_perm for _ in range(self.layers)]
        else:
            if len(permutation_pairs) != self.layers:
                raise ValueError("permutation_pairs must be a list of length equal to the number of layers")
            self.permutation_pairs = permutation_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Layer-Specific Permutation and Calibration Reuploading Feature Map.

        The input 80-dimensional vector x is split into 10 disjoint groups (each of size 8). For each layer l:
          1. For each qubit q, the group G_q is normalized (zero-centering and scaling), and its normalized features are
             summed to yield Σ_(i∈G_q) x'_i.
          2. Fixed R_z and R_y rotations are applied with angles computed as
                 angle_z = weight_z[l, q] * scaling_factors[l] * (Σ_(i∈G_q) x'_i)
                 angle_y = weight_y[l, q] * scaling_factors[l] * (Σ_(i∈G_q) x'_i)
          3. An entanglement block U_ent^(l) is applied:
                 - For odd layers (l odd): a ring topology via CNOT gates.
                 - For even layers (l even): a balanced binary tree entanglement via CNOT gates.
          4. A layer-specific permutation unitary U_perm^(l) is applied via SWAP gates as defined by permutation_pairs[l].

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        eps = 1e-8  # small number to avoid division by zero in normalization
        
        for layer in range(self.layers):
            # Local encoding: Process each qubit separately
            for q in range(self.n_qubits):
                start_idx = q * self.group_size
                end_idx = (q + 1) * self.group_size
                group = x[start_idx:end_idx]
                # Normalize the group: zero-center and scale by standard deviation
                mean_val = np.mean(group)
                std_val = np.std(group)
                normalized_group = (group - mean_val) / (std_val + eps)
                group_sum = float(np.sum(normalized_group))
                
                # Compute rotation angles with layer-specific scaling factor S_l
                angle_z = self.weight_z[layer, q] * self.scaling_factors[layer] * group_sum
                angle_y = self.weight_y[layer, q] * self.scaling_factors[layer] * group_sum
                
                qml.RZ(phi=angle_z, wires=[q])
                qml.RY(phi=angle_y, wires=[q])
            
            # Entanglement block U_ent^(l)
            effective_layer = layer + 1  # convert to 1-indexed for parity check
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
            
            # Apply the layer-specific permutation unitary U_perm^(l) via SWAP gates
            for (q1, q2) in self.permutation_pairs[layer]:
                qml.SWAP(wires=[q1, q2])
