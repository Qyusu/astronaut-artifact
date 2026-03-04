import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PiecewiseLinearDecayAlternatingPermutationFeatureMap(BaseFeatureMap):
    """Piecewise Linear Decay Alternating Permutation Feature Map.

    The feature map partitions an 80-dimensional input into 10 non-overlapping groups (each of 8 features),
    ensuring complete and non-redundant encoding onto 10 qubits. Each qubit is operated on by fixed R_y and R_z rotations,
    where the rotation angles are computed as a linear function of the features in its designated group and modulated by a
    scaling factor S_l. The scaling factor follows a piecewise linear schedule defined as:

        S_l = S₀,                     for l ≤ L₁
        S_l = S₀ - δ · (l - L₁),       for l > L₁

    where l is the layer index (starting at 1). The circuit employs multiple reuploading layers with alternating
    entanglement topologies: odd layers use a ring topology (via CNOT gates) to capture cyclic local correlations,
    whereas even layers use a balanced binary tree structure to enable hierarchical global aggregation.
    Additionally, fixed permutation unitaries are applied after specific layers (by default, layers 3 and 7) via SWAP
    gates to enhance inter-qubit mixing without significantly increasing circuit depth.

    Attributes:
        n_qubits (int): Number of qubits (default 10).
        layers (int): Number of reuploading layers (default 8).
        weight_y (np.ndarray): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
        s0 (float): Initial scaling factor (S₀, default 1.0).
        delta (float): Linear decay rate (δ, default 0.1).
        L1 (int): Layer threshold for decay (default 5).
        perm_layers (list): List of 1-indexed layers at which to apply the permutation unitary (default [3, 7]).
        permutation_pairs (list): List of (int, int) tuples for SWAP gates (default: [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None,
                 s0: float = 1.0, delta: float = 0.1, L1: int = 5,
                 perm_layers: list = None, permutation_pairs: list = None) -> None:
        """Initialize the Piecewise Linear Decay Alternating Permutation Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of reuploading layers. Defaults to 8.
            weight_y (np.ndarray, optional): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            s0 (float, optional): Initial scaling factor S₀. Defaults to 1.0.
            delta (float, optional): Linear decay rate δ. Defaults to 0.1.
            L1 (int, optional): Layer threshold for decay. Defaults to 5.
            perm_layers (list, optional): List of 1-indexed layers where permutation is applied. Defaults to [3, 7].
            permutation_pairs (list, optional): List of (int, int) tuples defining SWAP gates. Defaults to
                                                [(0, n_qubits-1), (1, n_qubits-2), (2, n_qubits-3),
                                                 (3, n_qubits-4), (4, n_qubits-5)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.s0 = s0
        self.delta = delta
        self.L1 = L1
        self.perm_layers = perm_layers if perm_layers is not None else [3, 7]
        self.permutation_pairs = permutation_pairs if permutation_pairs is not None else [
            (0, n_qubits - 1), (1, n_qubits - 2), (2, n_qubits - 3), (3, n_qubits - 4), (4, n_qubits - 5)
        ]
        
        # Ensure the 80-dimensional input can be evenly partitioned among qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for disjoint feature grouping.")
        self.group_size = 80 // self.n_qubits
        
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

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")
        
        for layer in range(self.layers):
            l_eff = layer + 1  # 1-indexed layer number
            # Compute the scaling factor S_l based on the piecewise linear decay schedule
            if l_eff <= self.L1:
                S_l = self.s0
            else:
                S_l = self.s0 - self.delta * (l_eff - self.L1)
            
            # Local encoding: Apply fixed R_z and R_y rotations for each qubit
            for q in range(self.n_qubits):
                start_idx = q * self.group_size
                end_idx = (q + 1) * self.group_size
                group_sum = float(np.sum(x[start_idx:end_idx]))
                theta_z = self.weight_z[layer, q] * S_l * group_sum
                theta_y = self.weight_y[layer, q] * S_l * group_sum
                qml.RZ(phi=theta_z, wires=[q])
                qml.RY(phi=theta_y, wires=[q])
            
            # Entanglement: Alternate entanglement topology based on layer parity
            if l_eff % 2 == 1:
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
            
            # Apply fixed permutation unitary at selected layers
            if l_eff in self.perm_layers:
                for (q1, q2) in self.permutation_pairs:
                    qml.SWAP(wires=[q1, q2])
