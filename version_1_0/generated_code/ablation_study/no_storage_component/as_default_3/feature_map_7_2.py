import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SimplifiedEndAggregationAlternatingFeatureMap(BaseFeatureMap):
    """Simplified End-Aggregation Alternating Feature Map class.

    This feature map encodes an 80-dimensional MNIST input (after PCA reduction) by partitioning the input into 10
    disjoint groups, each of which is fed into a dedicated qubit. For each reuploading layer, fixed, non-trainable
    R_z and R_y rotations are applied with rotation angles computed as linear functions of the grouped features
    scaled by offline-calibrated factors. The entanglement block alternates by layer: odd layers use a ring topology,
    while even layers use a balanced binary tree structure to integrate local and global information, respectively.

    The overall unitary for the feature map is given by:

        |Φ(x)⟩ = ∏_(l=1)^L [ U_ent^(l) ( ⨂_(q=1)^10 R_z(b^(l)_(q,z) Σ_(i∈G_q) x_i) R_y(b^(l)_(q,y) Σ_(i∈G_q) x_i) ) ] |0⟩,

    where G_q denotes the disjoint feature group for qubit q, and the coefficients b^(l)_(q,α) (for α ∈ {z, y}) are fixed
    and provided via non-trainable parameters.

    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        layers (int): Number of reuploading layers in the circuit.
        weight_y (np.ndarray): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None) -> None:
        """Initialize the Simplified End-Aggregation Alternating Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of reuploading layers. Defaults to 2.
            weight_y (np.ndarray, optional): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

        # Verify that 80 features can be evenly partitioned among the qubits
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

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified End-Aggregation Alternating Feature Map.

        The 80-dimensional input vector is split into 10 disjoint groups, each of size 8. For each layer l:
          1. Local Encoding: For each qubit q, compute the sum of the features in group G_q and apply fixed R_z and
             R_y rotations with angles:
                 theta_z = weight_z[l, q] * (Σ_(i∈G_q) x_i)
                 theta_y = weight_y[l, q] * (Σ_(i∈G_q) x_i)
          2. Entanglement: Apply an entanglement block U_ent^(l) which follows:
                 - For odd-numbered layers (l odd): a ring topology is used (each qubit entangled with its neighbor via CNOT).
                 - For even-numbered layers (l even): a balanced binary tree structure is used to fuse information.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        # Iterate over each reuploading layer
        for layer in range(self.layers):
            # Local encoding: apply fixed R_z and R_y rotations on each qubit
            for q in range(self.n_qubits):
                start_idx = q * self.group_size
                end_idx = (q + 1) * self.group_size
                group_sum = float(np.sum(x[start_idx:end_idx]))
                theta_z = self.weight_z[layer, q] * group_sum
                theta_y = self.weight_y[layer, q] * group_sum
                qml.RZ(phi=theta_z, wires=[q])
                qml.RY(phi=theta_y, wires=[q])

            # Entanglement block
            effective_layer = layer + 1  # Convert to 1-indexed layer number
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
