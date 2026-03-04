import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class StarAugmentedAlternatingReuploadingFeatureMap(BaseFeatureMap):
    """Star-Augmented Alternating Reuploading Feature Map class.

    This feature map encodes an 80-dimensional PCA-reduced dataset by partitioning the input into 10 disjoint groups,
    where each group (of 8 features) is uniquely assigned to one qubit on a 10-qubit simulator. In each reuploading layer,
    fixed R_z and R_y rotations encode the grouped features by applying pre-calibrated linear combinations. An optional
    group normalization can be applied to ensure balanced feature scales before encoding.

    The entanglement strategy alternates with layer parity: odd layers use a ring topology to capture local correlations,
    while even layers employ a balanced binary tree to hierarchically aggregate information. After all layers have been
    applied, a final star entanglement unitary is executed, where a designated hub qubit (by default qubit 0) connects
    to all other qubits via fixed CNOT gates, aggregating global feature information.

    The rotation angles for qubit q in layer l are computed as:
        θ^(l)_(q,α) = a^(l)_(q,α) * ( (Σ_{i∈G_q} x_i) / norm_factor ),   α ∈ {z, y},
    where G_q denotes the disjoint feature group for qubit q and norm_factor is 1/group_size if normalization is enabled.

    Attributes:
        n_qubits (int): Number of qubits (default 10).
        layers (int): Number of reuploading layers in the circuit.
        weight_y (np.ndarray): Fixed, non-trainable coefficients for R_y rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed, non-trainable coefficients for R_z rotations with shape (layers, n_qubits).
        normalize (bool): If True, each group's aggregated feature is normalized by the group size (default True).
        hub_qubit (int): The designated hub qubit for the final star entanglement (default 0).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None,
                 normalize: bool = True, hub_qubit: int = 0) -> None:
        """Initialize the Star-Augmented Alternating Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers in the feature map. Defaults to 2.
            weight_y (np.ndarray, optional): Coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            normalize (bool, optional): Whether to normalize the aggregated group features by the group size. Defaults to True.
            hub_qubit (int, optional): Designated central hub qubit for the final star entanglement. Defaults to 0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.normalize: bool = normalize
        self.hub_qubit: int = hub_qubit

        # The input is 80-dimensional and must be partitionable among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for disjoint feature grouping.")
        self.group_size: int = 80 // self.n_qubits  # Each group has 8 features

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
        """Create the quantum circuit for the Star-Augmented Alternating Reuploading Feature Map.

        The 80-dimensional input is split into 10 disjoint groups (each of size 8). For each layer l:
          1. Each qubit q is encoded by applying R_z and R_y rotations with angles calculated as a fixed linear
             function of the sum of the features in group G_q. If normalization is enabled, the sum is divided
             by the group size.
          2. An entanglement block is applied:
             - For odd-numbered layers (1-indexed): a ring topology is used (each qubit entangled with its neighbor).
             - For even-numbered layers: a balanced binary tree entanglement is applied.
        After all layers, a final star entanglement unitary U_star is executed, where the designated hub qubit
        connects to every other qubit via CNOT gates.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        # Loop over each reuploading layer
        for layer in range(self.layers):
            # Local encoding on each qubit
            for q in range(self.n_qubits):
                start_index = q * self.group_size
                end_index = (q + 1) * self.group_size
                group_sum = float(np.sum(x[start_index:end_index]))
                if self.normalize:
                    group_sum /= self.group_size
                
                # Compute rotation angles using fixed coefficients
                theta_z = self.weight_z[layer, q] * group_sum
                theta_y = self.weight_y[layer, q] * group_sum
                
                qml.RZ(phi=theta_z, wires=[q])
                qml.RY(phi=theta_y, wires=[q])
            
            # Entanglement block: alternating between ring and balanced binary tree
            effective_layer = layer + 1  # 1-indexed layer number
            if effective_layer % 2 == 1:
                # Odd layer: ring topology
                for q in range(self.n_qubits):
                    next_q = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, next_q])
            else:
                # Even layer: balanced binary tree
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

        # Final star entanglement: designated hub qubit (self.hub_qubit) connects to all other qubits
        for q in range(self.n_qubits):
            if q != self.hub_qubit:
                qml.CNOT(wires=[self.hub_qubit, q])
