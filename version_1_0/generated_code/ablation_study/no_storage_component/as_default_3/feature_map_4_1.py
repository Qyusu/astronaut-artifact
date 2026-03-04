import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SimplifiedAlternatingReuploadingFeatureMap(BaseFeatureMap):
    """Simplified Alternating Reuploading Feature Map class.

    This feature map splits an 80-dimensional input into 10 disjoint groups (each with 8 features), ensuring
    that each qubit in a 10-qubit simulator is assigned a unique set of features. In each layer, fixed R_y and
    R_z rotations are applied to each qubit with rotation angles computed as simple weighted sums of the group
    features. Following the rotations, an entanglement block is applied that alternates between a ring topology
    (for odd-numbered layers) and a balanced binary tree structure (for even-numbered layers).

    The rotation angles for qubit q in layer l are defined as:
        θ^(l)_(q,α) = a^(l)_(q,α) * (sum of features in group G_q),   α ∈ {y, z},
    where G_q denotes the non-overlapping feature group assigned to qubit q.

    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        layers (int): Number of layers in the feature map.
        weight_y (np.ndarray): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
    """
    def __init__(self, n_qubits: int = 10, layers: int = 2,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None) -> None:
        """Initialize the Simplified Alternating Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers in the feature map. Defaults to 2.
            weight_y (np.ndarray, optional): Coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

        # Ensure the 80-dimensional input can be evenly split into n_qubits groups
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for disjoint feature grouping.")
        self.group_size: int = 80 // self.n_qubits  # Each group will have 8 features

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
        """Create the quantum circuit for the Simplified Alternating Reuploading Feature Map.

        The 80-dimensional input is split into 10 disjoint groups (each of size 8). For each layer:
          1. For each qubit, an R_y rotation followed by an R_z rotation is applied. The rotation angles are
             computed as a fixed linear function (weighted sum) of the corresponding group's features.
          2. An entanglement block is applied:
             - Odd-numbered layers: a ring topology of CNOT gates.
             - Even-numbered layers: a balanced binary tree structure using CNOT gates.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        # Process each layer
        for layer in range(self.layers):
            # Apply fixed R_y and R_z rotations for each qubit
            for qubit in range(self.n_qubits):
                start_index: int = qubit * self.group_size
                end_index: int = (qubit + 1) * self.group_size
                group_sum: float = float(np.sum(x[start_index:end_index]))

                # Calculate rotation angles using fixed linear coefficients
                theta_y: float = float(self.weight_y[layer, qubit] * group_sum)
                theta_z: float = float(self.weight_z[layer, qubit] * group_sum)

                qml.RY(phi=theta_y, wires=[qubit])
                qml.RZ(phi=theta_z, wires=[qubit])

            # Apply entanglement block based on the layer number
            effective_layer: int = layer + 1  # Convert to 1-indexed layer for decision
            if effective_layer % 2 == 1:
                # Odd-numbered layer: ring topology entanglement
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            else:
                # Even-numbered layer: balanced binary tree entanglement
                leaves = list(range(self.n_qubits))
                while len(leaves) > 1:
                    new_leaves = []
                    for i in range(0, len(leaves) - 1, 2):
                        control: int = leaves[i]
                        target: int = leaves[i + 1]
                        qml.CNOT(wires=[control, target])
                        new_leaves.append(control)  # Propagate the control qubit
                    if len(leaves) % 2 == 1:
                        new_leaves.append(leaves[-1])
                    leaves = new_leaves
