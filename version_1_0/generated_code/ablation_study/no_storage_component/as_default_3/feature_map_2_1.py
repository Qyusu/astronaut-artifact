import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DeepAlternatingHybridReuploadingFeatureMap(BaseFeatureMap):
    """Deep Alternating Hybrid Reuploading Feature Map class.

    This feature map partitions an 80-dimensional input into 10 groups (each of 8 features),
    and encodes each group onto a distinct qubit using fixed linear RY and RZ rotations.
    The circuit is constructed in multiple layers. In each layer, the rotations are applied
    followed by an entangling unitary U_ent which alternates between two schemes:
      - For odd-numbered layers (1, 3, ...): a ring topology of CNOT gates is used (U_ring).
      - For even-numbered layers (2, 4, ...): a balanced binary tree configuration is employed (U_tree).
    These alternating entanglement patterns enhance both local and global feature interactions.

    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        layers (int): Number of layers in the feature map.
        weight_y (np.ndarray): Fixed non-trainable coefficients for the RY rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed non-trainable coefficients for the RZ rotations with shape (layers, n_qubits).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 3, 
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None) -> None:
        """Initialize the Deep Alternating Hybrid Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers in the feature map. Defaults to 3.
            weight_y (np.ndarray, optional): Coefficients for RY rotations with shape (layers, n_qubits).
                                             Defaults to None, in which case a default array of ones is used.
            weight_z (np.ndarray, optional): Coefficients for RZ rotations with shape (layers, n_qubits).
                                             Defaults to None, in which case a default array of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

        # Ensure that 80 features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for correct grouping of features.")

        # Set default coefficients if not provided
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
        """Create quantum circuit of the Deep Alternating Hybrid Reuploading Feature Map.
        
        The process for each layer is as follows:
          1. Divide the 80-dimensional input into n_qubits groups of equal size.
          2. For each qubit (corresponding to a group), compute the sum of features in the group.
          3. Compute rotation angles:
                theta_y = weight_y[layer, qubit] * (sum of features in group)
                theta_z = weight_z[layer, qubit] * (sum of features in group)
          4. Apply RY and RZ rotations to each qubit with these angles.
          5. Apply an entangling unitary U_ent:
                - For odd-numbered layers (l = 1, 3, ...): use a ring topology of CNOT gates.
                - For even-numbered layers (l = 2, 4, ...): use a balanced binary tree of CNOT gates.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        group_size: int = 80 // self.n_qubits

        # Iterate over each layer
        for layer in range(self.layers):
            # Apply fixed linear rotations on each qubit based on its feature group
            for qubit in range(self.n_qubits):
                start_index: int = qubit * group_size
                end_index: int = (qubit + 1) * group_size
                group_sum: float = float(np.sum(x[start_index:end_index]))

                # Calculate rotation angles using provided (non-trainable) coefficients
                theta_y: float = float(self.weight_y[layer, qubit] * group_sum)
                theta_z: float = float(self.weight_z[layer, qubit] * group_sum)

                # Apply rotations: first RY then RZ (order chosen for consistency)
                qml.RY(phi=theta_y, wires=[qubit])
                qml.RZ(phi=theta_z, wires=[qubit])

            # Apply entanglement based on the layer index
            # Note: We interpret math layer numbering as (l+1) in code (since Python indexing starts at 0)
            if (layer + 1) % 2 == 1:
                # Odd-numbered layer: apply a ring topology of CNOT gates
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            else:
                # Even-numbered layer: apply a balanced binary tree of CNOT gates
                leaves = list(range(self.n_qubits))
                while len(leaves) > 1:
                    new_leaves = []
                    # Pair up adjacent qubits
                    for i in range(0, len(leaves) - 1, 2):
                        control: int = leaves[i]
                        target: int = leaves[i + 1]
                        qml.CNOT(wires=[control, target])
                        new_leaves.append(control)  # propagate the control as representative
                    # If there is an odd qubit remaining, carry it over
                    if len(leaves) % 2 == 1:
                        new_leaves.append(leaves[-1])
                    leaves = new_leaves

            # Note: Although error mitigation techniques such as zero-noise extrapolation or symmetry
            # verification can improve performance on NISQ devices, their implementations depend on hardware
            # specifics and are not incorporated with the available PennyLane operations.
