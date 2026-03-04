import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalMultiAxisStarRingEntanglementFeatureMap(BaseFeatureMap):
    """
    Hierarchical Multi-Axis Star-Ring Entanglement Feature Map.

    This feature map divides the 80-dimensional input feature vector into 8 disjoint groups,
    each corresponding to one reuploading layer. In every layer, 10 qubits (assumed to be the
    total number of qubits) are each encoded using two fixed rotations:
      - An R_y rotation with angle π * x
      - An R_z rotation with angle (π/2) * x
    where the feature used for qubit i in layer j is x[10*j + i] (with 0-indexing).

    After the rotations, a two-step entanglement method is applied:
      1. Ring entanglement: CZ gates are applied between each qubit and its neighbor in a cyclic
         fashion (i.e., qubit i and qubit (i+1) mod n_qubits).
      2. Star entanglement: A central hub qubit (chosen as qubit 0) is entangled with all
         other qubits via CZ gates.

    The overall circuit for each layer is given by:
      for j in range(8):
          for i in range(n_qubits):
              RY(pi * x[10*j + i], wires=i)
              RZ((pi/2) * x[10*j + i], wires=i)
          for i in range(n_qubits):  # Ring entanglement
              CZ(wires=[i, (i+1) mod n_qubits])
          for i in range(1, n_qubits):  # Star entanglement from hub qubit 0
              CZ(wires=[0, i])

    Note: The feature map is designed to work on a 10-qubit simulator, where the 80 input
    features are partitioned into 8 groups of 10 features each.
    """
    def __init__(self, n_qubits: int, layers: int = 8) -> None:
        """Initialize the Hierarchical Multi-Axis Star-Ring Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. For the 80-dimensional input, this should be 10.
            layers (int, optional): Number of reuploading layers. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

    def feature_map(self, x: np.ndarray) -> None:
        """Generate the quantum circuit for the Hierarchical Multi-Axis Star-Ring Entanglement Feature Map.

        The input vector x is expected to be an 80-dimensional NumPy array (with features normalized
        to [0, 1]). It is divided into 8 disjoint groups; each group is applied in one of the 8 layers.

        Args:
            x (np.ndarray): The input feature vector of shape (80,).
        """
        # Iterate over each reuploading layer
        for layer in range(self.layers):
            # For each qubit in the layer, apply fixed rotations based on the corresponding feature
            for qubit in range(self.n_qubits):
                # Compute the feature index for this layer and qubit; each layer gets a disjoint block of 10 features
                feature_index = layer * self.n_qubits + qubit

                # Calculate rotation angles
                ry_angle = np.pi * x[feature_index]
                rz_angle = (np.pi / 2) * x[feature_index]

                # Apply RY followed by RZ on the qubit
                qml.RY(phi=ry_angle, wires=[qubit])
                qml.RZ(phi=rz_angle, wires=[qubit])

            # Apply ring entanglement: connect each qubit with its neighbor in a cyclic fashion
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, target])

            # Apply star entanglement: connect a central hub (qubit 0) with all other qubits
            for qubit in range(1, self.n_qubits):
                qml.CZ(wires=[0, qubit])
