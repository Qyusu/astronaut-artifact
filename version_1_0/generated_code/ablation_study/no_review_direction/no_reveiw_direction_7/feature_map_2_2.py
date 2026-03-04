import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added if needed


class SeedFeatureMap(BaseFeatureMap):
    """Hadamard-Enhanced Adaptive Linear Projection with Global Entanglement feature map.

    This feature map encodes an 80-dimensional input vector into a 10-qubit circuit.
    Each qubit is first placed into an equal superposition via a Hadamard gate. Then a fixed,
    non-trainable linear projection matrix F (of size 10x80) is used to compute a weighted
    sum of all input features for each qubit. A hardware-calibrated normalization constant s
    is applied to ensure the rotation angles remain within the optimal range. Sequential R_z
    and R_y rotations are applied on each qubit using the normalized angles.
    Finally, a global entanglement layer is implemented using Controlled-Z gates arranged in
    either a ring or heavy-hex connectivity pattern to facilitate global correlations.

    The overall circuit (without measurement) is given by:
      For j in {0,1,...,9}:
          Apply Hadamard on qubit j
          Compute angle_j = s * (Sum_{i=1}^{80} F_{ji} * x_i)
          Apply R_z(angle_j) followed by R_y(angle_j) on qubit j
      Apply global entanglement:
          For topology 'ring': CZ between qubits 0-1, 1-2, ..., 8-9, and 9-0
          For topology 'heavyhex': use a predefined heavy-hex connectivity pattern

    Args:
        n_qubits (int): Number of qubits (should be 10 for this design).
        total_features (int): Dimensionality of the input feature vector (default 80).
        global_topology (str): Global entanglement topology. Options: 'ring' or 'heavyhex'. Default is 'ring'.
        s (float): Hardware-calibrated normalization constant. Default is 0.1.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, global_topology: str = "ring", s: float = 0.1) -> None:
        """Initialize the Hadamard-Enhanced Adaptive Linear Projection with Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (and thus the number of rows in the projection matrix F).
            total_features (int): Total number of features (default is 80).
            global_topology (str): Global entanglement topology ('ring' or 'heavyhex').
            s (float): Normalization constant applied to the rotation angles.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.global_topology: str = global_topology
        self.s: float = s

        # Construct a fixed projection matrix F of shape (n_qubits, total_features).
        # Here we simulate F based on PCA explained variance by creating a linearly decreasing
        # weight vector from 1.0 to 0.1 for the 80 features, and replicating it for each qubit.
        weight_vector = np.linspace(1.0, 0.1, self.total_features)
        self.F: np.ndarray = np.tile(weight_vector, (self.n_qubits, 1))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The 80-dimensional input vector x is first used to compute weighted rotation angles
        via a fixed linear projection. Each qubit is initialized with a Hadamard gate to
        create a superposition state. Then, sequential R_z and R_y rotations are applied with
        the computed angles. Finally, a global entanglement layer using Controlled-Z gates is
        applied according to the selected topology.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Initialize all qubits into an equal superposition using Hadamard gates.
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # For each qubit, compute the rotation angle via the fixed linear projection and apply rotations.
        for j in range(self.n_qubits):
            # Compute the weighted sum of the input features for qubit j
            angle: float = self.s * np.dot(self.F[j], x)
            
            # Apply sequential R_z and R_y rotations on qubit j with the computed angle
            qml.RZ(phi=angle, wires=[j])
            qml.RY(phi=angle, wires=[j])

        # Global entanglement layer using Controlled-Z gates
        if self.global_topology == "ring":
            # Ring topology: connect qubit 0->1, 1->2, ..., (n-2)->(n-1), and (n-1)->0
            for i in range(self.n_qubits - 1):
                qml.CZ(wires=[i, i + 1])
            qml.CZ(wires=[self.n_qubits - 1, 0])
        elif self.global_topology == "heavyhex":
            # Heavy-hex topology: use a predefined connectivity pattern
            # Here, we simulate a heavy-hex structure by forming two rings (qubits 0-4 and qubits 5-9)
            # and adding an interconnection between the rings.
            heavyhex_edges = [
                (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),  # First ring
                (5, 6), (6, 7), (7, 8), (8, 9), (9, 5),  # Second ring
                (0, 5)  # Inter-ring connection
            ]
            for edge in heavyhex_edges:
                qml.CZ(wires=[edge[0], edge[1]])
        else:
            # If an unknown topology is specified, do not apply global entanglement.
            pass
