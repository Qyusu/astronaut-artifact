import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform Reuploading Feature Map with Final Global All-to-All Entanglement.

    This feature map splits the 80-dimensional input into eight segments. Each segment is used to encode
    the data into a 10-qubit quantum circuit using reuploading layers. In each layer, every qubit is
    rotated with an RY gate with an angle π*x, where x is the corresponding input feature. A chain of
    CNOT gates is applied after each encoding stage to entangle adjacent qubits. Finally, a global entanglement
    layer is applied with CZ gates connecting every pair of qubits to integrate local and long-range
    feature interactions.

    The circuit is defined as:

        |Φ(x)⟩ = U_global ∏_(j=1)^8 [ (∏_(i=1)^9 CNOT(i,i+1)) ∏_(k=1)^10 RY(π * x_(10(j-1)+k)) ] |0⟩^(⊗10)

    where U_global = ∏_(i<j) CZ(i,j).
    """

    def __init__(self, n_qubits: int, ry_scale: float = np.pi, n_layers: int = 8) -> None:
        """Initialize the Uniform Reuploading Feature Map with Final Global All-to-All Entanglement.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, this should be 10.
            ry_scale (float, optional): Scaling factor for the RY rotations. Default is π.
            n_layers (int, optional): Number of reuploading layers. Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.ry_scale: float = ry_scale
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the Uniform Reuploading Feature Map with Final Global All-to-All Entanglement circuit.

        The feature map divides the input vector into n_layers segments, each of size n_qubits. For each layer:
          1. Apply RY rotations on each qubit with an angle = ry_scale * x_feature.
          2. Apply a chain entanglement of CNOT gates connecting qubits 0 to n_qubits-1.
        After completing all layers, a final global entanglement using CZ gates is applied between every pair of qubits.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits * n_layers,).
                           For a 10-qubit system and 8 layers, x should have length 80.
        """
        expected_features: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length ({x.shape[0]}) must be equal to n_qubits * n_layers ({expected_features}).")

        # Process each reuploading layer
        for layer in range(self.n_layers):
            # Apply RY rotations for each qubit using the corresponding segment of the input
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                angle: float = self.ry_scale * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])

            # Apply chain entanglement with CNOT gates: from qubit 0 -> 1, 1 -> 2, ..., (n_qubits-2) -> (n_qubits-1)
            for ctrl in range(self.n_qubits - 1):
                qml.CNOT(wires=[ctrl, ctrl + 1])

        # Final Global Entanglement Layer: Apply CZ between every pair of distinct qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
