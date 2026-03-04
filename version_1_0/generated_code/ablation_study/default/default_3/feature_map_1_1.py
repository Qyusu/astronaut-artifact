import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map class based on the Layered Ring-Entangled Rotation Map design.

    This feature map divides the 80-dimensional PCA-reduced MNIST data into segments, with each segment
    assigned to a qubit. For every qubit, a sequential series of rotations is applied: an RY gate with an angle
    equal to π times the feature value followed by an RZ gate with an angle equal to (π/2) times the feature value.
    This series is applied for each feature in the segment. After encoding features on all qubits, a ring
    entanglement layer is applied using controlled-Z (CZ) gates connecting neighboring qubits in a cyclic manner.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 1) -> None:
        """Initialize the Seed feature map class.

        Args:
            n_qubits (int): Number of qubits. Default is 10, suitable for the 10-qubit simulator.
            n_layers (int): Number of encoding layers. Default is 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        
        # Define scaling factors for rotation angles
        self.ry_scale: float = np.pi
        self.rz_scale: float = np.pi / 2

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Layered Ring-Entangled Rotation Map feature map.

        The 80-dimensional input data is divided into equal segments assigned to each qubit. For each feature
        in a segment, the circuit applies an RY rotation (angle = π * feature_value) followed by an RZ rotation
        (angle = (π/2) * feature_value). After processing all qubits, a ring entanglement layer is applied using
        controlled-Z gates connecting each qubit with its neighbor in a cyclic manner.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Compute the length of the segment for each qubit
        num_features: int = x.shape[0]
        segment_length: int = num_features // self.n_qubits

        # Iterate over each layer of the feature map
        for layer in range(self.n_layers):
            # Apply rotations for each qubit using its corresponding segment of features
            for qubit in range(self.n_qubits):
                start_idx: int = qubit * segment_length
                end_idx: int = start_idx + segment_length
                segment: np.ndarray = x[start_idx:end_idx]
                
                # For each feature in the segment, apply a sequential RY followed by RZ rotation
                for feature_value in segment:
                    qml.RY(phi=self.ry_scale * float(feature_value), wires=[qubit])
                    qml.RZ(phi=self.rz_scale * float(feature_value), wires=[qubit])

            # Apply a ring entanglement layer using controlled-Z (CZ) gates in a cyclic manner
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
