import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class HybridOverlapLongRangeEntanglementFeatureMap(BaseFeatureMap):
    """Hybrid Overlap with Long-Range Entanglement Feature Map.

    This feature map encodes an 80-dimensional input through 8 reuploading layers.
    In each layer, every qubit is rotated using an overlapping feature embedding:
      - For qubit i in layer l, the feature used is determined by index = ((i + shift*(l)) mod 80).
      - A Ry rotation with angle π*x and an Rz rotation with angle (π/2)*x are applied.
    Afterwards, a hybrid entanglement is performed using a nearest‐neighbor CNOT chain
    and additional CNOT gates connecting qubits shift positions apart (long‐range entanglement).

    The overall circuit applies the following operations per layer (with l from 1 to layers):
      for each qubit i=1,...,n_qubits:
         Ry(π * x[((i-1 + shift*(l-1)) mod 80)])
         Rz((π/2) * x[((i-1 + shift*(l-1)) mod 80)])
      Then, apply the chain entanglement:
         CNOT(0,1), CNOT(1,2), ..., CNOT(n_qubits-2, n_qubits-1)
      And the long-range entanglement (for i from 0 to shift-1):
         CNOT(i, i+shift)

    Note: The circuit is designed to run on a 10-qubit simulator (with shift=5).
    """
    def __init__(self, n_qubits: int, layers: int = 8, shift: int = 5) -> None:
        """Initialize the Hybrid Overlap with Long-Range Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            layers (int, optional): Number of reuploading layers. Defaults to 8.
            shift (int, optional): The fixed shift value used both for feature reuploading and long-range connections. Defaults to 5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.shift: int = shift

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Hybrid Overlap with Long-Range Entanglement feature map.

        The input is an 80-dimensional feature vector obtained via PCA from MNIST data.
        Each layer reuploads the data into the circuit with overlapping feature indices and
        then applies entanglement operations.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Iterate over each reuploading layer
        for layer in range(self.layers):
            # Apply data-encoding rotations on each qubit
            for qubit in range(self.n_qubits):
                # Compute the feature index using an overlapping strategy
                # Conversion: use 0-indexed so that for layer=0, qubit=0 -> index = (0 + 0) mod 80 = 0
                feature_index = (qubit + self.shift * layer) % 80

                # Define rotation angles based on the selected feature
                ry_angle = np.pi * x[feature_index]
                rz_angle = (np.pi / 2) * x[feature_index]

                # Apply the rotations in the order: Ry then Rz
                qml.RY(phi=ry_angle, wires=[qubit])
                qml.RZ(phi=rz_angle, wires=[qubit])

            # Apply the primary nearest-neighbor entanglement (CNOT chain)
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

            # Apply additional long-range entanglement.
            # For a 10-qubit system with shift=5, we connect qubits 0->5, 1->6, ..., 4->9.
            for qubit in range(self.shift):
                target = qubit + self.shift
                qml.CNOT(wires=[qubit, target])
