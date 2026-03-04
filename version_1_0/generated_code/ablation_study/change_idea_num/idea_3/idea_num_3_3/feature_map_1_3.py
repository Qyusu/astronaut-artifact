import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class LayeredEntangledPhaseEncodingFeatureMap(BaseFeatureMap):
    """Layered Entangled Phase Encoding feature map.

    This feature map encodes an 80-dimensional classical input into a quantum state using a structured multi-stage process:
      1. U_layer1: A first layer of local R_Z rotations on each qubit, where the rotation angle is determined by a fixed linear
         combination of the input vector via matrix W1.
      2. U_ent: A fractal entanglement layer that applies controlled-Z (CZ) gates in a hierarchical pattern to interlace local
         phase information and capture inter-feature correlations.
      3. U_layer2: A second layer of local R_Z rotations on each qubit, with angles determined by a different fixed linear
         combination through matrix W2.

    The final state is given by:
        |Φ(x)⟩ = U_layer2 · U_ent · U_layer1 |0⟩^(⊗n),
    where for each qubit i:
        U_layer1 applies R_Z((W1)_i · x) and U_layer2 applies R_Z((W2)_i · x).

    Attributes:
        n_qubits (int): Number of qubits in the circuit (default 10).
        W1 (np.ndarray): Fixed matrix of shape (n_qubits, 80) for the first layer R_Z rotations.
        W2 (np.ndarray): Fixed matrix of shape (n_qubits, 80) for the second layer R_Z rotations.
    """

    def __init__(self, n_qubits: int = 10, W1: np.ndarray = None, W2: np.ndarray = None) -> None:
        """Initialize the Layered Entangled Phase Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            W1 (np.ndarray): A fixed matrix of shape (n_qubits, 80) for computing the angles in the first R_Z layer.
                             If None, a default matrix is created with each row being linearly spaced between i and i+1.
            W2 (np.ndarray): A fixed matrix of shape (n_qubits, 80) for computing the angles in the second R_Z layer.
                             If None, a default matrix is created with each row being linearly spaced between i+1 and i+2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Initialize default matrices W1 and W2 if they are not provided.
        if W1 is None:
            # Each row i is a linearly spaced vector from i to i+1 with 80 elements
            self.W1 = np.array([np.linspace(i, i + 1, 80) for i in range(self.n_qubits)])
        else:
            self.W1 = W1

        if W2 is None:
            # Each row i is a linearly spaced vector from i+1 to i+2 with 80 elements
            self.W2 = np.array([np.linspace(i + 1, i + 2, 80) for i in range(self.n_qubits)])
        else:
            self.W2 = W2

        # Validate the shape of W1 and W2
        expected_shape = (self.n_qubits, 80)
        if self.W1.shape != expected_shape:
            raise ValueError(f"W1 must have shape {expected_shape}, but got {self.W1.shape}")
        if self.W2.shape != expected_shape:
            raise ValueError(f"W2 must have shape {expected_shape}, but got {self.W2.shape}")

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Layered Entangled Phase Encoding feature map.

        The circuit is built in three stages:
          1. U_layer1: Apply local R_Z rotations on each qubit with angles determined by the dot product of the corresponding
             row of W1 and the input vector x.
          2. U_ent: Apply a fractal entanglement layer using a hierarchical pattern of CZ gates. This is implemented by
             applying CZ gates with different connectivity offsets to simulate a modular, fractal structure.
          3. U_layer2: Apply a second round of local R_Z rotations with angles determined by the dot product of the corresponding
             row of W2 and the input vector x.

        Args:
            x (np.ndarray): Input data sample, expected to be of length 80.
        """
        # Validate input length
        if x.shape[0] != 80:
            raise ValueError(f"Input sample must be of length 80, but got {x.shape[0]}")

        # Stage 1: U_layer1 - local R_Z rotations using W1
        for i in range(self.n_qubits):
            angle1: float = float(np.dot(self.W1[i], x))
            qml.RZ(phi=angle1, wires=[i])

        # Stage 2: U_ent - Fractal entanglement layer using controlled-Z gates arranged hierarchically
        # Here, we simulate a fractal connectivity by applying CZ gates with varying offsets
        offsets = [1, 2, 4]  # Offsets represent different hierarchical connectivity levels
        for offset in offsets:
            for i in range(self.n_qubits):
                target = (i + offset) % self.n_qubits
                qml.CZ(wires=[i, target])

        # Stage 3: U_layer2 - second local R_Z rotations using W2
        for i in range(self.n_qubits):
            angle2: float = float(np.dot(self.W2[i], x))
            qml.RZ(phi=angle2, wires=[i])
