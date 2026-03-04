import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class NextNearestNeighborEnhancedCyclicFeatureMap(BaseFeatureMap):
    """
    Next-Nearest Neighbor Enhanced Cyclic Feature Map

    This feature map encodes an 80-dimensional, PCA-reduced and normalized input into a quantum circuit.
    The input features are assumed to be pre-sorted by offline PCA ranking (from high to low variance).
    The features are assigned cyclically on the available qubits using a modulo operation. Each qubit
    encodes its assigned features via a fixed repeating sequence of rotation gates: RZ, RX, and RY, with
    rotation angles given by θ = π * x. After the local encoding, the circuit applies a two-tier entanglement
    scheme:
      1. A ring entanglement using nearest-neighbor CNOT gates.
      2. A next-nearest-neighbor entanglement that connects each qubit with the qubit two positions ahead.

    Note: While error mitigation strategies such as Bit Flip Tolerance (BFT) may be applied in the broader
    kernel evaluation process to alleviate hardware noise, they are not implemented within this feature map.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = np.pi) -> None:
        """
        Initialize the Next-Nearest Neighbor Enhanced Cyclic Feature Map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit.
            rotation_scale (float, optional): Scale factor for rotation angles. Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Next-Nearest Neighbor Enhanced Cyclic Feature Map.

        The 80-dimensional input x (assumed to be PCA-reduced, normalized, and sorted by variance)
        is distributed cyclically across the qubits. Each qubit applies a series of rotation gates in the
        fixed order: RZ, RX, and RY, where the rotation angle for each gate is given by π multiplied
        by the corresponding feature value.

        After the local single-qubit rotations, two layers of entanglement are applied:
          1. Ring entanglement: A nearest-neighbor CNOT gate is applied from each qubit to its successor
             (with modulo wrap-around).
          2. Next-nearest-neighbor entanglement: A CNOT gate is applied from each qubit to the qubit two
             positions ahead (with modulo wrap-around) to capture longer-range correlations.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        num_features: int = x.shape[0]  # Expected to be 80

        # ---------------------------------------------------------------------
        # 1. Single-Qubit Feature Encoding
        # ---------------------------------------------------------------------
        # Distribute the 80 features across the qubits cyclically (modulo assignment).
        # For each feature assigned to a qubit, apply a rotation gate from the sequence: RZ, RX, RY.
        for qubit in range(self.n_qubits):
            # Get indices of features assigned to this qubit using modulo operation
            feature_indices = [i for i in range(num_features) if (i % self.n_qubits) == qubit]
            
            # Apply rotations in fixed order: RZ, RX, RY, repeating
            for j, feature_index in enumerate(feature_indices):
                theta = self.rotation_scale * x[feature_index]  # Rotation angle = π * x
                if j % 3 == 0:
                    qml.RZ(phi=theta, wires=[qubit])
                elif j % 3 == 1:
                    qml.RX(phi=theta, wires=[qubit])
                elif j % 3 == 2:
                    qml.RY(phi=theta, wires=[qubit])

        # ---------------------------------------------------------------------
        # 2. Nearest-Neighbor (Ring) Entanglement
        # ---------------------------------------------------------------------
        # Create a ring of CNOT gates connecting each qubit to its immediate neighbor.
        for qubit in range(self.n_qubits):
            target_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target_qubit])

        # ---------------------------------------------------------------------
        # 3. Next-Nearest-Neighbor Entanglement
        # ---------------------------------------------------------------------
        # Connect each qubit with the qubit two positions ahead to capture longer-range correlations.
        for qubit in range(self.n_qubits):
            target_qubit = (qubit + 2) % self.n_qubits
            qml.CNOT(wires=[qubit, target_qubit])
