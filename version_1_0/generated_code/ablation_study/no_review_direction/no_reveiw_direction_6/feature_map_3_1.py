import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SelectiveAlternatingWithOffsetEntanglement(BaseFeatureMap):
    """Selective Alternating with Offset Entanglement feature map.

    This feature map encodes an 80-dimensional input into a quantum state by partitioning
    the data into 8 layers via a round-robin permutation. In each layer l (l = 0,...,7),
    qubit j encodes the feature x[8*j+l] for j = 0,...,9. For even layers (l even), a
    R_Z(π·x) gate is applied followed by a R_X(π·x) gate on each qubit, whereas for odd
    layers the order is reversed: R_X(π·x) then R_Z(π·x). After these local rotations, a dual-stage
    entanglement sequence is applied consisting of:
      1. A circular entangler connecting each qubit j to its nearest neighbor (CNOT from j
         to (j+1) mod n_qubits).
      2. A star-pattern entangler that uses qubit 0 as a hub (CNOT from 0 to every other qubit).
      3. A fixed offset entanglement stage that connects each qubit j with qubit (j+5) mod n_qubits.

    The alternating rotation order with offset entanglement is designed to capture complementary
    correlations in the encoded data, enhancing the expressivity of the quantum kernel.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, hub: int = 0, rotation_scale: float = np.pi) -> None:
        """
        Initialize the Selective Alternating with Offset Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit.
            n_layers (int, optional): Number of layers for data encoding. Default is 8.
            hub (int, optional): The hub qubit used in the star-pattern entangler. Default is 0.
            rotation_scale (float, optional): Scale factor for rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub
        self.rotation_scale: float = rotation_scale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Selective Alternating with Offset Entanglement feature map.

        The input vector x is expected to have a dimension of n_qubits * n_layers (e.g. 80 for 10 qubits and 8 layers),
        where each qubit j in layer l encodes the feature x[8*j+l]. The encoding is performed using
        selective alternating rotations, followed by a composite entanglement scheme that comprises
        circular, star-pattern, and fixed offset entanglers.

        Args:
            x (np.ndarray): Input data vector with shape (n_qubits * n_layers,).
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match expected {expected_dim}.")
        
        # Loop over each layer
        for l in range(self.n_layers):
            # Apply selective alternating rotations for each qubit based on the layer index
            for j in range(self.n_qubits):
                index = j * self.n_layers + l  # Feature index: x[8*j + l]
                angle = self.rotation_scale * x[index]
                if l % 2 == 0:
                    # Even layer: Apply R_Z then R_X
                    qml.RZ(phi=angle, wires=[j])
                    qml.RX(phi=angle, wires=[j])
                else:
                    # Odd layer: Apply R_X then R_Z
                    qml.RX(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])
            
            # Circular entangler: Connect each qubit to its nearest neighbor in a ring
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # Star-pattern entangler: Connect the hub qubit (default: 0) to all other qubits
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])
            
            # Fixed offset entangler: Connect each qubit j with qubit (j+5) mod n_qubits
            for j in range(self.n_qubits):
                target = (j + 5) % self.n_qubits
                qml.CNOT(wires=[j, target])
