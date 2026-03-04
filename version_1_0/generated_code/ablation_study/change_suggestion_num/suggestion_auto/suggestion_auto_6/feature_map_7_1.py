import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Alternating Cyclic Entanglement Hybrid Map feature map.

    This feature map strictly divides an 80-dimensional input into eight non-overlapping blocks
    of 10 features each, ensuring each feature is uniquely represented.
    For each block, a dedicated layer on a 10-qubit circuit is constructed. In each layer,
    every qubit undergoes two sequential rotations: first an R_Z gate and then an R_X gate,
    with each rotation angle computed as π multiplied by the corresponding feature value.
    The entanglement structure alternates between layers:
      - In odd-numbered layers (1st, 3rd, 5th, ...), a reversed cyclic entanglement is applied,
        connecting qubit j to qubit ((j-1) mod 10) using a CNOT gate.
      - In even-numbered layers (2nd, 4th, 6th, ...), a standard cyclic entanglement is applied,
        connecting qubit j to qubit ((j+1) mod 10) using a CNOT gate.
    This alternating pattern is designed to capture richer, higher-order correlations among features
    while maintaining a fixed, non-trainable encoding scheme suitable for integration with noise
    mitigation strategies on near-term quantum devices.
    """

    def __init__(self, n_qubits: int = 10, rotation_multiplier: float = np.pi) -> None:
        """Initialize the Alternating Cyclic Entanglement Hybrid Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. For 80 features, use 10 qubits.
            rotation_multiplier (float, optional): Multiplier for the rotation angles (typically π). Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_multiplier: float = rotation_multiplier
        self.n_layers: int = 8  # There are eight non-overlapping blocks/layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternating Cyclic Entanglement Hybrid Map feature map.

        The input x is an 80-dimensional vector (8 layers × 10 features per layer).
        Each of the 8 layers encodes 10 features onto the 10 qubits by applying an R_Z rotation
        followed by an R_X rotation per qubit with angle π * feature_value. After the rotations,
        an alternating entanglement pattern is applied:
          - For odd-numbered layers (1st, 3rd, …; corresponding to even indices in 0-indexing),
            a reversed cyclic entanglement is applied (CNOT from qubit j to qubit ((j-1) mod 10)).
          - For even-numbered layers (2nd, 4th, …; corresponding to odd indices in 0-indexing),
            a standard cyclic entanglement is applied (CNOT from qubit j to qubit ((j+1) mod 10)).

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with normalized features in [0, 1].
        """
        if x.shape[0] != self.n_qubits * self.n_layers:
            raise ValueError(f"Input x must have {self.n_qubits * self.n_layers} features, got {x.shape[0]}.")

        # Process each block/layer separately
        for l in range(self.n_layers):
            # For each qubit in this layer, assign a unique feature from the corresponding block
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + j
                angle = self.rotation_multiplier * x[feature_index]
                # Apply R_Z rotation followed by R_X rotation for the selected feature
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # Apply alternating cyclic entanglement based on the layer index
            if l % 2 == 0:
                # Odd-numbered layer (1st, 3rd, ... in human numbering): reversed cyclic entanglement
                for j in range(self.n_qubits):
                    target = (j - 1) % self.n_qubits
                    qml.CNOT(wires=[j, target])
            else:
                # Even-numbered layer (2nd, 4th, ... in human numbering): standard cyclic entanglement
                for j in range(self.n_qubits):
                    target = (j + 1) % self.n_qubits
                    qml.CNOT(wires=[j, target])
