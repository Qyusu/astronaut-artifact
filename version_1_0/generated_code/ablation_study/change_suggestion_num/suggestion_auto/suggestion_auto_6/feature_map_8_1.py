import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform Reversed Cyclic Map with Secondary Next-Nearest Entanglement feature map.

    This feature map partitions an 80-dimensional normalized input into 8 non-overlapping blocks, each feeding a dedicated
    layer on a 10-qubit quantum circuit. In each layer, every qubit is rotated by an R_Z gate followed by an R_X gate,
    with the rotation angle set to π times the corresponding feature value. After the rotations, a uniform reversed cyclic
    entanglement is applied by performing a CNOT gate from each qubit to its immediate predecessor (using modulo 10
    indexing). Additionally, a secondary next-nearest neighbor entanglement sub-layer is inserted, connecting each qubit
    to the qubit located two positions before (i.e., (j-2) mod 10). This dual entanglement structure enhances the expressivity
    of the quantum kernel while maintaining a linear, non-trainable encoding of the classical data.
    """

    def __init__(self, n_qubits: int = 10, rotation_multiplier: float = np.pi) -> None:
        """Initialize the Uniform Reversed Cyclic Map with Secondary Next-Nearest Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. For an 80-dimensional input partitioned into 8 layers, 
                            this should be set to 10.
            rotation_multiplier (float): Multiplier for rotation angles. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_multiplier: float = rotation_multiplier
        self.n_primary_layers: int = 8  # There are 8 layers, each encoding 10 features (8*10 = 80 features total).

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Reversed Cyclic Map with Secondary Next-Nearest Entanglement.

        The input x is an 80-dimensional vector with values normalized in [0, 1]. The circuit is organized into 8 layers. 
        In each layer:
          1. For every qubit, an R_Z rotation followed by an R_X rotation is applied, with rotation angles defined as:
             angle = π * feature_value, where the feature is drawn from the current block of 10 features.
          2. A reversed cyclic entanglement is applied using CNOT gates where each qubit j controls a CNOT targeting
             qubit (j-1) mod n_qubits.
          3. A secondary next-nearest neighbor entanglement is applied via CNOT gates connecting each qubit j to qubit
             (j-2) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features: int = self.n_primary_layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have {total_features} features, got {x.shape[0]}")

        for layer in range(self.n_primary_layers):
            # Apply rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                angle: float = self.rotation_multiplier * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Apply uniform reversed cyclic entanglement: each qubit j entangles to (j-1) mod n_qubits
            for j in range(self.n_qubits):
                target: int = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # Apply secondary next-nearest neighbor entanglement: each qubit j entangles to (j-2) mod n_qubits
            for j in range(self.n_qubits):
                target_nn: int = (j - 2) % self.n_qubits
                qml.CNOT(wires=[j, target_nn])
