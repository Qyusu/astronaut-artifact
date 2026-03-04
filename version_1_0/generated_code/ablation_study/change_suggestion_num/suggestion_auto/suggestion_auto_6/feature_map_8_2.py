import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Baseline Uniform Reversed Cyclic Map feature map.
    
    In this design, the 80 normalized features are divided into eight non-overlapping groups, each feeding its own layer
    on a 10-qubit quantum circuit. In each layer, every qubit is rotated by an R_Z gate followed by an R_X gate with
    rotation angles computed as π times the corresponding feature value. After the rotations, a uniform reversed cyclic
    entanglement is implemented by applying a CNOT gate from each qubit to its immediate predecessor (using modulo 10
    indexing), promoting coherent inter-qubit correlations in a minimalistic, linear encoding of the input data.
    """

    def __init__(self, n_qubits: int = 10, rotation_multiplier: float = np.pi) -> None:
        """Initialize the Baseline Uniform Reversed Cyclic Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. For an 80-dimensional input partitioned into 8 layers, this should be 10.
            rotation_multiplier (float): Multiplier to scale the rotation angles. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_multiplier: float = rotation_multiplier
        self.n_layers: int = 8  # There are 8 layers, one for each non-overlapping group of 10 features (8*10 = 80).

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Baseline Uniform Reversed Cyclic Map.
        
        The input x is expected to be an 80-dimensional vector with values in [0,1]. The circuit is organized into 8 layers.
        For each layer:
          1. Each qubit is rotated by an R_Z gate followed by an R_X gate, with the rotation angle given by π * feature_value.
          2. A reversed cyclic entanglement is applied using CNOT gates where each qubit j controls a CNOT targeting qubit (j-1) mod n_qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features: int = self.n_layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have {total_features} features, got {x.shape[0]}")

        for layer in range(self.n_layers):
            # Apply fixed single-qubit rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                angle: float = self.rotation_multiplier * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Apply reversed cyclic entanglement: for each qubit j, apply CNOT with target (j-1) mod n_qubits
            for j in range(self.n_qubits):
                target: int = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
