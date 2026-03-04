import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Selective CPHASE Augmented Reversed Cyclic Map feature map.
    
    This design partitions the 80 normalized features into eight distinct groups. Each group is mapped onto a layer
    of a 10-qubit circuit. In each layer, every qubit is sequentially rotated using an R_Z gate followed by an R_X gate,
    with the rotation angle computed as π multiplied by the corresponding feature value. After these rotations, a uniform
    reversed cyclic entanglement is applied by connecting each qubit to its immediate predecessor via a CNOT gate.
    Additionally, to capture higher-order feature interactions, a fixed CPHASE gate (implemented via a ControlledPhaseShift)
    between qubits 0 and 5 is introduced selectively in layers 3 and 7 (using one-indexing).
    """

    def __init__(self, n_qubits: int = 10, rotation_multiplier: float = np.pi, cphase_angle: float = np.pi/4) -> None:
        """Initialize the Selective CPHASE Augmented Reversed Cyclic Map feature map.
        
        Args:
            n_qubits (int): Number of qubits in the circuit. For an 80-dimensional input partitioned into 8 layers, this should be 10.
            rotation_multiplier (float): Multiplier to scale the rotation angles. Defaults to π.
            cphase_angle (float): Fixed phase shift for the selective CPHASE gate. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_multiplier: float = rotation_multiplier
        self.cphase_angle: float = cphase_angle
        self.n_layers: int = 8  # 80 features are divided into 8 groups of 10 features each

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Selective CPHASE Augmented Reversed Cyclic Map.
        
        For each of the 8 layers:
          1. Each qubit in the layer is rotated by an R_Z gate followed by an R_X gate with angle = π * feature_value.
          2. A reversed cyclic entanglement is applied using CNOT gates: Each qubit j acts as control and its predecessor
             ((j-1) mod n_qubits) acts as target.
          3. In layers 3 and 7 (using one-indexing), a fixed CPHASE gate is added between qubits 0 and 5.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features: int = self.n_layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have {total_features} features, got {x.shape[0]}")

        for layer in range(self.n_layers):
            # Apply single-qubit rotations for the current layer
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                angle: float = self.rotation_multiplier * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Apply reversed cyclic entanglement: each qubit j controls a CNOT targeting qubit (j-1) mod n_qubits
            for j in range(self.n_qubits):
                target: int = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # For layers 3 and 7 (using one-indexing), add the fixed CPHASE gate between qubits 0 and 5
            if (layer + 1) in {3, 7}:
                qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[0, 5])
