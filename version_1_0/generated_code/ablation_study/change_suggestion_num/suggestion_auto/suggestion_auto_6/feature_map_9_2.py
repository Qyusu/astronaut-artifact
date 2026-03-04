import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hybrid Scaled Feature Map with Selective CPHASE.

    This feature map partitions the 80 normalized features into eight groups of 10 features, each corresponding to a layer on a 10-qubit circuit.
    In each layer, for every qubit, a fixed two-rotation sequence is applied:
      - An R_Z rotation with angle π * s(l) * x
      - An R_X rotation with angle π * s(l) * x
    where s(l) is a layer-dependent scaling factor defined as 1.1 for layers 4 and 8 (one-indexed) and 1.0 otherwise.
    Following the rotations, a reversed cyclic entanglement is implemented by applying CNOT gates that connect each qubit to its immediate predecessor.
    In the scaled layers (layers 4 and 8), an additional fixed ControlledPhaseShift (CPHASE) gate, connecting qubit 0 to qubit 5, is applied
    to capture higher-order inter-feature correlations.
    """

    def __init__(self, n_qubits: int = 10, rotation_multiplier: float = np.pi, scaling_factor: float = 1.1, cphase_angle: float = np.pi/4) -> None:
        """Initialize the Hybrid Scaled Feature Map with Selective CPHASE.

        Args:
            n_qubits (int): Number of qubits in the circuit. For an 80-dimensional input partitioned into 8 layers, this should be 10.
            rotation_multiplier (float): Base multiplier for the rotation angles. Defaults to π.
            scaling_factor (float): Scaling factor for layers 4 and 8. Defaults to 1.1.
            cphase_angle (float): Fixed phase angle for the selective CPHASE gate. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_multiplier: float = rotation_multiplier
        self.scaling_factor: float = scaling_factor
        self.cphase_angle: float = cphase_angle
        self.n_layers: int = 8  # Define 8 layers since 80 features are divided into 8 groups of 10

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Scaled Feature Map with Selective CPHASE.

        For each of the 8 layers:
          1. For each qubit, apply an R_Z rotation followed by an R_X rotation with angle = π * s(l) * x_i,
             where s(l) = 1.1 for layers 4 and 8 and s(l) = 1 otherwise.
          2. Apply a reversed cyclic entanglement: each qubit j controls a CNOT targeting qubit (j-1) mod n_qubits.
          3. For layers 4 and 8 (using one-indexing), add an additional fixed ControlledPhaseShift gate between qubits 0 and 5.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features: int = self.n_layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have {total_features} features, got {x.shape[0]}")

        for layer in range(self.n_layers):
            # Determine the scaling for the current layer: scaled if layer index (one-indexed) is 4 or 8
            current_scaling: float = self.scaling_factor if (layer + 1) in {4, 8} else 1.0
            
            # Apply single-qubit rotations for the current layer
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                angle: float = self.rotation_multiplier * current_scaling * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Apply reversed cyclic entanglement: each qubit j controls a CNOT targeting qubit (j-1) mod n_qubits
            for j in range(self.n_qubits):
                target: int = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # In scaled layers (layers 4 and 8 in one-indexed notation), add the fixed ControlledPhaseShift gate
            if (layer + 1) in {4, 8}:
                qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[0, 5])
