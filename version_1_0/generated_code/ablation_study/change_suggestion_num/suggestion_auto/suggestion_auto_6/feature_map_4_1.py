import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Enhanced Reversed Cyclic with Occasional CPHASE Map feature map.

    This feature map divides an 80-dimensional PCA-reduced input into 8 non-overlapping groups
    (layers) of 10 features each, each group corresponding to one layer of a 10-qubit circuit.
    In each layer, the encoding is done as follows:
      - For each qubit, when the layer is not 4 or 8 (1-indexed):
          Apply a R_Z rotation followed by a R_X rotation with angle = π * feature_value.
      - For layers 4 and 8 (1-indexed):
          Apply a R_Z rotation, then an additional R_Y rotation, and finally a R_X rotation
          with angle = π * feature_value.

    After the rotations, an entanglement pattern is applied using a reversed cyclic connectivity:
      - In all layers, apply a CNOT gate from each qubit j to qubit ((j-1) mod 10).
      - In even-numbered layers (i.e., layers 2, 4, 6, and 8), the reversed cyclic entanglement
        is enhanced by additionally applying a fixed Controlled Phase Shift (CPHASE) gate between
        qubit 0 and qubit 5. Optionally, a second CPHASE gate between qubit 2 and qubit 7 can be
        applied to probe higher-order correlations.

    All operations are fixed and non-trainable, ensuring a linear mapping from classical
    features to the quantum state.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, rotation_multiplier: float = np.pi,
                 cphase_angle: float = np.pi/2, use_optional_cphase: bool = True) -> None:
        """Initialize the Enhanced Reversed Cyclic with Occasional CPHASE Map feature map.

        Args:
            n_qubits (int): Number of qubits. Although the design is general,
                            the generated circuit will be executed on a 10-qubit simulator.
            n_layers (int, optional): Number of layers (groups) in the circuit. Defaults to 8.
            rotation_multiplier (float, optional): Multiplier for the rotation angles, such that
                                                   angle = rotation_multiplier * feature_value. Defaults to np.pi.
            cphase_angle (float, optional): Fixed phase angle for the Controlled Phase Shift (CPHASE) gate in even layers. Defaults to np.pi/2.
            use_optional_cphase (bool, optional): Whether to apply an optional additional CPHASE gate
                                                  between qubit 2 and qubit 7 in even layers. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.rotation_multiplier: float = rotation_multiplier
        self.cphase_angle: float = cphase_angle
        self.use_optional_cphase: bool = use_optional_cphase

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Enhanced Reversed Cyclic with Occasional CPHASE Map.

        The 80-dimensional input is split into 8 layers (each with 10 features).
        For each layer (1-indexed):
          - For every qubit j, apply rotations based on the corresponding feature:
              * If the layer is 4 or 8: apply R_Z, then R_Y, then R_X with angle = π * feature_value.
              * Otherwise: apply R_Z followed by R_X with angle = π * feature_value.
          - Entanglement is then introduced using a reversed cyclic pattern, i.e., for each qubit j,
            a CNOT gate is applied from qubit j to qubit ((j-1) mod 10).
          - Additionally, if the layer number is even (2, 4, 6, 8), enhance the reversed cyclic entanglement
            by applying a fixed CPHASE gate between qubit 0 and qubit 5. Optionally, if enabled,
            apply a second CPHASE gate between qubit 2 and qubit 7.

        Args:
            x (np.ndarray): Input data array with shape (80,), with values normalized to [0, 1].
        """
        
        # Verify the input dimension
        if x.shape[0] != 80:
            raise ValueError("Input x must have 80 features.")
        
        # Process each layer
        for l in range(self.n_layers):
            layer_number = l + 1  # Convert to 1-indexed layer number
            start = 10 * l
            end = 10 * (l + 1)
            block = x[start:end]

            # Apply rotations for each qubit based on the feature value
            for j in range(self.n_qubits):
                angle = self.rotation_multiplier * block[j]
                # For layers 4 and 8, insert an extra R_Y gate between R_Z and R_X
                if layer_number in [4, 8]:
                    qml.RZ(phi=angle, wires=j)
                    qml.RY(phi=angle, wires=j)
                    qml.RX(phi=angle, wires=j)
                else:
                    qml.RZ(phi=angle, wires=j)
                    qml.RX(phi=angle, wires=j)
            
            # Apply reversed cyclic entanglement: each qubit j is entangled with qubit ((j-1) mod n_qubits)
            for j in range(self.n_qubits):
                target = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # Enhance entanglement in even-numbered layers
            if layer_number % 2 == 0:
                # Fixed CPHASE gate between qubit 0 and qubit 5
                qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[0, 5])
                # Optionally apply a second CPHASE gate between qubit 2 and qubit 7
                if self.use_optional_cphase:
                    qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[2, 7])
