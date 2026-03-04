import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Non-overlapping Two-Rotation Cyclic Entanglement Map feature map.

    This feature map divides the 80-dimensional input into eight equal segments (layers).
    For each layer of the 10-qubit circuit:
      - Each qubit receives a corresponding feature from a segment and
        undergoes two rotations: an R_Z rotation followed by an R_X rotation,
        with the rotation angle determined as π multiplied by the feature value.
      - A cyclic entanglement layer is applied where each qubit q_j is entangled
        with its immediate neighbor q_(j+1 mod 10), forming a closed loop.
      - Optionally, a second reversed cyclic entanglement layer can be applied
        (where each qubit q_j is entangled with q_(j-1 mod 10)) to further spread
        quantum correlations.

    The design is deterministic and non-trainable, ensuring a linear mapping from
    classical features to the quantum state while preserving expressivity.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, rotation_multiplier: float = np.pi, 
                 apply_reversed_entanglement: bool = False) -> None:
        """Initialize the Non-overlapping Two-Rotation Cyclic Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits. The circuit is defined for a 10-qubit simulator.
            n_layers (int, optional): Number of layers (segments) in the circuit. Defaults to 8.
            rotation_multiplier (float, optional): Multiplier for rotation angles (π * feature).
                                                   Defaults to np.pi.
            apply_reversed_entanglement (bool, optional): Whether to apply the optional second
                                                          reversed entanglement layer.
                                                          Defaults to False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.rotation_multiplier: float = rotation_multiplier
        self.apply_reversed_entanglement: bool = apply_reversed_entanglement

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Non-overlapping Two-Rotation Cyclic Entanglement Map.

        The 80-dimensional input is split into eight layers (segments) of 10 features each.
        In each layer:
          - For each qubit, apply an R_Z rotation and an R_X rotation with angles given by
            rotation_multiplier * feature_value.
          - Apply a cyclic entanglement pattern by connecting each qubit to its immediate neighbor
            (q_j to q_(j+1 mod 10)).
          - Optionally, apply a reversed cyclic entanglement pattern (q_j to q_(j-1 mod 10)).

        Args:
            x (np.ndarray): Input data array with shape (80,), with values normalized to [0, 1].
        """
        
        # Verify that input has 80 features
        if x.shape[0] != 80:
            raise ValueError("Input x must have 80 features.")
        
        # Process each layer
        for l in range(self.n_layers):
            # Define the block of 10 features for the current layer
            start = 10 * l
            end = 10 * (l + 1)
            block = x[start:end]
            
            # Apply rotations (first R_Z then R_X) for each qubit using corresponding feature
            for j in range(self.n_qubits):
                angle = self.rotation_multiplier * block[j]
                qml.RZ(phi=angle, wires=j)
                qml.RX(phi=angle, wires=j)
            
            # Primary cyclic entanglement: each qubit entangled with its neighbor (closed loop)
            for j in range(self.n_qubits):
                next_qubit = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_qubit])
            
            # Optional reversed cyclic entanglement: each qubit entangled with previous qubit
            if self.apply_reversed_entanglement:
                for j in range(self.n_qubits):
                    prev_qubit = (j - 1) % self.n_qubits
                    qml.CNOT(wires=[j, prev_qubit])
