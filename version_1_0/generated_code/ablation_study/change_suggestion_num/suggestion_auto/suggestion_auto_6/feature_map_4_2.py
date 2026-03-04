import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hybrid Overlapping Cyclic Map feature map.

    This feature map employs a sliding window strategy to encode an 80-dimensional input into 8 overlapping layers.
    Each layer encodes 10 features with a constant shift of 5 features between successive layers. This overlapping
    design reinforces the encoding of each classical feature in multiple layers, thereby enhancing robustness
    to noise and capturing subtle feature interdependencies.

    In each layer, every qubit is rotated using fixed R_Z and R_X gates with rotation angles equal to π times the
    corresponding input feature value. In the designated central layer (layer 4, 0-indexed), an additional R_Y gate
    is inserted between the R_Z and R_X rotations. This extra rotation expands the state space coverage and adds a
    controlled non-linearity without introducing trainable parameters.

    After the rotations, a reversed cyclic entanglement pattern is applied by performing CNOT gates, where each qubit
    is entangled with its immediate predecessor (using modulo arithmetic to close the loop).

    Formula:
      Φ(x) = ∏ₗ₌₀⁷ [ (⊗₍ⱼ₌₀⁹ 𝓡^(l)(x_{(5l+j) mod 80})) ⋅ U_cyc ],
    where
      𝓡^(l)(x) = { R_Z(π·x) R_X(π·x),          if l ≠ 4
                    R_Z(π·x) R_Y(π·x) R_X(π·x), if l = 4 },
    and U_cyc = ∏₍ⱼ₌₀⁹ CNOT (from qubit j to qubit ((j-1) mod 10)).
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, rotation_multiplier: float = np.pi) -> None:
        """Initialize the Hybrid Overlapping Cyclic Map feature map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of qubit count, it will be executed on a 10-qubit simulator.
            n_layers (int, optional): Number of overlapping layers. Defaults to 8.
            rotation_multiplier (float, optional): Multiplier for the rotation angles (angle = rotation_multiplier * feature_value). Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Hybrid Overlapping Cyclic Map feature map.

        The 80-dimensional input is encoded over 8 overlapping layers. For each layer l (0-indexed):
            - Each qubit j is rotated with an angle computed as rotation_multiplier * x[(5*l + j) mod 80].
            - In the central layer (l == 4), an extra R_Y rotation is applied between the R_Z and R_X rotations.
            - After the rotations, a reversed cyclic entanglement is applied by performing a CNOT
              from each qubit j to qubit ((j-1) mod n_qubits).

        Args:
            x (np.ndarray): Input data array with shape (80,), with values normalized in [0, 1].
        """
        
        if x.shape[0] != 80:
            raise ValueError("Input x must have 80 features.")

        # Loop over each overlapping layer
        for l in range(self.n_layers):
            # For each qubit j in the current layer
            for j in range(self.n_qubits):
                # Calculate the feature index using the sliding window strategy
                feature_index = (5 * l + j) % 80
                angle = self.rotation_multiplier * x[feature_index]

                # In layer 4, add an extra R_Y rotation between R_Z and R_X
                if l == 4:
                    qml.RZ(phi=angle, wires=j)
                    qml.RY(phi=angle, wires=j)
                    qml.RX(phi=angle, wires=j)
                else:
                    qml.RZ(phi=angle, wires=j)
                    qml.RX(phi=angle, wires=j)

            # Apply reversed cyclic entanglement: each qubit j controls qubit ((j-1) mod n_qubits)
            for j in range(self.n_qubits):
                target = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
