import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports (if needed) can be added below this line.


class ControlledPhaseEntangledFeatureMap(BaseFeatureMap):
    """Controlled-Phase Entangled Feature Map (Enhanced for Noise Robustness).

    This feature map divides an 80-dimensional input equally among the available qubits, so that each qubit encodes 8 features.
    Each feature is embedded using a single-qubit Rz rotation with an angle given by 2π times the feature value. 
    Following the data encoding, a circular entanglement pattern is applied via ControlledPhaseShift (CP) gates between neighboring qubits 
    (implemented in a ring topology) to establish robust phase correlations.
    Optionally, fixed non-trainable Rz rotations (applied both before and after the CP layer) serve as noise mitigation blocks to enhance
    noise robustness in NISQ hardware environments.

    Attributes:
        n_qubits (int): Number of qubits.
        apply_noise_mitigation (bool): Flag to apply additional noise mitigation rotations before and after the CP layer.
        noise_rotation_angle (float): Fixed rotation angle for noise mitigation Rz rotations (default: π/8).
        cp_phase (float): Fixed phase shift angle used in the controlled-phase (CP) gates (default: π/4).
        rotation_scaling (float): Scaling factor for the Rz rotations encoding the features (set to 2π).
    """

    def __init__(self, n_qubits: int = 10, apply_noise_mitigation: bool = True, noise_rotation_angle: float = np.pi/8, cp_phase: float = np.pi/4) -> None:
        """Initialize the Controlled-Phase Entangled Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            apply_noise_mitigation (bool, optional): Whether to apply fixed noise mitigation rotations. Defaults to True.
            noise_rotation_angle (float, optional): Fixed Rz rotation angle for error mitigation. Defaults to π/8.
            cp_phase (float, optional): Fixed phase shift for the controlled-phase gates. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.apply_noise_mitigation = apply_noise_mitigation
        self.noise_rotation_angle = noise_rotation_angle
        self.cp_phase = cp_phase
        self.rotation_scaling = 2 * np.pi  # Each feature is scaled by 2π in the Rz rotation

    def feature_map(self, x: np.ndarray) -> None:
        """Create the Controlled-Phase Entangled Feature Map.

        The input x is an 80-dimensional NumPy array (from PCA-reduced MNIST data).
        It is partitioned into groups of 8 features per qubit. For each qubit, 8 successive Rz rotations are applied
        with angles equal to 2π times the corresponding input feature. Optionally, fixed Rz rotations are applied
        before and after a circular entanglement layer (implemented via ControlledPhaseShift gates in a ring topology)
        to enhance noise resilience.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")

        # Data encoding layer: apply Rz rotations for each of the 8 features per qubit
        for q in range(self.n_qubits):
            offset = q * 8
            for i in range(8):
                angle = self.rotation_scaling * x[offset + i]
                qml.RZ(phi=angle, wires=[q])

        # Optional pre-entanglement noise mitigation rotation
        if self.apply_noise_mitigation:
            for q in range(self.n_qubits):
                qml.RZ(phi=self.noise_rotation_angle, wires=[q])

        # Circular entanglement layer: apply ControlledPhaseShift gates in a ring topology
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])

        # Optional post-entanglement noise mitigation rotation
        if self.apply_noise_mitigation:
            for q in range(self.n_qubits):
                qml.RZ(phi=self.noise_rotation_angle, wires=[q])
