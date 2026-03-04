import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BalancedCyclicRingFeatureMap(BaseFeatureMap):
    """
    Balanced Cyclic Ring Feature Map

    This feature map takes an 80-dimensional input in its inherent sequential order (normalized between 0 and 1)
    and encodes it into a quantum circuit. Features are assigned to qubits in a cyclic manner ensuring a balanced
    distribution among qubits. For each qubit, the features are encoded using a fixed cyclic sequence of rotations:
    RZ, RX, and RY. The rotation angle for each feature is given by θ = π * x (optionally calibrated).
    Following the single-qubit rotations, a ring of nearest-neighbor CNOT gates is applied to establish local
    entanglement between adjacent qubits.
    
    Note:
      - Qubits are assumed to be labelled 0 to (n_qubits - 1).
      - A non-trainable calibration factor is provided to allow device-specific adjustments to rotation angles.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = np.pi, calibration_factor: float = 1.0) -> None:
        """
        Initialize the Balanced Cyclic Ring Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit.
            rotation_scale (float, optional): Scale factor for the rotation angle (default is π).
            calibration_factor (float, optional): A constant calibration factor for the rotation angles (default is 1.0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.calibration_factor: float = calibration_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Balanced Cyclic Ring Feature Map.

        The 80-dimensional input x (normalized in [0, 1]) is encoded sequentially onto the quantum circuit.
        Each feature index i (with i starting from 0) is assigned to qubit (i mod n_qubits).
        For each qubit, the position (p) of the feature is given by p = floor(i/n_qubits) + 1 (1-indexed).
        The rotation to be applied is selected in the following cyclic order based on p mod 3:
          - RZ if p mod 3 == 1
          - RX if p mod 3 == 2
          - RY if p mod 3 == 0
        The rotation angle is computed as theta = rotation_scale * calibration_factor * x[i].

        After encoding, a ring entanglement is applied through nearest-neighbor CNOT gates connecting each qubit to its
        successive neighbor (with wrap-around).

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        num_features: int = x.shape[0]  # Expected to be 80

        # ---------------------------------------------------------------------
        # 1. Single-Qubit Feature Encoding
        # ---------------------------------------------------------------------
        # Each feature is encoded in cyclic order on the qubits.
        for feature_index in range(num_features):
            qubit: int = feature_index % self.n_qubits
            position: int = (feature_index // self.n_qubits) + 1  # 1-indexed position on the qubit
            theta: float = self.rotation_scale * self.calibration_factor * x[feature_index]

            # Choose rotation based on the position modulo 3
            if position % 3 == 1:
                qml.RZ(phi=theta, wires=[qubit])
            elif position % 3 == 2:
                qml.RX(phi=theta, wires=[qubit])
            elif position % 3 == 0:
                qml.RY(phi=theta, wires=[qubit])

        # ---------------------------------------------------------------------
        # 2. Nearest-Neighbor (Ring) Entanglement
        # ---------------------------------------------------------------------
        # Connect each qubit to its next neighbor in a ring structure using CNOT gates
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
