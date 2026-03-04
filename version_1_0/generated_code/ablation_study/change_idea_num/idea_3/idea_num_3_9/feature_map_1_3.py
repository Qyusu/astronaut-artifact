import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports (if needed) can be added below this line.


class MultiAxisHybridFeatureMap(BaseFeatureMap):
    """Multi-Axis Hybrid Feature Map.
    
    This feature map introduces a dual-axis encoding scheme where an 80-dimensional input is partitioned
    so that each qubit receives 8 features. For each qubit, the first 4 features control RX rotations
    and the remaining 4 control RY rotations, with each rotation angle computed as π times the normalized
    feature value. Following the local rotations, the circuit applies a two-tiered entanglement scheme:
      1. A circular layer of controlled-Z (CZ) gates to establish local phase correlations.
      2. A circular layer of CNOT gates to integrate these correlations on a global scale.
    
    Note: Input features are assumed to be normalized to the range [0, 1].
    
    Attributes:
        n_qubits (int): Number of qubits for the circuit (default is 10).
        rotation_scaling (float): Scaling factor for rotations (default is π).
    """

    def __init__(self, n_qubits: int = 10, rotation_scaling: float = np.pi) -> None:
        """Initialize the Multi-Axis Hybrid Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for the rotation angles. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Multi-Axis Hybrid Feature Map.
        
        The input x is an 80-dimensional numpy array (each value normalized to [0, 1]). It is partitioned into
        groups of 8 features per qubit. For each qubit:
          - The first 4 features modulate RX rotations with angle = π * feature_value.
          - The remaining 4 features modulate RY rotations with angle = π * feature_value.
        After these local rotations, a two-layer entanglement is applied:
          1. A circular layer of CZ gates connecting qubit q and qubit (q+1) mod n_qubits.
          2. A circular layer of CNOT gates connecting qubit q and qubit (q+1) mod n_qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")

        # Apply local rotations for each qubit
        for q in range(self.n_qubits):
            offset = q * 8
            # First 4 features modulate RX rotations
            for i in range(4):
                angle = self.rotation_scaling * x[offset + i]
                qml.RX(phi=angle, wires=[q])
            # Next 4 features modulate RY rotations
            for i in range(4, 8):
                angle = self.rotation_scaling * x[offset + i]
                qml.RY(phi=angle, wires=[q])

        # First entanglement layer: apply CZ gates in a circular pattern to establish local phase correlations
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, target])

        # Second entanglement layer: apply CNOT gates in a circular pattern to integrate correlations globally
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
