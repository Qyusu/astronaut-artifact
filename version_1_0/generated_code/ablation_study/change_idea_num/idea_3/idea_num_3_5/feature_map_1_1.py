import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports (if required) can be added below


class LayeredRotationalAllToAllEntanglementMap(BaseFeatureMap):
    """
    Layered Rotational and All-to-All Entanglement Map feature map class.

    This feature map divides the 80-dimensional input vector into blocks, each of size equal to the number of qubits.
    In each layer, each qubit is rotated around the Y axis by an angle equal to 2π * x_i (with x_i coming from a block of the input).
    Following the rotations, an all-to-all entanglement is performed using CNOT gates between every pair of qubits.
    The circuit is built by repeating this process for the number of layers L = 80 / n_qubits (or the ceiling if not divisible).
    
    The resulting quantum state serves as the feature embedding:
      |Φ(x)⟩ = ∏ₗ U_ent ( ⨂₍q₌₁₎ⁿ R_y(2π x[q+l*n]) ) |0⟩, with U_ent representing the all-to-all entangling unitary.
    """

    def __init__(self, n_qubits: int = 10, reps: int = None) -> None:
        """
        Initialize the Layered Rotational and All-to-All Entanglement Map feature map class.

        Args:
            n_qubits (int): Number of qubits to use in the circuit. Default is 10.
            reps (int, optional): Number of layers (repetitions) to apply. 
                                  If None, it is computed as the ceiling of 80 / n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Determine number of layers (repetitions) based on the input dimension of 80
        if reps is None:
            # If 80 is not exactly divisible by n_qubits, take the ceiling to cover all features
            if 80 % n_qubits == 0:
                reps = 80 // n_qubits
            else:
                reps = int(np.ceil(80 / n_qubits))
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map based on the layered rotational and all-to-all entanglement design.
        The 80-dimensional input vector x is partitioned into blocks of size n_qubits. 
        Each block induces R_y rotations followed by an all-to-all entanglement using CNOT gates.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        # Total number of features provided
        total_features: int = x.shape[0]

        # Loop over each layer
        for layer in range(self.reps):
            # Apply R_y rotations for each qubit using the corresponding feature
            for qubit in range(self.n_qubits):
                index = layer * self.n_qubits + qubit
                # If there are not enough features, default to 0 rotation
                angle: float = 2 * np.pi * x[index] if index < total_features else 0.0
                qml.RY(phi=angle, wires=[qubit])

            # Apply all-to-all entanglement using CNOT gates
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CNOT(wires=[control, target])
