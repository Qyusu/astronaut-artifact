import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Enhanced Triple Encoding with Star Entanglement Feature Map.

    In this feature map, the 80-dimensional PCA-reduced MNIST data is divided into 10 groups of 8 features,
    with each group being encoded on a separate qubit. The circuit applies a sequence of layers:

      1. U_first (First Encoding Layer):
         For each qubit, each feature in its segment is encoded by applying an R_y rotation with angle π·x
         followed by an R_z rotation with angle (π/2)·x.

      2. U_hybrid (Hybrid Entanglement Layer):
         Each qubit is entangled with its adjacent neighbor and its next-nearest neighbor via controlled-Z (CZ) gates.

      3. U_second (Second Encoding Layer):
         For each qubit, for each feature in its segment, an R_z rotation with angle (π/2)·x is applied
         followed by an R_y rotation with angle π·x, reversing the order of the first layer.

      4. U_extra (Extra Encoding Layer):
         For each qubit, for each feature in its segment, an Rₓ rotation with angle (3π/4)·x is applied
         followed by an R_z rotation with angle (π/3)·x, introducing additional phase modulation.

      5. U_star (Star Entanglement Layer):
         A star entanglement is created by designating qubit 0 as the central hub and applying CZ gates
         between qubit 0 and all other qubits.

    The overall circuit realizes the feature map as:
      Φ(x) = U_star [ U_extra  U_second  U_hybrid  U_first ] |0⟩^(⊗10).

    Note: Although the design is independent of the number of qubits, this implementation is executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int) -> None:
        """
        Initialize the Hybrid Enhanced Triple Encoding with Star Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. The input feature vector dimension must be divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Hyperparameters for scaling rotation angles in different encoding layers
        self.scale_first_Ry: float = np.pi       # For U_first layer R_y rotations
        self.scale_first_Rz: float = np.pi / 2     # For U_first layer R_z rotations
        self.scale_second_Rz: float = np.pi / 2    # For U_second layer R_z rotations
        self.scale_second_Ry: float = np.pi        # For U_second layer R_y rotations
        self.scale_extra_RX: float = 3 * np.pi / 4   # For U_extra layer Rₓ rotations
        self.scale_extra_RZ: float = np.pi / 3       # For U_extra layer R_z rotations

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Enhanced Triple Encoding with Star Entanglement Feature Map.

        The 80-dimensional input vector x is divided into n_qubits segments (each of equal size), where each segment is
        encoded on a separate qubit. The circuit applies:
          1. U_first: For each feature in its segment, apply R_y(π*x) then R_z((π/2)*x).
          2. U_hybrid: For each qubit, apply CZ between the qubit and its adjacent neighbor and next-nearest neighbor.
          3. U_second: For each feature in its segment, apply R_z((π/2)*x) then R_y(π*x).
          4. U_extra: For each feature in its segment, apply Rₓ((3π/4)*x) then R_z((π/3)*x).
          5. U_star: Entangle qubit 0 (hub) with all other qubits via CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features: int = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input length {total_features} is not divisible by number of qubits {self.n_qubits}.")
        segment_length: int = total_features // self.n_qubits

        # --- U_first: First Encoding Layer ---
        # For each qubit, encode its assigned features by applying R_y then R_z rotations.
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RY(phi=self.scale_first_Ry * feature, wires=[qubit])
                qml.RZ(phi=self.scale_first_Rz * feature, wires=[qubit])

        # --- U_hybrid: Hybrid Entanglement Layer ---
        # Entangle each qubit with its adjacent and next-nearest neighbor qubits using CZ gates.
        for qubit in range(self.n_qubits):
            # CZ between qubit and its next neighbor
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
            
            # CZ between qubit and its next-nearest neighbor
            next2_qubit = (qubit + 2) % self.n_qubits
            qml.CZ(wires=[qubit, next2_qubit])

        # --- U_second: Second Encoding Layer ---
        # For each qubit, apply rotations in reversed order (R_z then R_y) to provide an alternative encoding.
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RZ(phi=self.scale_second_Rz * feature, wires=[qubit])
                qml.RY(phi=self.scale_second_Ry * feature, wires=[qubit])

        # --- U_extra: Extra Encoding Layer ---
        # Apply additional phase modulation using Rₓ followed by R_z rotations with new scaling factors.
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RX(phi=self.scale_extra_RX * feature, wires=[qubit])
                qml.RZ(phi=self.scale_extra_RZ * feature, wires=[qubit])

        # --- U_star: Star Entanglement Layer ---
        # Designate qubit 0 as the central hub and entangle it with all other qubits using CZ gates.
        for qubit in range(1, self.n_qubits):
            qml.CZ(wires=[0, qubit])
