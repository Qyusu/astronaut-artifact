import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SelectiveReversedOrderDoubleLayerWith4Connectivity(BaseFeatureMap):
    """Selective Reversed-Order Double-Layer with 4-Connectivity feature map.

    This feature map encodes an 80-dimensional input vector by partitioning it into 10 groups of 8 features.
    Each qubit receives one group of features.

    In the first encoding block, each feature is encoded by applying an RZ rotation with an angle
    of (π/2)·x followed by an RY rotation with an angle of π·x. This provides detailed local encoding.

    Next, an intermediate entanglement layer (U_int) applies controlled-Z (CZ) gates in two patterns:
      - A ring connectivity connecting each qubit with its immediate neighbor.
      - An extended connectivity connecting each qubit with the qubit four positions ahead (modulo n_qubits).

    In the second encoding block, the encoding is split into two halves for each qubit:
      - For the first four features, the standard order is applied: RZ then RY rotations.
      - For the last four features, a reversed order is applied: RY then RZ rotations.

    Finally, a concluding entanglement layer (U_final) applies CZ gates in a ring connectivity pattern.

    The overall circuit is given by:

        Φ(x) = U_final { [ ⊗₍ⱼ₌₁₎¹⁰ ∏ₖ₌₁⁸ R_z((π/2)x₍8(j-1)+k₎) R_y(πx₍8(j-1)+k₎) ]
                           U_int
                           [ ⊗₍ⱼ₌₁₎¹⁰ ( ∏ₖ₌₁⁴ R_z((π/2)x₍8(j-1)+k₎) R_y(πx₍8(j-1)+k₎)
                                        ∏ₖ₌₅⁸ R_y(πx₍8(j-1)+k₎) R_z((π/2)x₍8(j-1)+k₎) ) ] } |0⟩^(⊗10).

    Note:
      - The input x must be an 80-dimensional NumPy array.
      - The number of qubits (n_qubits) must evenly divide 80. For the intended design, n_qubits=10.
      - All operations are fixed and non-trainable.
    """

    def __init__(self, n_qubits: int, **kwargs) -> None:
        """Initialize the Selective Reversed-Order Double-Layer with 4-Connectivity feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80.

        Raises:
            ValueError: If 80 is not evenly divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")

        # Determine the number of features per qubit
        self.group_size: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Selective Reversed-Order Double-Layer with 4-Connectivity feature map.

        The circuit consists of the following steps:
          1. First Encoding Block:
             For each qubit, for each assigned feature, apply an RZ rotation with angle (π/2)*x followed by an
             RY rotation with angle π*x.
          2. Intermediate Entanglement Layer (U_int):
             Apply controlled-Z (CZ) gates in two patterns:
               - Connect each qubit to its immediate neighbor (ring connectivity).
               - Connect each qubit to the qubit four positions ahead (modulo n_qubits).
          3. Second Encoding Block with Selective Reversed Order:
             For each qubit, split the encoding of its group into two halves:
               - For the first four features, apply RZ then RY rotations.
               - For the last four features, apply RY then RZ rotations.
          4. Final Entanglement Layer (U_final):
             Apply CZ gates in a ring connectivity pattern, connecting each qubit with its immediate neighbor.

        Args:
            x (np.ndarray): Input data with shape (80,).

        Raises:
            ValueError: If the input data does not have 80 features.
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # ------------------- First Encoding Block -------------------
        # Each qubit encodes its group of features using RZ then RY rotations.
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RZ rotation: angle = (π/2) * x[idx]
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[qubit])
                # Apply RY rotation: angle = π * x[idx]
                qml.RY(phi=np.pi * x[idx], wires=[qubit])

        # ------------------- Intermediate Entanglement Layer (U_int) -------------------
        # First set: Ring connectivity (adjacent qubits)
        for qubit in range(self.n_qubits):
            neighbor = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])

        # Second set: Extended connectivity (qubits four positions apart modulo n_qubits)
        for qubit in range(self.n_qubits):
            partner = (qubit + 4) % self.n_qubits
            qml.CZ(wires=[qubit, partner])

        # ------------------- Second Encoding Block with Selective Reversed Order -------------------
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.group_size
            # First half: encode features 1 to 4 in standard order (RZ then RY)
            for idx in range(start_idx, start_idx + self.group_size // 2):
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[qubit])
                qml.RY(phi=np.pi * x[idx], wires=[qubit])
            # Second half: encode features 5 to 8 in reversed order (RY then RZ)
            for idx in range(start_idx + self.group_size // 2, start_idx + self.group_size):
                qml.RY(phi=np.pi * x[idx], wires=[qubit])
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[qubit])

        # ------------------- Final Entanglement Layer (U_final) -------------------
        # Apply CZ gates in a ring connectivity pattern
        for qubit in range(self.n_qubits):
            neighbor = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])
