import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PhaseShiftedDoubleLayerWith2Connectivity(BaseFeatureMap):
    """Phase-Shifted Double-Layer with 2-Connectivity feature map.

    This feature map encodes an 80-dimensional input vector by dividing it into 10 equally sized groups of 8 features.
    Each qubit encodes one group by applying a sequence of rotations in two layers separated by entanglement operations.

    In the first encoding block, for each feature in a qubit's group, an RY rotation with an angle of π * x is applied
    followed by an RZ rotation with an angle of (π/2) * x. Then an intermediate entanglement layer (U_int) is applied,
    consisting of controlled-Z (CZ) gates connecting each qubit with its immediate neighbor and with the qubit two positions ahead.

    In the second encoding block, the same rotations are applied with one modification: before the RY rotation, an extra
    RZ rotation with a fixed phase shift δ is introduced. Finally, a concluding entanglement layer (U_final) applies
    CZ gates in a standard ring connectivity, connecting each qubit to its immediate neighbor.

    The overall circuit is given by:

        Φ(x) = U_final { [ ⊗₍ⱼ₌₁₎¹⁰ ∏ₖ₌₁⁸ RZ((π/2)x_{8(j-1)+k}) RY(π x_{8(j-1)+k}) ]
                           U_int
                           [ ⊗₍ⱼ₌₁₎¹⁰ ∏ₖ₌₁⁸ RZ((π/2)x_{8(j-1)+k}) RZ(δ) RY(π x_{8(j-1)+k}) ] } |0⟩^(⊗10),

    where
        U_int = ∏₍ⱼ₌₁₎¹⁰ CZ(j, (j+1) mod 10) · ∏₍ⱼ₌₁₎¹⁰ CZ(j, (j+2) mod 10), and
        U_final = ∏₍ⱼ₌₁₎¹⁰ CZ(j, (j+1) mod 10).

    Note:
      - The input x must be an 80-dimensional NumPy array.
      - The number of qubits (n_qubits) must evenly divide 80.
      - The phase shift δ is a fixed hyperparameter, with a default value optimized offline (default: π/4).
    """

    def __init__(self, n_qubits: int, delta: float = np.pi/4) -> None:
        """Initialize the Phase-Shifted Double-Layer with 2-Connectivity feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80.
            delta (float, optional): Fixed phase shift applied in the second encoding block. Defaults to π/4.

        Raises:
            ValueError: If 80 is not evenly divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta

        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")

        self.group_size: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Phase-Shifted Double-Layer with 2-Connectivity feature map.

        The circuit consists of the following steps:
          1. First Encoding Block:
             For each qubit, for each assigned feature, apply an RY rotation with angle π * x followed by an RZ rotation with angle (π/2) * x.
          2. Intermediate Entanglement Layer (U_int):
             Apply controlled-Z (CZ) gates to entangle qubits in two configurations:
               - Standard ring connectivity: each qubit with its immediate neighbor.
               - Extended connectivity: each qubit with the qubit two positions ahead (modulo n_qubits).
          3. Second Encoding Block with Phase Shift:
             For each qubit, for each assigned feature, apply an RZ rotation with angle (π/2) * x, then an extra RZ rotation with fixed angle δ,
             and finally an RY rotation with angle π * x.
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
        # Each qubit encodes its group of features using RY and then RZ rotations.
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RY rotation: angle = π * x[idx]
                qml.RY(phi=np.pi * x[idx], wires=[qubit])
                # Apply RZ rotation: angle = (π/2) * x[idx]
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[qubit])

        # ------------------- Intermediate Entanglement Layer (U_int) -------------------
        # First set: Standard ring connectivity (immediate neighbors)
        for qubit in range(self.n_qubits):
            neighbor = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])

        # Second set: Additional connectivity linking qubits two positions ahead
        for qubit in range(self.n_qubits):
            partner = (qubit + 2) % self.n_qubits
            qml.CZ(wires=[qubit, partner])

        # ------------------- Second Encoding Block with Extra Phase Shift -------------------
        # For each qubit, repeat similar rotations but with an extra RZ rotation (phase shift δ) before the RY rotation.
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RZ rotation: angle = (π/2) * x[idx]
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[qubit])
                # Apply extra phase shift RZ rotation with fixed angle δ
                qml.RZ(phi=self.delta, wires=[qubit])
                # Apply RY rotation: angle = π * x[idx]
                qml.RY(phi=np.pi * x[idx], wires=[qubit])

        # ------------------- Final Entanglement Layer (U_final) -------------------
        # Apply CZ gates in a ring to reinforce nearest-neighbor connectivity
        for qubit in range(self.n_qubits):
            neighbor = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])
