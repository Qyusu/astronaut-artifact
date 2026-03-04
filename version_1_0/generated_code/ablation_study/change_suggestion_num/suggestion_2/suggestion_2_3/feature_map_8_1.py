import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformDoubleLayerWithExtended3Connectivity(BaseFeatureMap):
    """Uniform Double-Layer with Extended 3-Connectivity feature map.

    In this design, an 80-dimensional input vector is divided evenly among the qubits (each qubit receives
    80/n_qubits features). Two identical encoding blocks are applied, each encoding the features using a fixed
    sequence of rotations: an RY rotation (with angle π·x) followed by an RZ rotation (with angle (π/2)·x).
    These two blocks are separated by an intermediate entanglement layer U_int that applies CZ gates in a dual
    pattern: one set to create standard nearest-neighbor (ring) connectivity and a second set to entangle qubits
    three positions apart (with modulo indexing). A final entanglement layer U_final, with ring connectivity,
    is then applied to reinforce adjacent-qubit interactions.

    The overall circuit is given by:

        Φ(x) = U_final { [⊗₍ⱼ₌₁₎^(n_qubits) ∏₍ₖ₌₁₎^(group_size) (RY(π·x) → RZ((π/2)·x))]
                   U_int
                   [⊗₍ⱼ₌₁₎^(n_qubits) ∏₍ₖ₌₁₎^(group_size) (RY(π·x) → RZ((π/2)·x))] } |0⟩^(⊗ n_qubits),

    where
        U_int   = ∏₍ⱼ₌₁₎^(n_qubits) CZ(j, (j+1) mod n_qubits) · ∏₍ⱼ₌₁₎^(n_qubits) CZ(j, (j+3) mod n_qubits),
        U_final = ∏₍ⱼ₌₁₎^(n_qubits) CZ(j, (j+1) mod n_qubits).

    Note:
        - The input x must be an 80-dimensional vector.
        - The number of qubits must evenly divide 80.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Uniform Double-Layer with Extended 3-Connectivity feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80.

        Raises:
            ValueError: If 80 is not evenly divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Double-Layer with Extended 3-Connectivity feature map.

        The circuit consists of:
            1. First Encoding Block:
               Each qubit applies, for each of its assigned features, an RY rotation with angle π * x followed by an
               RZ rotation with angle (π/2) * x.
            2. Intermediate Entanglement Layer (U_int):
               CZ gates are applied in two patterns:
                   - Nearest-neighbor (ring) connectivity.
                   - Extended connectivity where each qubit is entangled with the qubit three positions ahead
                     (modulo n_qubits).
            3. Second Encoding Block:
               The same sequence of RY and RZ rotations (as in the first encoding block) is applied again.
            4. Final Entanglement Layer (U_final):
               A ring of CZ gates is applied to further reinforce adjacent-qubit interactions.

        Args:
            x (np.ndarray): Input data array of shape (80,).

        Raises:
            ValueError: If the input data does not have 80 features.
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # ------------------- First Encoding Block -------------------
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RY rotation with angle π * x[idx]
                qml.RY(phi=np.pi * x[idx], wires=[qubit])
                # Apply RZ rotation with angle (π/2) * x[idx]
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[qubit])

        # ------------------- Intermediate Entanglement Layer (U_int) -------------------
        # First set: Nearest-neighbor (ring) connectivity
        for qubit in range(self.n_qubits):
            neighbor = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])

        # Second set: Extended connectivity (coupling with qubit three positions apart)
        for qubit in range(self.n_qubits):
            partner = (qubit + 3) % self.n_qubits
            qml.CZ(wires=[qubit, partner])

        # ------------------- Second Encoding Block -------------------
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply the same RY and RZ rotations as in the first encoding block
                qml.RY(phi=np.pi * x[idx], wires=[qubit])
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[qubit])

        # ------------------- Final Entanglement Layer (U_final) -------------------
        # Apply ring connectivity: CZ between each qubit and its immediate neighbor
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        # Close the ring by connecting the last qubit with the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
