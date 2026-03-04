import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Union


class DoubleLayerReplicatedRingMap(BaseFeatureMap):
    """Double-Layer Replicated Ring Map feature map.

    This feature map divides the 80-dimensional PCA-reduced data into segments so that each qubit (default 10 qubits) encodes
    8 features. In the first layer, for each qubit the assigned features are encoded by applying a sequential pair of rotations:
    an RY gate with angle π*x followed by an RZ gate with angle (π/2)*x. A cyclic ring entanglement layer is then applied
    using controlled-Z (CZ) gates between adjacent qubits.

    In the second layer, a subtle modification is introduced by applying an optional fixed phase shift on each qubit, followed by
    a replicated local encoding block in which the order of rotations is swapped (RZ followed by RY). This block is then
    followed by a second ring entanglement layer, reinforcing the quantum correlations. 

    The overall circuit is given by:
        Φ(x) = U_ent^(2) · B^(2) · U_ent^(1) · B^(1) |0>^(⊗n),
    where B^(1) applies for each qubit:
         for each feature: RY(π*x) then RZ((π/2)*x),
    U_ent^(1) applies a CZ between each qubit and its neighbor in a cyclic fashion, and
         B^(2) applies a PhaseShift (with a fixed offset) on each qubit followed by, for each feature, RZ((π/2)*x) then RY(π*x),
    U_ent^(2) re-applies the same cyclic CZ entanglement.

    The circuit is non-trainable and relies on fixed rotations based on the data, making it suitable for kernel-based methods
    on NISQ hardware.
    """

    def __init__(self, n_qubits: int, phase_offset: float = 0.1) -> None:
        """Initialize the Double-Layer Replicated Ring Map feature map.

        Args:
            n_qubits (int): Number of qubits. The 80-dimensional input vector is divided evenly among these qubits.
            phase_offset (float, optional): Fixed phase shift applied in the second layer to diversify interference patterns.
                Default is 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Ensure that the 80-dimensional input can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size: int = 80 // self.n_qubits

        # Fixed phase offset for the second layer
        self.phase_offset: float = phase_offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Double-Layer Replicated Ring Map quantum circuit.

        The circuit applies two replicated encoding layers. In the first layer, each qubit is encoded with 
        sequential RY and RZ rotations (angles π*x and (π/2)*x respectively) applied for each feature in its segment.
        A cyclic ring entanglement (CZ gates between neighboring qubits) follows this local encoding.

        In the second layer, a fixed PhaseShift is applied to each qubit, followed by a replicated local encoding block
        where the rotation order is swapped (RZ then RY using the same angles). Finally, a second cyclic entanglement layer
        is applied.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # ------------------- Block 1: Local Encoding -------------------
        # For each qubit, encode its assigned segment with RY then RZ rotations
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RY rotation with angle π * x[idx]
                angle_ry = np.pi * x[idx]
                qml.RY(phi=angle_ry, wires=j)
                # Apply RZ rotation with angle (π/2) * x[idx]
                angle_rz = (np.pi / 2) * x[idx]
                qml.RZ(phi=angle_rz, wires=j)

        # ------------------- Block 1: Ring Entanglement -------------------
        # Apply CZ gates in a cyclic, ring topology
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # ------------------- Block 2: Local Encoding with Modification -------------------
        # Introduce a fixed phase shift on each qubit to help diversify interference patterns
        for j in range(self.n_qubits):
            qml.PhaseShift(phi=self.phase_offset, wires=j)

        # In the second encoding layer, the order of rotations is swapped: RZ is applied before RY
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RZ rotation with angle (π/2) * x[idx]
                angle_rz = (np.pi / 2) * x[idx]
                qml.RZ(phi=angle_rz, wires=j)
                # Apply RY rotation with angle π * x[idx]
                angle_ry = np.pi * x[idx]
                qml.RY(phi=angle_ry, wires=j)

        # ------------------- Block 2: Ring Entanglement -------------------
        # Apply a second round of CZ gates in a cyclic manner
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])
