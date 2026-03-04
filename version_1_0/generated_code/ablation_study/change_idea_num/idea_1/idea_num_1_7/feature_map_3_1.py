import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class ESURFMFeatureMap(BaseFeatureMap):
    """Enhanced Single-Layer Uniform Ring Feature Map (ESURFM).

    In this design, the 80-dimensional input is divided into n_qubits blocks (default 10), each containing
    8 features. Each block is assigned to one qubit on a 10-qubit device. For every block, a fixed cyclic
    sequence of rotation gates (RY, RX, RZ, RY, RX, RZ, RY, RX) is applied, where the rotation angles are
    computed as 2π times the corresponding normalized feature values. Afterwards, a single entanglement
    layer is applied using controlled-RZ (CRZ) gates arranged in a ring configuration. The phase for each
    CRZ gate is computed by taking the uniform average of the 8 feature values in the block and scaling
    by 2π.
    
    The overall circuit can be written as:
        |Φ(x)⟩ = U_ent ( ⨂_(j=1)^10 U_rot^(j) ) |0⟩^(⊗10),
    where
        U_rot^(j) = RY(2π·x_(8(j-1)+1)) R_X(2π·x_(8(j-1)+2)) R_Z(2π·x_(8(j-1)+3))
                    RY(2π·x_(8(j-1)+4)) R_X(2π·x_(8(j-1)+5)) R_Z(2π·x_(8(j-1)+6))
                    RY(2π·x_(8(j-1)+7)) R_X(2π·x_(8(j-1)+8)),
    and
        U_ent = ∏_(j=1)^10 CRZ^(j→(j+1 mod 10))(2π·average(x^(j))).
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """Initialize the ESURFM feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10. Must evenly divide 80.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("Number of qubits must evenly divide 80 (each qubit must receive an equal block of features).")
        self.block_size: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the ESURFM feature map.

        The circuit applies a local rotation layer on each qubit based on its assigned block of 8 features
        using a predetermined cyclic sequence of rotations (RY, RX, RZ, RY, RX, RZ, RY, RX). Then, a single
        entanglement layer is applied via CRZ gates arranged in a ring configuration. For each qubit, the phase
        of the CRZ gate is determined by computing 2π times the average of the features in the assigned block.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError(f"Input vector must be of length 80, but got {x.shape[0]}.")

        # Local rotation layer: apply fixed cyclic rotations for each qubit
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = x[start_idx:end_idx]
            
            # Apply rotations in a fixed cyclic order: [RY, RX, RZ, RY, RX, RZ, RY, RX]
            for idx, feature in enumerate(block):
                angle = 2 * np.pi * feature
                if idx in [0, 3, 6]:
                    qml.RY(phi=angle, wires=qubit)
                elif idx in [1, 4, 7]:
                    qml.RX(phi=angle, wires=qubit)
                elif idx in [2, 5]:
                    qml.RZ(phi=angle, wires=qubit)

        # Entanglement layer: Apply CRZ gates in a ring configuration
        for qubit in range(self.n_qubits):
            # Extract the block for the current qubit to compute the phase
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = x[start_idx:end_idx]
            average_feature = np.mean(block)
            phase = 2 * np.pi * average_feature
            
            # Connect current qubit to the next in a ring (cyclic)
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CRZ(phi=phase, wires=[qubit, next_qubit])
