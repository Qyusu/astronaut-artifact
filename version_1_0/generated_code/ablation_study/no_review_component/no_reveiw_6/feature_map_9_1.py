import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Incremental Phase-Conditioned Even-Odd Re-uploading Map feature map.

    This feature map partitions an 80-dimensional, PCA-reduced input into 8 sequential blocks processed
    on a 10-qubit register. Each block is encoded via two stages of data re-uploading with a fixed even-odd
    permutation in between, followed by an incremental phase layer and a global entanglement layer. The overall
    mapping for each block is given by:

        Φ(x) = H^(⊗10) · U_global^(l) · P_inc^(l) · S2^(l) · P_EO^(l) · S1^(l)

    where:
        S1^(l)    = ⊗[ R_Y(π · x)  ·  R_Z(π · x) ],
        P_EO^(l)  = Fixed even-odd permutation via SWAP gates,
        S2^(l)    = ⊗[ R_X(π · x)  ·  R_Z(π · x) ],
        P_inc^(l) = ⊗[ Phase((j+1)·π/8) ] for qubit j, and
        U_global^(l) = ∏(all-to-all ControlledPhaseShift with fixed angle),
        H^(⊗10)   = ⊗[ Hadamard ].

    Note: The input features are assumed to be linearly normalized, so that the rotation angles are computed as π*x.
    """

    def __init__(self, n_qubits: int, global_angle: float = np.pi/4, inc_phase: float = np.pi/8) -> None:
        """Initialize the Incremental Phase-Conditioned Even-Odd Re-uploading Map feature map.

        Args:
            n_qubits (int): Number of qubits per block (should divide the input dimension, e.g., 10 for an 80-dim input).
            global_angle (float): Rotation angle for the all-to-all global entanglement (default π/4).
            inc_phase (float): Incremental phase factor for the PhaseShift gates (default π/8).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.global_angle: float = global_angle
        self.inc_phase: float = inc_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Incremental Phase-Conditioned Even-Odd Re-uploading Map.
        
        The 80-dimensional input x is partitioned into blocks of size n_qubits, and each block undergoes the
        following operations:
          1. S1: Each qubit is rotated with R_Y and R_Z using angle π*x to encode the data linearly.
          2. P_EO: A fixed even-odd permutation is applied via a sequence of SWAP gates to reorder qubits.
          3. S2: Data re-uploading is performed using R_X and R_Z rotations with angle π*x.
          4. P_inc: An incremental phase layer applies a PhaseShift to each qubit, shifting qubit j (0-indexed)
                    by (j+1)·π/8.
          5. U_global: Global entanglement is induced via all-to-all ControlledPhaseShift gates with a fixed angle.
          6. H: A Hadamard gate is applied on all qubits for state mixing.
        
        Args:
            x (np.ndarray): Input data of shape (80,) with feature values in [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits

        for block in range(n_blocks):
            # Extract block features
            block_features: np.ndarray = x[block * self.n_qubits:(block + 1) * self.n_qubits]

            # S1: Initial encoding stage with R_Y and R_Z rotations
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RY(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])

            # P_EO: Fixed even-odd permutation using a sequence of SWAP gates
            # Desired permutation: [0,1,2,...,9] -> [0,2,4,6,8,1,3,5,7,9]
            qml.SWAP(wires=[1, 2])
            qml.SWAP(wires=[3, 4])
            qml.SWAP(wires=[5, 6])
            qml.SWAP(wires=[7, 8])
            qml.SWAP(wires=[2, 3])
            qml.SWAP(wires=[3, 5])
            qml.SWAP(wires=[4, 7])
            qml.SWAP(wires=[6, 7])

            # S2: Second encoding (data re-uploading) with R_X and R_Z rotations
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RX(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])

            # P_inc: Incremental phase layer - apply a PhaseShift to each qubit
            for j in range(self.n_qubits):
                phase_angle: float = (j + 1) * self.inc_phase
                qml.PhaseShift(phi=phase_angle, wires=[j])

            # U_global: Global all-to-all entanglement via ControlledPhaseShift gates
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.global_angle, wires=[j, k])

            # H: Apply Hadamard gate on all qubits
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
