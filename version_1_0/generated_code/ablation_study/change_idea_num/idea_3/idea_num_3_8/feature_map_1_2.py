import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LayeredBlockEncodingGlobalPhaseEntanglementFeatureMap(BaseFeatureMap):
    """Layered Block Encoding with Global Phase Entanglement feature map.

    This feature map encodes an 80-dimensional normalized input vector by partitioning it
    into blocks and assigning each block to a dedicated qubit. For each qubit, a sequence of
    RY rotations is applied, with each rotation encoding an individual feature of the block.
    After the local rotations on all qubits, a global entangling operation is applied to interlace
    the qubit encodings. In this implementation, a hardware-efficient ring pattern using CZ gates
    (with an extra entanglement between the last and the first qubit) is used to create global 
    entanglement.

    The encoding is defined as follows:
    
        |Φ(x)⟩ = ∏_{l=1}^{L} [ U_global ⨂_{q=1}^{N} (∏_{j=1}^{B} R_y(2π x_{B⋅q+j}))] |0⟩^{⊗ N},

    where B = ceil(80 / N) is the block size (number of features per qubit) and L is the number
    of layers (repetition of rotation + entanglement).

    Hyperparameters:
        n_qubits (int): Number of qubits available in the simulator. Default is 10.
        reps (int): Number of repetition layers (local rotations + global entanglement). Default is 2.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2) -> None:
        """Initialize the Layered Block Encoding with Global Phase Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            reps (int, optional): Number of layers (rotation + entanglement). Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        # Determine block size per qubit. Use ceiling in case 80 is not exactly divisible by n_qubits.
        self.block_size: int = int(np.ceil(80 / float(n_qubits)))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the layered block encoding feature map with global phase entanglement.
        
        For each repetition layer, the input vector is partitioned into blocks assigned to each qubit.
        Each feature in the block is encoded via an RY rotation with the angle computed as 2π times the feature value.
        After encoding all qubit blocks, a global entangling operation is applied using CZ gates in a ring configuration, 
        i.e., entangling each qubit with its nearest neighbor and closing the ring between the last and first qubit.
        
        Args:
            x (np.ndarray): Input data with shape (80,), with each feature normalized in [0.0, 1.0].
        """
        # Repeat the layer of rotations and global entanglement 'reps' times
        for rep in range(self.reps):
            # Local encoding: apply RY rotations to each qubit based on its block of features
            for q in range(self.n_qubits):
                # Compute start and end indices for the block assigned to qubit q
                start_idx: int = q * self.block_size
                end_idx: int = min((q + 1) * self.block_size, 80)
                
                for idx in range(start_idx, end_idx):
                    # Calculate the rotation angle as 2π times the normalized feature value
                    angle: float = 2 * np.pi * float(x[idx])
                    qml.RY(phi=angle, wires=[q])
            
            # Global entanglement: apply CZ gates in a ring arrangement
            for i in range(self.n_qubits):
                next_wire: int = (i + 1) % self.n_qubits  # ensures ring connectivity
                qml.CZ(wires=[i, next_wire])
