import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Above are the default imports. DO NOT REMOVE THEM.
# New imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Staggered Rotation Block Feature Map (Trial 2)
    
    In this feature map, an 80-dimensional input is partitioned into 10 disjoint blocks of 8 features.
    Each block is mapped onto a distinct qubit where a fixed, staggered sequence of eight rotations
    is applied in the order: RX, RY, RZ, RX, RY, RZ, RX, RY. Each rotation angle is computed as
    2πβ multiplied by the corresponding normalized feature value, with β being a fixed scaling
    hyperparameter. After the local rotations, a two-stage entanglement is applied: first, pairwise
    CNOT gates are applied on qubit pairs (0,1), (2,3), (4,5), (6,7), (8,9), and then a secondary
    staggered sequence of CNOT gates entangles qubits (1,2), (3,4), (5,6), (7,8). This design enhances
    the nonlocal correlations by breaking commuting rotation patterns.
    
    Args:
        BaseFeatureMap: Base feature map class.
    """

    def __init__(self, n_qubits: int, beta: float = 1.0) -> None:
        """Initialize the Staggered Rotation Block Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. For this design, the simulator uses 10 qubits.
            beta (float, optional): Scaling factor for the rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Staggered Rotation Block Feature Map.
        
        The input data, assumed to be an 80-dimensional vector, is divided into 10 blocks of 8 features.
        Each block is encoded on a separate qubit using a fixed sequence of eight rotations:
        RX, RY, RZ, RX, RY, RZ, RX, RY. The rotation angles are given by 2π multiplied by the scaling
        factor beta and the respective normalized feature value. After the local rotations, a two-stage
        entanglement is applied. The first stage uses pairwise CNOT gates on qubit pairs (0,1), (2,3), …, (8,9),
        while the second stage applies CNOT gates on pairs (1,2), (3,4), (5,6), (7,8).
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Ensure the input vector has the expected length (10 qubits * 8 features per qubit = 80)
        if x.shape[0] != self.n_qubits * 8:
            raise ValueError(f"Input vector must have {self.n_qubits * 8} features, but got {x.shape[0]}")

        # Define the fixed sequence of rotations for each qubit
        rotation_sequence = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]

        # Apply local staggered rotations for each qubit
        for qubit in range(self.n_qubits):
            block_start = qubit * 8  # Starting index for the block of features for this qubit
            for idx, rotation_gate in enumerate(rotation_sequence):
                # Calculate the rotation angle scaled by beta and normalized to [0, 2π]
                angle = 2 * np.pi * self.beta * x[block_start + idx]
                rotation_gate(phi=angle, wires=[qubit])

        # Stage 1 entanglement: Apply CNOT gates on fixed pairs (0,1), (2,3), ..., (8,9)
        for qubit in range(0, self.n_qubits, 2):
            if qubit + 1 < self.n_qubits:
                qml.CNOT(wires=[qubit, qubit + 1])

        # Stage 2 entanglement: Apply CNOT gates on staggered pairs (1,2), (3,4), (5,6), (7,8)
        for qubit in range(1, self.n_qubits - 1, 2):
            qml.CNOT(wires=[qubit, qubit + 1])
