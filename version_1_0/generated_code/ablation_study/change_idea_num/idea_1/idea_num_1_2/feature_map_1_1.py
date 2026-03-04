import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockRotationalEncodedEntanglerMap(BaseFeatureMap):
    """
    Block Rotational Encoded Entangler Map feature map.

    This feature map partitions an 80-dimensional input vector into n_qubits blocks of 8 features each.
    For each qubit i (with its block defined as x[8*i : 8*i+8]), the block is split into three segments:
      - The first 3 features (G^(1)) are used for an Rx rotation, with angle = 2π * sum(x[8*i : 8*i+3]).
      - The next 2 features (G^(ent)) are used to determine the entangling angle for an IsingZZ gate, with angle = 2π * sum(x[8*i+3 : 8*i+5]).
      - The last 3 features (G^(2)) are used for a Ry rotation, with angle = 2π * sum(x[8*i+5 : 8*i+8]).

    The circuit is constructed in three layers:
      1. A layer of Rx rotations across all qubits.
      2. A cyclic entangling layer applying IsingZZ gates between neighboring qubits (with periodic boundary conditions).
      3. A layer of Ry rotations across all qubits.

    Optionally, this block structure can be repeated to obtain deeper feature extraction.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 1) -> None:
        """
        Initialize the Block Rotational Encoded Entangler Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            reps (int, optional): Number of repetitions of the block structure. Default is 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Block Rotational Encoded Entangler Map feature map.

        The input x is expected to be an 80-dimensional vector (shape (80,)). It is partitioned into n_qubits blocks of 8 features each.
        For each block corresponding to a qubit, the rotation angles are computed as:
          - Rx rotation: 2π * sum(x[8*i : 8*i+3])
          - Entangler (IsingZZ) rotation: 2π * sum(x[8*i+3 : 8*i+5])
          - Ry rotation: 2π * sum(x[8*i+5 : 8*i+8])

        The circuit applies the Rx layer, followed by a cyclic entangling layer (using IsingZZ gates between qubit i and (i+1)%n_qubits),
        and then the Ry layer. This structure can be repeated based on the 'reps' parameter.

        Args:
            x (np.ndarray): Input feature vector with expected shape (n_qubits * 8,).

        Raises:
            ValueError: If the input vector does not have the expected length.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Expected input dimension {expected_dim}, but got {x.shape[0]}.")
        
        # Repeat the block structure for the specified number of repetitions
        for rep in range(self.reps):
            # Layer 1: Apply Rx rotations on each qubit using the first 3 features of their corresponding block
            for qubit in range(self.n_qubits):
                block = x[qubit * 8 : qubit * 8 + 8]
                rx_angle: float = 2 * np.pi * np.sum(block[0:3])
                qml.RX(phi=rx_angle, wires=[qubit])
            
            # Layer 2: Apply cyclic entangling layer using IsingZZ gates between neighboring qubits
            for qubit in range(self.n_qubits):
                block = x[qubit * 8 : qubit * 8 + 8]
                rzz_angle: float = 2 * np.pi * np.sum(block[3:5])
                next_qubit: int = (qubit + 1) % self.n_qubits  # Implement periodic boundary condition
                qml.IsingZZ(phi=rzz_angle, wires=[qubit, next_qubit])
            
            # Layer 3: Apply Ry rotations on each qubit using the last 3 features of their corresponding block
            for qubit in range(self.n_qubits):
                block = x[qubit * 8 : qubit * 8 + 8]
                ry_angle: float = 2 * np.pi * np.sum(block[5:8])
                qml.RY(phi=ry_angle, wires=[qubit])
