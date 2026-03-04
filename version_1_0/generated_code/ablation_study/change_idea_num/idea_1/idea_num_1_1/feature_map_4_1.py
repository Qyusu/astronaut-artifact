import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformDualAxisStarFeatureMap(BaseFeatureMap):
    """Uniform Dual-Axis Star Feature Map.

    This feature map divides the 80-dimensional input into 4 disjoint blocks of 20 features each.
    In each block k (for k = 1,...,4), every one of the 10 qubits is encoded as follows:
      - The first rotation is Rz(2π · x_{20*(k-1) + 2j - 1})
      - The second rotation is Ry(2π · x_{20*(k-1) + 2j})
    where j = 1,...,10 (with appropriate adjustment for zero-indexing in the code).
    After the rotations in each block, a uniform star entanglement pattern is applied using CZ gates
    between qubit 0 (serving as the star center) and every other qubit.
    The overall unitary transformation is given by the sequential composition of these four blocks.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 4, scaling_factor: float = 2 * np.pi) -> None:
        """Initialize the Uniform Dual-Axis Star Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits to be used. Default is 10.
            n_blocks (int, optional): Number of blocks into which the input features are partitioned. Default is 4.
            scaling_factor (float, optional): Factor to scale the input features to rotation angles. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_blocks: int = n_blocks
        self.scaling_factor: float = scaling_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Dual-Axis Star Feature Map.

        The 80-dimensional input x is partitioned into 4 disjoint blocks of 20 features each.
        For each block k (k = 1,...,4), the circuit applies:
          - For each qubit j (j = 1,...,10):
                Rz(2π * x[20*(k-1) + 2j - 1]) followed by
                Ry(2π * x[20*(k-1) + 2j])
          - Followed by a star entanglement layer which applies CZ gates between qubit 0 and
            every other qubit.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        for block in range(self.n_blocks):
            block_offset = block * 20  # Each block contains 20 features
            # Encode each qubit in the current block using two rotations
            for j in range(self.n_qubits):
                # Adjusting for 0-indexing:
                # For qubit j (with j starting at 0), according to the design:
                #   Rz uses feature: index = 20*block + (2*(j+1) - 1) -> 20*block + 2*j
                #   Ry uses feature: index = 20*block + 2*(j+1)     -> 20*block + 2*j + 1
                index_rz = block_offset + 2 * j
                index_ry = block_offset + 2 * j + 1
                angle_rz = self.scaling_factor * x[index_rz]
                angle_ry = self.scaling_factor * x[index_ry]
                qml.RZ(phi=angle_rz, wires=[j])
                qml.RY(phi=angle_ry, wires=[j])
            
            # Apply uniform star entanglement: qubit 0 is entangled with all other qubits via CZ gates
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])
