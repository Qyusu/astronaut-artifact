import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Dual-Axis Non-Overlapping Block Feature Map.

    This feature map encodes an 80-dimensional classical input vector into a quantum state by dividing
    the input into 8 non-overlapping blocks (for a 10-qubit system). For each block, every feature is encoded
    onto a qubit via two sequential rotations: an RY rotation immediately followed by an RZ rotation, with both
    rotations scaled by a factor of 2π. This dual-axis encoding embeds amplitude and phase information concurrently.
    After encoding, a fixed entanglement layer implemented as a unified CNOT ladder is applied to the qubits in
    each block, fostering strong intra-block correlations.

    The overall transformation per block is given by:
        Φ(x) = E_CNOT ⋅ (⊗_{j=1}^{10} [RZ(2π⋅x_{10*(k-1)+j}) ∘ RY(2π⋅x_{10*(k-1)+j})])
    and the complete feature map is the product over all 8 blocks applied to the initial state |0⟩^(⊗10).

    Note: This implementation assumes the input x is an 80-dimensional numpy array with values normalized in [0, 1].
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi) -> None:
        """Initialize the Dual-Axis Non-Overlapping Block Feature Map.

        Args:
            n_qubits (int): Number of qubits. For the canonical implementation, n_qubits is 10.
            scaling (float, optional): Scaling factor for the rotation angles. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the dual-axis non-overlapping block feature map.

        The 80-dimensional input vector is divided into blocks of length equal to the number of qubits.
        For each block, each feature is encoded on a qubit by first applying an RY rotation followed
        immediately by an RZ rotation. Both rotations use an angle obtained by scaling the feature value
        by 2π. After the rotation sequence for the block, a unified entanglement layer in the form of a
        CNOT ladder is applied across the qubits in the block.

        Args:
            x (np.ndarray): Input data of shape (80,), with each element normalized in the range [0, 1].
        """
        total_features: int = x.shape[0]  # Expected to be 80
        num_blocks: int = total_features // self.n_qubits

        # Process the input in non-overlapping blocks
        for block in range(num_blocks):
            # Apply dual-axis rotations for each qubit in the current block
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                angle: float = self.scaling * x[feature_index]
                # First rotation: RY
                qml.RY(phi=angle, wires=[qubit])
                # Second rotation: RZ
                qml.RZ(phi=angle, wires=[qubit])
            
            # Apply a unified entanglement layer: CNOT ladder across the qubits in the block
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
