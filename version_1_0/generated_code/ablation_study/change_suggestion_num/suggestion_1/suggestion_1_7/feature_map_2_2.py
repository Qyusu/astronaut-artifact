import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """Cascaded Block Encoding with Midpoint Global Entanglement feature map class.

    This feature map implements a cascaded encoding and entanglement strategy. The 80-dimensional input
    is first divided into eight sequential blocks, each containing 10 features. For each block, every
    feature is linearly scaled by 2π and encoded onto a qubit via an R_y rotation. A fixed CNOT ladder
    is then applied to establish intra-block entanglement. After every two blocks are processed, an
    intermediate global entanglement layer is introduced using a predetermined set of CZ gates that
    couple qubits across the device. This cascade of encoding and entanglement layers ensures that both
    local details and global correlations are effectively captured.

    The overall transformation is given by:

        Φ(x) = ∏ₘ₌₁⁴ [ E_global^(m) · (E_CNOT^(2(m-1)+2)· ⨂ⱼ₌₁¹⁰ R_y(2π·x₍₁₀(2(m-1)+l)+j₎)) ] |0⟩^⊗10

    where each block uses a fixed non-trainable parameter (λ = 2π) and the intermediate global layer
    applies CZ gates with a predetermined connectivity pattern.
    """
    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi, n_blocks: int = 8) -> None:
        """Initialize the Cascaded Block Encoding with Midpoint Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit (should be 10 for this feature map).
            lambda_val (float, optional): Scaling parameter for the Ry rotations. Default is 2π.
            n_blocks (int, optional): Number of blocks to partition the input features. Default is 8
                                      (implying each block has n_qubits features).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val
        self.n_blocks: int = n_blocks
        # The cascaded structure groups blocks in pairs
        self.n_cascades: int = n_blocks // 2

    def feature_map(self, x: np.ndarray) -> None:
        """Create the cascaded encoding and entanglement quantum feature map.

        The input vector x (of shape (80,)) is partitioned into n_blocks blocks where
        each block consists of n_qubits features. For each block:
          - Each feature is encoded onto a qubit using an R_y rotation (angle = 2π * feature).
          - A CNOT ladder is applied across the qubits to generate intra-block entanglement.
        After every two block encodings, an intermediate global entanglement layer is applied
        using fixed CZ gates which couple qubits across the device in a predetermined pattern.

        Args:
            x (np.ndarray): Input data with shape (n_blocks * n_qubits, ).
        """
        expected_features = self.n_blocks * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")

        # Process the input in cascaded stages: each stage encodes two blocks followed by global entanglement
        for cascade in range(self.n_cascades):
            # Process two blocks in each cascade stage
            for block_offset in range(2):
                block_index = 2 * cascade + block_offset
                # Compute the starting index for this block in the input vector
                start_idx = block_index * self.n_qubits
                # Encode the features onto the qubits using Ry rotations
                for q in range(self.n_qubits):
                    angle = self.lambda_val * x[start_idx + q]
                    qml.RY(angle, wires=q)

                # Apply a fixed CNOT ladder within the block to create intra-block entanglement
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])

            # After processing two blocks, apply an intermediate global entanglement layer
            # Define a predetermined connectivity pattern for CZ gates.
            # For instance, for 10 qubits, pair each qubit in the first half with the corresponding qubit in the second half
            global_pairs = [(i, i + self.n_qubits // 2) for i in range(self.n_qubits // 2)]
            for pair in global_pairs:
                qml.CZ(wires=pair)