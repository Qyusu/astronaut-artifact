import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Seed feature map class implementing the Hierarchical Block Encoding with Single-Phase Ring Entanglement.

    This feature map partitions an 80-dimensional input into 10 blocks (one per qubit when n_qubits=10),
    where each block contains 8 features. Each block is further divided into two sub-blocks of 4 features each.
    For the first sub-block, the qubit undergoes a sequence of R_z and R_y rotations with fixed scaling factors beta1 and alpha1,
    respectively. Then, the same procedure is applied to the second sub-block using scaling factors beta2 and alpha2.
    Following the local encoding of each qubit, a single shallow cyclic ring entanglement layer is applied
    using CNOT gates connecting neighboring qubits in a closed loop. This entire structure is repeated L times.

    The circuit is given by:
      |Φ(x)⟩ = (∏ₗ₌₁ᴸ E_ring ⨂₍ᵢ₌₁₎¹⁰ [(∏ⱼ₌₁⁴ R_z(β₁·x₍8(i-1)+j₎) R_y(α₁·x₍8(i-1)+j₎))
                                         (∏ₖ₌₅⁸ R_z(β₂·x₍8(i-1)+k₎) R_y(α₂·x₍8(i-1)+k₎))]) |0⟩^(⊗10).

    Note:
      - The order of operations per feature is to first apply R_z and then apply R_y.
      - The input x should be an 80-dimensional numpy array with features normalized in [0, 1].
    """

    def __init__(self, n_qubits: int, alpha1: float = 1.0, beta1: float = 1.0, alpha2: float = 1.0, beta2: float = 1.0, L: int = 1) -> None:
        """
        Initialize the Seed feature map class.

        Args:
            n_qubits (int): Number of qubits. Although the design is generic, it is intended for use with 10 qubits.
            alpha1 (float, optional): Scaling constant for the R_y rotations in the first sub-block. Defaults to 1.0.
            beta1 (float, optional): Scaling constant for the R_z rotations in the first sub-block. Defaults to 1.0.
            alpha2 (float, optional): Scaling constant for the R_y rotations in the second sub-block. Defaults to 1.0.
            beta2 (float, optional): Scaling constant for the R_z rotations in the second sub-block. Defaults to 1.0.
            L (int, optional): Number of repeated encoding-entanglement layers. Defaults to 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.beta1: float = beta1
        self.alpha2: float = alpha2
        self.beta2: float = beta2
        self.L: int = L

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the hierarchical block encoding with single-phase ring entanglement.

        The routine performs the following steps for each of the L layers:
          1. Divide the 80-dimensional input data into n_qubits non-overlapping blocks. Each block has a size of block_size = len(x)/n_qubits.
          2. Split each block into two equal sub-blocks. It is assumed that block_size is even (e.g., for an 80-D input and 10 qubits, block_size = 8).
          3. For the first sub-block (first half of the block), for each feature, apply an R_z rotation with angle beta1 * feature value,
             followed by an R_y rotation with angle alpha1 * feature value.
          4. For the second sub-block (second half of the block), apply R_z and then R_y rotations using beta2 and alpha2 respectively.
          5. After local rotations on all qubits, apply a shallow cyclic ring entanglement layer using CNOT gates connecting neighboring qubits in a closed loop.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).

        Raises:
            ValueError: If the input feature dimension is not divisible by the number of qubits or if the block size is not even.
        """
        input_dim = x.shape[0]
        if input_dim % self.n_qubits != 0:
            raise ValueError(f"Input feature dimension {input_dim} is not divisible by the number of qubits {self.n_qubits}.")

        block_size = input_dim // self.n_qubits
        if block_size % 2 != 0:
            raise ValueError(f"Block size {block_size} is not even. Each block must be divisible into two equal sub-blocks.")

        sub_block_size = block_size // 2

        # Repeat the encoding and entanglement layers L times
        for layer in range(self.L):
            # Hierarchical local encoding for each qubit
            for qubit in range(self.n_qubits):
                block_start = qubit * block_size

                # Process first sub-block (features 0 to sub_block_size-1) with beta1 and alpha1 rotations
                for j in range(sub_block_size):
                    feature_index = block_start + j

                    angle_rz = self.beta1 * x[feature_index]
                    angle_ry = self.alpha1 * x[feature_index]

                    qml.RZ(phi=angle_rz, wires=[qubit])
                    qml.RY(phi=angle_ry, wires=[qubit])

                # Process second sub-block (features sub_block_size to block_size-1) with beta2 and alpha2 rotations
                for j in range(sub_block_size, block_size):
                    feature_index = block_start + j

                    angle_rz = self.beta2 * x[feature_index]
                    angle_ry = self.alpha2 * x[feature_index]

                    qml.RZ(phi=angle_rz, wires=[qubit])
                    qml.RY(phi=angle_ry, wires=[qubit])

            # Apply a single shallow cyclic ring entanglement layer using CNOT gates
            for qubit in range(self.n_qubits):
                target_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target_qubit])
