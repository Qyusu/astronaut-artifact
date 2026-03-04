import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Triple Sub-Block Hierarchical Rotation with Combined Cyclic and Ladder Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input into rotations on n_qubits qubits. For a 10-qubit
    simulator, each qubit is allocated 8 features. These 8 features are subdivided into three sub-blocks:
      - Sub-block 1 (features 1–3): Encoded using RY followed by RZ with fixed scaling factors alpha1 and beta1.
      - Sub-block 2 (features 4–6): Encoded using RY followed by RZ with scaling factors alpha2 and beta2.
      - Sub-block 3 (features 7–8): Encoded using RY followed by RZ with scaling factors alpha3 and beta3.

    After local rotations, the circuit applies a hybrid entanglement layer consisting of:
      1. A cyclic ring entanglement layer using CNOT gates connecting each qubit to its immediate neighbor in a closed loop, and
      2. A ladder entanglement layer that, for an even number of qubits, couples qubits in two rows (e.g., qubit 0 with 5, 1 with 6, etc.).
         For an odd number of qubits, adjacent pairs are entangled instead.

    This design is linear and non-trainable, making it robust against hardware noise when pre-calibrated scaling factors
    are used.
    """

    def __init__(self, n_qubits: int, 
                 alpha1: float = 1.0, beta1: float = 1.0, 
                 alpha2: float = 1.0, beta2: float = 1.0, 
                 alpha3: float = 1.0, beta3: float = 1.0, 
                 L: int = 1) -> None:
        """
        Initialize the Triple Sub-Block Hierarchical Rotation with Combined Cyclic and Ladder Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The input dimension (80) is assumed to be equally partitioned among them.
            alpha1 (float, optional): Scaling constant for the RY rotations of the first sub-block (features 1-3). Defaults to 1.0.
            beta1 (float, optional): Scaling constant for the RZ rotations of the first sub-block (features 1-3). Defaults to 1.0.
            alpha2 (float, optional): Scaling constant for the RY rotations of the second sub-block (features 4-6). Defaults to 1.0.
            beta2 (float, optional): Scaling constant for the RZ rotations of the second sub-block (features 4-6). Defaults to 1.0.
            alpha3 (float, optional): Scaling constant for the RY rotations of the third sub-block (features 7-8). Defaults to 1.0.
            beta3 (float, optional): Scaling constant for the RZ rotations of the third sub-block (features 7-8). Defaults to 1.0.
            L (int, optional): Number of repeated encoding-entanglement layers. Defaults to 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.beta1: float = beta1
        self.alpha2: float = alpha2
        self.beta2: float = beta2
        self.alpha3: float = alpha3
        self.beta3: float = beta3
        self.L: int = L

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Triple Sub-Block Hierarchical Rotation with Combined Cyclic and Ladder Entanglement.

        The procedure is as follows:
          1. Divide the 80-dimensional input into n_qubits equal blocks (each of size block_size).
             For a 10-qubit scenario, block_size is 8.
          2. For each qubit (block):
             - Encode the first sub-block (first 3 features) by applying RY (angle = alpha1 * feature) followed by RZ (angle = beta1 * feature).
             - Encode the second sub-block (next 3 features) using RY (alpha2 scaling) then RZ (beta2 scaling).
             - Encode the third sub-block (remaining features, expected to be 2 features) using RY (alpha3 scaling) then RZ (beta3 scaling).
          3. Apply a cyclic ring entanglement layer via CNOT gates that connect each qubit to its immediate neighbor in a closed loop.
          4. Apply a ladder entanglement layer. For even number of qubits, qubits are paired as two rows (e.g., 0 with n_qubits/2, etc.).
             For odd number, adjacent pairs are entangled.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        
        Raises:
            ValueError: If the input dimension is not divisible by the number of qubits or if the block size is too small.
        """
        input_dim = x.shape[0]
        if input_dim % self.n_qubits != 0:
            raise ValueError(f"Input feature dimension {input_dim} is not divisible by the number of qubits {self.n_qubits}.")

        block_size = input_dim // self.n_qubits
        # For triple sub-block encoding, we assume the following partitioning:
        # - Sub-block 1: first 3 features
        # - Sub-block 2: next 3 features
        # - Sub-block 3: remaining features (block_size - 6)
        if block_size < 6:
            raise ValueError(f"Block size {block_size} is too small for triple sub-block encoding. Must be at least 6.")
        sub_block1_size = 3
        sub_block2_size = 3
        sub_block3_size = block_size - (sub_block1_size + sub_block2_size)

        # Repeat the encoding-entanglement layers L times
        for layer in range(self.L):
            # Local rotation encoding for each qubit
            for qubit in range(self.n_qubits):
                block_start = qubit * block_size

                # First sub-block encoding (features 1-3):
                for i in range(sub_block1_size):
                    feature_idx = block_start + i
                    angle_ry = self.alpha1 * x[feature_idx]
                    angle_rz = self.beta1 * x[feature_idx]
                    # Apply RY then RZ as per design
                    qml.RY(phi=angle_ry, wires=[qubit])
                    qml.RZ(phi=angle_rz, wires=[qubit])

                # Second sub-block encoding (features 4-6):
                for i in range(sub_block1_size, sub_block1_size + sub_block2_size):
                    feature_idx = block_start + i
                    angle_ry = self.alpha2 * x[feature_idx]
                    angle_rz = self.beta2 * x[feature_idx]
                    qml.RY(phi=angle_ry, wires=[qubit])
                    qml.RZ(phi=angle_rz, wires=[qubit])

                # Third sub-block encoding (remaining features):
                for i in range(sub_block1_size + sub_block2_size, block_size):
                    feature_idx = block_start + i
                    angle_ry = self.alpha3 * x[feature_idx]
                    angle_rz = self.beta3 * x[feature_idx]
                    qml.RY(phi=angle_ry, wires=[qubit])
                    qml.RZ(phi=angle_rz, wires=[qubit])

            # Hybrid entanglement layers
            # 1. Cyclic ring entanglement: Connect each qubit with its neighbor in a closed loop
            for qubit in range(self.n_qubits):
                target_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target_qubit])

            # 2. Ladder entanglement:
            # If the number of qubits is even, assume a two-row ladder structure (e.g., qubit 0 with n_qubits/2, etc.)
            if self.n_qubits % 2 == 0:
                half = self.n_qubits // 2
                for i in range(half):
                    qml.CNOT(wires=[i, i + half])
            else:
                # For odd number of qubits, connect adjacent pairs as a fallback
                for i in range(0, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[i, i + 1])
