import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Double Sub-Block Encoding with Cyclic Ring Entanglement Feature Map.

    This feature map is designed for an 80-dimensional PCA-reduced dataset that is evenly split into blocks mapped
    onto qubits. For a 10-qubit simulator, the input is divided into 10 blocks of 8 features each.
    Each block is further subdivided into two sub-blocks (first 4 features and last 4 features).
    The first sub-block undergoes a series of RZ and RY rotations with scaling factors beta1 and alpha1,
    respectively, while the second sub-block uses scaling factors beta2 and alpha2 for its rotations.
    After the local encoding, a cyclic ring entanglement layer is applied using CNOT gates connecting each qubit
    to its neighbor in a closed loop.

    The circuit implements the following formula:

        |Φ(x)⟩ = E_ring ⨂(i = 1 to 10) [ (∏(j=1 to 4) R_z(β₁·x_(8(i-1)+j)) R_y(α₁·x_(8(i-1)+j)))
                                        (∏(k=5 to 8) R_z(β₂·x_(8(i-1)+k)) R_y(α₂·x_(8(i-1)+k))) ] |0⟩^(⊗10)

    where E_ring denotes the cyclic ring entanglement layer and the rotations encode the classical data locally.
    """

    def __init__(self, n_qubits: int, 
                 alpha1: float = 1.0, beta1: float = 1.0, 
                 alpha2: float = 1.0, beta2: float = 1.0) -> None:
        """
        Initialize the Double Sub-Block Encoding with Cyclic Ring Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The input 80-dimensional vector is evenly split among them.
            alpha1 (float, optional): Scaling factor for RY rotations in the first sub-block. Defaults to 1.0.
            beta1 (float, optional): Scaling factor for RZ rotations in the first sub-block. Defaults to 1.0.
            alpha2 (float, optional): Scaling factor for RY rotations in the second sub-block. Defaults to 1.0.
            beta2 (float, optional): Scaling factor for RZ rotations in the second sub-block. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.beta1: float = beta1
        self.alpha2: float = alpha2
        self.beta2: float = beta2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Double Sub-Block Encoding with Cyclic Ring Entanglement feature map.
        
        The procedure is as follows:
          1. Divide the input 80-dimensional feature vector evenly among n_qubits qubits.
          2. For each qubit, split its block of features (of size 8) into two sub-blocks:
             - First sub-block (first 4 features): Apply RZ(β₁ * x) followed by RY(α₁ * x) for each feature.
             - Second sub-block (last 4 features): Apply RZ(β₂ * x) followed by RY(α₂ * x) for each feature.
          3. Apply a cyclic ring entanglement layer by connecting each qubit to its neighbor using a CNOT gate.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).

        Raises:
            ValueError: If the input dimension is not divisible by the number of qubits or if the
                        block size is not even (to allow equal subdivision into two sub-blocks).
        """
        input_dim = x.shape[0]
        if input_dim % self.n_qubits != 0:
            raise ValueError(f"Input feature dimension {input_dim} is not divisible by the number of qubits {self.n_qubits}.")

        block_size = input_dim // self.n_qubits
        if block_size % 2 != 0:
            raise ValueError(f"Block size {block_size} must be even to split into two equal sub-blocks.")

        sub_block_size = block_size // 2  # should be 4 for 80-dim input with 10 qubits

        # Local encoding for each qubit
        for qubit in range(self.n_qubits):
            block_start = qubit * block_size
            
            # Encode first sub-block using scaling factors alpha1 and beta1 (features 1 to 4)
            for i in range(sub_block_size):
                feature_idx = block_start + i
                angle_rz = self.beta1 * x[feature_idx]
                angle_ry = self.alpha1 * x[feature_idx]
                qml.RZ(phi=angle_rz, wires=[qubit])
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Encode second sub-block using scaling factors alpha2 and beta2 (features 5 to 8)
            for i in range(sub_block_size, block_size):
                feature_idx = block_start + i
                angle_rz = self.beta2 * x[feature_idx]
                angle_ry = self.alpha2 * x[feature_idx]
                qml.RZ(phi=angle_rz, wires=[qubit])
                qml.RY(phi=angle_ry, wires=[qubit])
        
        # Apply cyclic ring entanglement: Connect each qubit to the next in a closed-loop configuration
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
