import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Seed feature map class implementing the Disjoint Block-Rotation with Cyclic Ring Entanglement.

    This feature map divides the 80-dimensional PCA-reduced MNIST vector into non-overlapping blocks, one per qubit.
    For each qubit, the corresponding block (of size 8 when n_qubits=10) is used to sequentially apply a R_y rotation
    followed by a R_z rotation for each feature with fixed scaling constants alpha and beta. 

    After local rotations are applied on all qubits, a cyclic ring entanglement layer is executed using CNOT gates to
    connect each qubit to its neighbor in a ring topology. This entire structure is repeated for L layers to enhance
    expressivity.

    The circuit construction is given by:
        |Φ(x)⟩ = (∏_{l=1}^{L} E_ring  ⊗_{i=1}^{n_qubits} ∏_{j=1}^{block_size} [ R_y(α * x_{i*block_size+j})
                  R_z(β * x_{i*block_size+j}) ]) |0⟩^{⊗ n_qubits}
    where block_size = 80 / n_qubits (expected to be 8 for a 10-qubit device).
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0, L: int = 1) -> None:
        """
        Initialize the Seed feature map class.

        Args:
            n_qubits (int): Number of qubits. Although the design is generic, the standard use is with 10 qubits.
            alpha (float, optional): Fixed scaling constant for the R_y rotations. Defaults to 1.0.
            beta (float, optional): Fixed scaling constant for the R_z rotations. Defaults to 1.0.
            L (int, optional): Number of repeated layers of the disjoint block rotations followed by cyclic entanglement. Defaults to 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.L: int = L

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        The circuit performs the following steps for each of the L layers:
          1. Divide the 80-dimensional input into n_qubits non-overlapping blocks. 
             (Each block has block_size = len(x) / n_qubits features; expected block_size is 8 for a standard 80-D input with 10 qubits.)
          2. For each qubit, apply a series of local rotations where for each feature in its block a R_y rotation
             with angle (alpha * feature) is applied, followed by a R_z rotation with angle (beta * feature).
          3. Apply a cyclic ring entanglement layer using CNOT gates connecting each qubit to its neighbor,
             with the last qubit connecting back to the first qubit.

        Args:
            x (np.ndarray): Input data vector of shape (80,).

        Raises:
            ValueError: If the input feature dimension is not divisible by the number of qubits.
        """
        input_dim = x.shape[0]
        if input_dim % self.n_qubits != 0:
            raise ValueError(f"Input feature dimension {input_dim} is not divisible by the number of qubits {self.n_qubits}.")

        block_size = input_dim // self.n_qubits

        # Repeat the structure for L layers
        for layer in range(self.L):
            # Local rotations for each qubit using its corresponding block of features
            for qubit in range(self.n_qubits):
                # For each feature in the block assigned to this qubit
                for j in range(block_size):
                    feature_index = qubit * block_size + j
                    # Calculate scaled rotation angles
                    angle_ry = self.alpha * x[feature_index]
                    angle_rz = self.beta * x[feature_index]

                    # Apply R_y rotation followed by R_z rotation on qubit 'qubit'
                    qml.RY(phi=angle_ry, wires=[qubit])
                    qml.RZ(phi=angle_rz, wires=[qubit])

            # Cyclic ring entanglement layer: connect each qubit to its neighbor in a ring structure
            for qubit in range(self.n_qubits):
                target_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target_qubit])
