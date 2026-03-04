import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Two-Layer Disjoint Block Encoding with Hybrid Cyclic-Star Entanglement Feature Map.

    This feature map partitions the 80-dimensional input (obtained via PCA reduction) into 10 disjoint
    blocks, with each qubit receiving a dedicated subset of 8 features. For each qubit i, a local encoding
    is performed by applying a sequence of rotations: an RZ gate with an angle scaled by a pre-calibrated factor
    beta_i, followed by an RY gate with an angle scaled by a pre-calibrated factor alpha_i. This constitutes
    the disjoint block encoding. Subsequently, two entanglement operations are applied in each layer:
      (i) a cyclic ring entanglement via CNOT gates connecting each qubit to its neighbor in a closed loop, and
     (ii) a star entanglement where a designated central qubit (rotating with the layer index) acts as the hub
          interacting with all other qubits via CNOT gates.

    The entire procedure can be repeated for L layers to allow for hierarchical feature extraction while maintaining
    a shallow circuit depth suitable for NISQ devices.

    The circuit implements the following formula:
      |Φ(x)⟩ = (∏_{l=1}^{L} U_star U_ring ⨂_{i=1}^{N} ∏_{j=1}^{block_size} RZ(β_i * x_{8(i-1)+j}) RY(α_i * x_{8(i-1)+j})) |0⟩^{⊗N}
    where N is the number of qubits, block_size is the number of features per qubit (e.g. 8 for a 10-qubit simulator),
    and U_ring and U_star denote the cyclic ring and star entanglement operators, respectively.
    """

    def __init__(self, n_qubits: int, L: int = 2, alpha_vals: list = None, beta_vals: list = None) -> None:
        """
        Initialize the Two-Layer Disjoint Block Encoding with Hybrid Cyclic-Star Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits to encode data on.
            L (int, optional): Number of layers of encoding and entanglement. Defaults to 2.
            alpha_vals (list, optional): Pre-calibrated scaling factors for RY rotations for each qubit.
                                         Must be of length n_qubits. Defaults to a list of 1.0.
            beta_vals (list, optional): Pre-calibrated scaling factors for RZ rotations for each qubit.\n                                         Must be of length n_qubits. Defaults to a list of 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L

        # If no pre-calibrated factors are provided, default to 1.0 for all qubits
        if alpha_vals is None:
            self.alpha_vals = [1.0] * n_qubits
        else:
            if len(alpha_vals) != n_qubits:
                raise ValueError(f"alpha_vals must be of length {n_qubits}")
            self.alpha_vals = alpha_vals

        if beta_vals is None:
            self.beta_vals = [1.0] * n_qubits
        else:
            if len(beta_vals) != n_qubits:
                raise ValueError(f"beta_vals must be of length {n_qubits}")
            self.beta_vals = beta_vals

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Two-Layer Disjoint Block Encoding with Hybrid Cyclic-Star Entanglement feature map.

        The circuit performs the following steps for each layer (l = 0, ..., L-1):
          1. Partition the input x (of dimension 80) into n_qubits disjoint blocks. For a 10-qubit simulator,
             each block contains 8 features.
          2. For each qubit i, perform the local encoding by sequentially applying an RZ gate with angle
             (beta_vals[i] * feature_value) followed by an RY gate with angle (alpha_vals[i] * feature_value)
             for each feature in the corresponding block.
          3. Apply a cyclic ring entanglement layer across all qubits using CNOT gates in a closed loop.
          4. Apply a star entanglement layer wherein a central qubit (rotating with the layer index) acts as the hub
             and entangles with all other qubits via CNOT gates.

        Args:
            x (np.ndarray): An 80-dimensional input feature vector.

        Raises:
            ValueError: If the input dimension is not divisible by the number of qubits.
        """
        input_dim = x.shape[0]
        if input_dim % self.n_qubits != 0:
            raise ValueError(f"Input feature dimension {input_dim} is not divisible by the number of qubits {self.n_qubits}.")

        block_size = input_dim // self.n_qubits

        # Repeat the encoding and entanglement for L layers
        for layer in range(self.L):
            # Local disjoint block encoding
            for qubit in range(self.n_qubits):
                block_start = qubit * block_size
                for j in range(block_size):
                    feature_index = block_start + j
                    # Apply RZ rotation scaled by beta for qubit 'qubit'
                    angle_rz = self.beta_vals[qubit] * x[feature_index]
                    qml.RZ(phi=angle_rz, wires=[qubit])
                    # Apply RY rotation scaled by alpha for qubit 'qubit'
                    angle_ry = self.alpha_vals[qubit] * x[feature_index]
                    qml.RY(phi=angle_ry, wires=[qubit])

            # Cyclic ring entanglement: connect each qubit to its neighbor in a closed loop
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # Star entanglement: choose a central qubit that rotates with the layer index
            central_qubit = layer % self.n_qubits
            for qubit in range(self.n_qubits):
                if qubit != central_qubit:
                    qml.CNOT(wires=[central_qubit, qubit])
