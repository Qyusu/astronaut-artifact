import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# New imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Alternating-Layer Encoding with Granular Scaling and Alternating Entanglement Feature Map.

    This feature map partitions an 80-dimensional input vector (obtained after PCA) into 10 disjoint blocks,
    one per qubit. For each qubit, the input block of 8 features is used to apply rotations with fixed scaling
    factors (alpha and beta) determined from classical robust statistical measures. The encoding
    is applied across multiple alternating layers. In odd layers, each qubit undergoes an RY rotation
    followed by an RZ rotation, after which a cyclic ring entanglement (implemented via CNOT gates between
    adjacent qubits in a closed loop) is applied. In even layers, the rotation order is reversed (RZ then RY)
    along with a star entanglement, where a designated central qubit entangles with all others.

    The overall circuit implements:

        |Φ(x)⟩ = (∏_{l=1}^{L} U_ent^(l) ⨂_{i=1}^{10} ∏_{j=1}^{8}
                  [ RY(α_i * x_{8(i-1)+j}) RZ(β_i * x_{8(i-1)+j}) if l odd, else RZ(β_i * x_{8(i-1)+j}) RY(α_i * x_{8(i-1)+j}) ] ) |0⟩^{⊗10}

    with U_ent^(l) being the entanglement operator with a cyclic ring structure for odd layers and a star structure
    for even layers.
    """

    def __init__(self, n_qubits: int, n_layers: int = 2, alpha_vals: list = None, beta_vals: list = None) -> None:
        """
        Initialize the Alternating-Layer Encoding with Granular Scaling and Alternating Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should divide 80 evenly (e.g., 10).
            n_layers (int, optional): Number of alternating layers to apply. Defaults to 2.
            alpha_vals (list, optional): Scaling factors for RY rotations per qubit. Defaults to [1.0] * n_qubits.
            beta_vals (list, optional): Scaling factors for RZ rotations per qubit. Defaults to [1.0] * n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        if alpha_vals is None:
            self.alpha_vals = [1.0] * n_qubits
        else:
            if len(alpha_vals) != n_qubits:
                raise ValueError(f"alpha_vals must have length {n_qubits}")
            self.alpha_vals = alpha_vals

        if beta_vals is None:
            self.beta_vals = [1.0] * n_qubits
        else:
            if len(beta_vals) != n_qubits:
                raise ValueError(f"beta_vals must have length {n_qubits}")
            self.beta_vals = beta_vals

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Alternating-Layer Encoding with Granular Scaling and Alternating Entanglement.

        The circuit performs the following steps for L layers:
          1. Partition the input x (80-dimensional) into n_qubits disjoint blocks (each of size 80/n_qubits, e.g., 8).
          2. For each layer l and each qubit i:
             - If l is odd:
                 * For each feature in the block, apply RY (angle = alpha_vals[i]*feature) followed by RZ (angle = beta_vals[i]*feature).
             - If l is even:
                 * For each feature in the block, apply RZ (angle = beta_vals[i]*feature) followed by RY (angle = alpha_vals[i]*feature).
          3. After the rotations in each layer, apply an entanglement layer:
             - In odd layers: implement cyclic ring entanglement via CNOTs between adjacent qubits (and connecting the last to the first).
             - In even layers: implement star entanglement using a designated central qubit which entangles with all others via CNOTs.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).

        Raises:
            ValueError: If the input dimension is not divisible by the number of qubits.
        """
        input_dim = x.shape[0]
        if input_dim % self.n_qubits != 0:
            raise ValueError(f"Input feature dimension {input_dim} is not divisible by the number of qubits {self.n_qubits}.")
        block_size = input_dim // self.n_qubits

        # Apply L layers of alternating encoding and entanglement
        for layer in range(1, self.n_layers + 1):
            # Local encoding for each qubit
            for qubit in range(self.n_qubits):
                block_start = qubit * block_size
                for j in range(block_size):
                    feature_index = block_start + j
                    # Odd layer: RY followed by RZ
                    if layer % 2 == 1:
                        angle_ry = self.alpha_vals[qubit] * x[feature_index]
                        qml.RY(phi=angle_ry, wires=[qubit])
                        angle_rz = self.beta_vals[qubit] * x[feature_index]
                        qml.RZ(phi=angle_rz, wires=[qubit])
                    # Even layer: RZ followed by RY
                    else:
                        angle_rz = self.beta_vals[qubit] * x[feature_index]
                        qml.RZ(phi=angle_rz, wires=[qubit])
                        angle_ry = self.alpha_vals[qubit] * x[feature_index]
                        qml.RY(phi=angle_ry, wires=[qubit])

            # Entanglement layer
            if layer % 2 == 1:
                # Odd layer: Cyclic ring entanglement using CNOT gates between adjacent qubits in a ring
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                # Complete the ring: connect last qubit to first
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Even layer: Star entanglement using a designated central qubit entangled with all others
                center = self.n_qubits // 2  # designate the central qubit
                for i in range(self.n_qubits):
                    if i != center:
                        qml.CNOT(wires=[center, i])
