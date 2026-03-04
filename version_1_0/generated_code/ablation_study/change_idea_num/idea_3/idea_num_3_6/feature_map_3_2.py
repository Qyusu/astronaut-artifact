import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiaxialFeatureMapWithPairwiseEntanglement(BaseFeatureMap):
    """Biaxial Feature Map with Pairwise Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a given number of qubits
    (default: 10). The input is uniformly partitioned into 4 layers, each contributing 20 features. In every layer, each
    qubit is sequentially rotated by an RX gate followed by an RY gate, with the rotation angles computed as
    scaling_factor * feature_value (with the default scaling_factor being π). The first 10 features of each layer
    determine the RX rotations and the next 10 features determine the RY rotations. After these rotations, a fixed
    pairwise entanglement is applied in a ring topology: each qubit j is entangled with qubit (j+1 mod n_qubits) via a
    CNOT gate. The resulting circuit defines the quantum embedding with the kernel
    K(x, x') = |⟨Φ(x)|Φ(x')⟩|², designed to be both hardware-efficient and resilient against noise.

    Hyperparameters:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factor (float): Factor to scale the rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Biaxial Feature Map with Pairwise Entanglement.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, so that 4 * 20 = 80 features are used).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Creates the quantum circuit for the Biaxial Feature Map with Pairwise Entanglement.

        The 80-dimensional input feature vector is divided into 4 layers. In each layer, the first 10 features (of
        20) encode RX rotations and the subsequent 10 features encode RY rotations on each of the 10 qubits, with
        each rotation angle given by scaling_factor * feature_value (typically π * feature). After these rotations,
        a pairwise entanglement is applied in a ring topology: each qubit j becomes the control for a CNOT gate
        targeting qubit (j+1) mod n_qubits, effectively mixing neighboring qubit information.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per qubit) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Process each layer
        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2

            # Apply RX rotations using the first 10 features of the layer
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])

            # Apply RY rotations using the next 10 features of the layer
            for qubit in range(self.n_qubits):
                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

            # Apply pairwise entanglement in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
