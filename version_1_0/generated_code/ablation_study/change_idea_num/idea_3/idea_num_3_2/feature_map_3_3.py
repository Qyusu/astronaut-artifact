import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformDoubleEntanglementRotationMap(BaseFeatureMap):
    """Uniform Double Entanglement Rotation Map feature map.

    This feature map uniformly partitions the 80 input features into 8 layers, each containing 10 features.
    In each layer, every qubit undergoes two sequential rotations: an R_z rotation followed by an R_x rotation,
    with rotation angles computed as π multiplied by the corresponding (pre-normalized) feature value.

    After the local rotations, the circuit implements a two-stage entanglement process:
      1. A first ring entanglement is applied using a cyclic pattern of CNOT gates.
      2. A fixed permutation operator is then applied to reorder the qubits (implemented here via a reversal
         permutation using SWAP gates).
      3. A second ring entanglement is applied to further mix the quantum information.

    This design maintains a strictly linear, non-trainable encoding scheme that is hardware-efficient and robust
    for QSVM tasks.

    Hyperparameters:
        n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """Initialize the Uniform Double Entanglement Rotation Map feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers: int = 80 // self.n_qubits  # Expected number of layers, e.g., 8 layers for 10 qubits
        self.feature_scale: float = np.pi  # Scaling factor for rotation angles

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Double Entanglement Rotation Map feature map.

        The input vector x (of shape (80,)) is partitioned uniformly into self.n_layers layers.
        In each layer l, each qubit q is rotated with R_z and R_x gates using angles computed as:
            angle = π * x[layer * n_qubits + q]
        After the rotations in the layer, the following entanglement steps are applied in order:
            1. A first ring entanglement using cyclic CNOT gates.
            2. A fixed permutation operator P is applied to reorder qubits.
            3. A second ring entanglement is applied via cyclic CNOT gates.

        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Process each layer sequentially
        for layer in range(self.n_layers):
            # Apply local rotations for each qubit
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                angle = self.feature_scale * x[feature_index]
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)

            # First entanglement: ring topology using CNOT gates
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])

            # Apply fixed permutation operator
            self._apply_permutation_operator()

            # Second entanglement: another ring topology using CNOT gates
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])

    def _apply_permutation_operator(self) -> None:
        """Apply a fixed permutation operator to reorder qubits.

        This implementation applies a reversal permutation by swapping qubit i with qubit (n_qubits - i - 1).
        Such a permutation is symmetric and helps redistribute quantum information uniformly.
        """
        for i in range(self.n_qubits // 2):
            target = self.n_qubits - i - 1
            qml.SWAP(wires=[i, target])
