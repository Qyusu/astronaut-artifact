import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual Alternating with Fully-Connected Entanglement Sublayer Feature Map.

    This feature map partitions an 80-dimensional normalized PCA input into 10 groups (one per qubit),
    where each group contains 8 features. In the first encoding layer, each qubit undergoes an RY rotation
    followed by an RZ rotation with angles set to π multiplied by the corresponding input feature, achieving
    robust phase encoding. A subsequent ring entanglement layer applies controlled-Z (CZ) gates between adjacent
    qubits (in a cyclic arrangement) to capture local correlations.

    To enhance global amplitude mixing, a fully-connected entanglement sublayer is introduced, where CZ gates
    are applied between every pair of qubits. Then, the second encoding layer is applied in reverse order
    (RZ then RY) with rotation angles scaled by 3π/4 to temper the phase accumulation, creating a complementary
    state representation. Finally, a cross entanglement layer connecting diametrically opposed qubits further
    solidifies global correlations, enhancing the expressiveness of the quantum kernel for QSVM classification.

    Note:
        - The input feature vector x is expected to be of dimension 80 (or more generally, a multiple of n_qubits).
        - For the cross entanglement layer to work, an even number of qubits is required.
    """

    def __init__(self, n_qubits: int, first_scale: float = np.pi, second_scale: float = (3 * np.pi) / 4) -> None:
        """
        Initialize the Dual Alternating with Fully-Connected Entanglement Sublayer feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits is typically 10.
            first_scale (float, optional): Scaling factor for the first encoding stage. Defaults to π.
            second_scale (float, optional): Scaling factor for the second encoding stage. Defaults to 3π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.first_scale: float = first_scale
        self.second_scale: float = second_scale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dual Alternating with Fully-Connected Entanglement Sublayer feature map.

        The circuit comprises the following stages:
          1. First Encoding Layer:
             Each qubit undergoes an RY rotation followed by an RZ rotation, with angles given by π * x, where x
             is the corresponding input feature. The input vector is partitioned into segments assigned to each qubit.
          2. Ring Entanglement Layer:
             Controlled-Z (CZ) gates are applied between adjacent qubits in a cyclic (ring) topology.
          3. Fully-Connected Entanglement Sublayer:
             CZ gates are applied between every pair of qubits to promote global entanglement.
          4. Second Encoding Layer:
             Each qubit is re-encoded in reverse order (RZ then RY) with rotation angles scaled by 3π/4.
          5. Cross Entanglement Layer:
             CZ gates are applied between diametrically opposed qubits to further enforce global correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,) with values in the range [0, 1].
        """
        total_features: int = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} is not divisible by the number of qubits {self.n_qubits}.")
        segment_length: int = total_features // self.n_qubits

        # --- First Encoding Layer ---
        # For each qubit, apply an RY then an RZ rotation with an angle of (π * feature)
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                angle: float = self.first_scale * feature
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])

        # --- Ring Entanglement Layer ---
        # Apply CZ gates between adjacent qubits in a cyclic ring topology
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Fully-Connected Entanglement Sublayer ---
        # Apply CZ gates between every pair of qubits to enhance global amplitude mixing
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # --- Second Encoding Layer ---
        # For each qubit, re-encode using an RZ followed by an RY rotation with an angle of (3π/4 * feature)
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                angle: float = self.second_scale * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])

        # --- Cross Entanglement Layer ---
        # Connect diametrically opposed qubits (requires an even number of qubits)
        if self.n_qubits % 2 != 0:
            raise ValueError("Cross entanglement layer requires an even number of qubits.")
        half: int = self.n_qubits // 2
        for qubit in range(half):
            qml.CZ(wires=[qubit, qubit + half])
