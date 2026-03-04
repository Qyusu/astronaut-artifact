import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AugmentedLayeredRYRZCrossEntanglementMap(BaseFeatureMap):
    """Augmented Layered RY-RZ Cross Entanglement Map feature map.

    This feature map divides an 80-dimensional PCA-reduced input into 8 sequential groups,
    each corresponding to a distinct 10-qubit layer. In each layer, every qubit undergoes two fixed rotations:
      - An RY rotation with an angle equal to π times the corresponding feature value.
      - An RZ rotation with an angle equal to (π/2) times the same feature value.
    These rotations embed classical information along two axes.

    After the rotations, a cyclic entanglement is applied via CZ gates connecting adjacent qubits in a ring topology.
    Furthermore, after every two layers, the qubits are partitioned into two virtual groups (first half and second half)
    and cross-group entanglement is introduced by applying CZ gates between corresponding qubits from each group.
    This design captures both local and global correlations in the data.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, ry_multiplier: float = np.pi, rz_multiplier: float = np.pi/2) -> None:
        """Initialize the Augmented Layered RY-RZ Cross Entanglement Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers. Must be even. Defaults to 8.
            ry_multiplier (float, optional): Multiplier for the RY rotation angle. Defaults to π.
            rz_multiplier (float, optional): Multiplier for the RZ rotation angle. Defaults to π/2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.ry_multiplier: float = ry_multiplier
        self.rz_multiplier: float = rz_multiplier

        # Ensure the number of layers is even to allow pairing for cross-group entanglement
        if self.layers % 2 != 0:
            raise ValueError("The number of layers must be even for cross-group entanglement.")

        # Ensure that the number of qubits can be evenly split into two groups
        if self.n_qubits % 2 != 0:
            raise ValueError("The number of qubits must be even to partition into two groups for cross entanglement.")

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Augmented Layered RY-RZ Cross Entanglement Map.

        The input x is expected to be an array of length (layers * n_qubits) (typically 80 for 8 layers and 10 qubits).
        For each layer l, each qubit i undergoes an RY rotation with an angle of π * x[l*n_qubits + i] followed by an
        RZ rotation with an angle of (π/2) * x[l*n_qubits + i]. Subsequently, cyclic CZ gates are applied to entangle
        adjacent qubits. After every two layers, a cross-group entanglement step is performed by partitioning the
        qubits into two groups (first half and second half) and applying CZ gates between corresponding qubits.

        Args:
            x (np.ndarray): Input feature vector of length (layers * n_qubits).
        """
        expected_length = self.layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector length must be {expected_length}, got {len(x)}.")

        # Number of 2-layer groups
        num_groups = self.layers // 2

        for m in range(num_groups):
            # Apply cross-group entanglement between the two virtual groups defined by splitting the qubits
            half = self.n_qubits // 2
            for i in range(half):
                # Connect qubit i (first group) with qubit i+half (second group)
                qml.CZ(wires=[i, i + half])

            # Process the two layers in the current group
            for l in [2 * m, 2 * m + 1]:
                # Apply per-qubit rotations for layer l
                for qubit in range(self.n_qubits):
                    feature_index = l * self.n_qubits + qubit
                    feature_value = x[feature_index]
                    # RY rotation: angle = π * feature_value
                    qml.RY(phi=self.ry_multiplier * feature_value, wires=[qubit])
                    # RZ rotation: angle = (π/2) * feature_value
                    qml.RZ(phi=self.rz_multiplier * feature_value, wires=[qubit])

                # Apply cyclic entanglement: CZ gates in a ring topology
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
