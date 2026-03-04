import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TwoLayerUniformFeatureMap(BaseFeatureMap):
    """Two-Layer Uniform Feature Map.

    This feature map splits 80 input features into two equal groups of 40 features each. In the first layer, 
    features are distributed among the qubits using a modulo-based assignment; for example, on a 10-qubit device,
    features at indices 0, 10, 20, and 30 (in 0-indexed notation) are encoded on qubit 0, features at indices 1, 11, 21,
    and 31 on qubit 1, and so on. Each qubit undergoes a series of rotations with angles given by θ = π · x, 
    following a fixed cyclic sequence of gates: Rz, Rx, Ry (with the pattern repeating as needed).

    After the first encoding layer, a ring of CNOT gates is applied to create entanglement among neighboring qubits
    (with periodic boundary conditions). The second layer mirrors this encoding process using the remaining 40 features.

    Overall, the circuit is constructed as follows:
      U(x) = U_ent^(2) · U_layer^(2)(x) · U_ent^(1) · U_layer^(1)(x),
    where for each layer l ∈ {1, 2} and each qubit q the unitary encoding is:
      U_q^(l)(x) = ∏_(r=0)^(n-1) R_gate(π · x[index]),
    with index = q + r · n_qubits for the first layer and index = (total_features/2) + q + r · n_qubits for the second layer,
    and where the rotation gate is chosen according to r mod 3 (Rz for 0, Rx for 1, and Ry for 2).
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Two-Layer Uniform Feature Map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of the number of qubits,
                            this implementation assumes that half of the total features (i.e., 40 features) are
                            evenly distributed among the qubits.
            total_features (int, optional): Total number of features. Default is 80.

        Raises:
            ValueError: If total_features is not even or if 40 is not evenly divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        if total_features % 2 != 0:
            raise ValueError("Total features must be even for a two-layer feature map.")

        half_features: int = total_features // 2  # Each layer uses half of the features
        if half_features % n_qubits != 0:
            raise ValueError("Half of the total features must be evenly divisible by the number of qubits.")

        # Number of rotations per qubit in each layer
        self.n_rotations_per_layer: int = half_features // n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Two-Layer Uniform Feature Map.

        The circuit consists of two layers of feature encoding. In each layer, features are assigned to qubits
        based on a modulo rule, and each qubit undergoes a series of rotations in a cyclic order (Rz, Rx, Ry, ...)
        with angles computed as θ = π · x[index]. After each encoding layer, a ring of CNOT gates is applied
        to entangle the qubits with their nearest neighbors (with periodic boundary conditions).

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # --- First Layer Encoding ---
        # For the first layer, features indices 0 to (total_features/2 - 1) (i.e. 0-39) are used.
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations_per_layer):
                feature_index: int = qubit + r * self.n_qubits  # 0-indexed assignment for first layer
                angle: float = np.pi * x[feature_index]
                # Apply rotations in cyclic order: Rz, Rx, Ry, ...
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # Apply entanglement after the first layer: ring of CNOT gates
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # --- Second Layer Encoding ---
        # For the second layer, features indices total_features/2 to total_features - 1 (i.e. 40-79) are used.
        base_index: int = self.total_features // 2
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations_per_layer):
                feature_index: int = base_index + qubit + r * self.n_qubits
                angle: float = np.pi * x[feature_index]
                # Apply rotations in the same cyclic order
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # Apply entanglement after the second layer: ring of CNOT gates
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
