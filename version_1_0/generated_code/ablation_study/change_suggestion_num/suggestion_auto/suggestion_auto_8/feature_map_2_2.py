import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LayeredCyclicPermutationFeatureMap(BaseFeatureMap):
    """Layered Cyclic Permutation Feature Map.

    This feature map allocates the 80-dimensional PCA-reduced features to qubits in a round-robin
    manner using a modulo operation, and applies three encoding layers with cyclic permutations
    of single-qubit rotations. The rotation angles are given by θ = π * x. Interleaved between
    the encoding layers are three distinct entanglement stages: a conventional ring of CNOT gates,
    a star configuration connecting a central qubit to all others, and a selective pairwise
    entangling stage. The overall circuit is constructed as:

        U(x) = U_ent^(3) * U_layer^(3)(x) * U_ent^(2) * U_layer^(2)(x) * U_ent^(1) * U_layer^(1)(x)

    where each U_layer^(l)(x) applies single-qubit rotations in a cyclic order determined by the layer.

    Args:
        BaseFeatureMap: Base class for quantum feature maps.
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Layered Cyclic Permutation Feature Map.

        Args:
            n_qubits (int): Number of qubits. The design is independent of qubit count, but the
                            execution will be on a 10-qubit simulator.
            total_features (int, optional): Total number of features (default 80).

        Raises:
            ValueError: If total_features is not divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        if total_features % n_qubits != 0:
            raise ValueError("Total number of features must be divisible by the number of qubits.")
        
        # Each qubit will be assigned an equal number of features
        self.features_per_qubit: int = total_features // n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Layered Cyclic Permutation Feature Map.

        The input data (80-dimensional PCA) is allocated to qubits in a round-robin fashion.
        The circuit comprises three encoding layers, each with a cyclic permutation of single-qubit
        rotation gates. Specifically, the rotation angles are computed as θ = π * x, where the
        feature index for qubit q at the k-th rotation is given by (q + k * n_qubits) mod total_features.
        The layers use the following rotation orders:
            - Layer 1: RZ, RX, RY
            - Layer 2: RX, RY, RZ
            - Layer 3: RY, RZ, RX
        Interleaved with these layers are three entanglement stages:
            1. A ring of CNOT gates connecting each qubit to its neighbor.
            2. A star configuration where a central qubit (qubit 0) is connected to all others.
            3. Selective pairwise entangling that couples qubits in adjacent pairs (e.g., (0,1), (2,3), ...).

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # ---------- Layer 1 Encoding: Rotation order = [RZ, RX, RY] ----------
        for qubit in range(self.n_qubits):
            for k in range(self.features_per_qubit):
                # Compute the feature index in a round-robin fashion
                feature_index: int = (qubit + k * self.n_qubits) % self.total_features
                angle: float = np.pi * x[feature_index]
                # Apply rotation in cyclic order: 0 -> RZ, 1 -> RX, 2 -> RY
                if k % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif k % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ---------- Entanglement Layer 1: Ring of CNOT gates ----------
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # ---------- Layer 2 Encoding: Rotation order = [RX, RY, RZ] ----------
        for qubit in range(self.n_qubits):
            for k in range(self.features_per_qubit):
                feature_index: int = (qubit + k * self.n_qubits) % self.total_features
                angle: float = np.pi * x[feature_index]
                # Apply rotation in cyclic order: 0 -> RX, 1 -> RY, 2 -> RZ
                if k % 3 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                elif k % 3 == 1:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])

        # ---------- Entanglement Layer 2: Star configuration ----------
        # Use qubit 0 as the central qubit and connect it to all other qubits
        for qubit in range(1, self.n_qubits):
            qml.CNOT(wires=[0, qubit])

        # ---------- Layer 3 Encoding: Rotation order = [RY, RZ, RX] ----------
        for qubit in range(self.n_qubits):
            for k in range(self.features_per_qubit):
                feature_index: int = (qubit + k * self.n_qubits) % self.total_features
                angle: float = np.pi * x[feature_index]
                # Apply rotation in cyclic order: 0 -> RY, 1 -> RZ, 2 -> RX
                if k % 3 == 0:
                    qml.RY(phi=angle, wires=[qubit])
                elif k % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])

        # ---------- Entanglement Layer 3: Selective Pairwise Entangling ----------
        # Pair qubits in adjacent pairs: (0,1), (2,3), etc.
        for qubit in range(0, self.n_qubits, 2):
            if qubit + 1 < self.n_qubits:
                qml.CNOT(wires=[qubit, qubit + 1])
