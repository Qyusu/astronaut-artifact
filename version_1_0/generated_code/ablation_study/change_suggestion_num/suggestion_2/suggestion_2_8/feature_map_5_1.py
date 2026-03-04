import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingCycleHybridStarRingFeatureMap(BaseFeatureMap):
    """
    Alternating Cycle Hybrid Star-Ring Feature Map

    This feature map implements a two-cycle encoding strategy over an 80-dimensional input vector.
    The input is distributed to the qubits using a modulo-based cyclic assignment that preserves the
    ordering of features. For each feature index i (0-indexed), it is assigned to qubit q via:
        q = i mod Q,
    and its position on that qubit is given by p = floor(i / Q) + 1 (using 1-indexing for decision logic).

    In Cycle 1, each qubit applies a sequence of rotations in the order [Rz, Rx, Ry] depending on p:
        - if (p mod 3) == 1: apply Rz
        - if (p mod 3) == 2: apply Rx
        - if (p mod 3) == 0: apply RY
    with rotation angles computed as: angle = scaling_factor * π * x[i].

    After the per-qubit rotations, a ring entanglement layer is applied using CNOT gates connecting qubit q
    to qubit (q+1) mod Q.

    In Cycle 2, the rotation order is alternated to [Rx, Rz, Ry]:
        - if (p mod 3) == 1: apply RX
        - if (p mod 3) == 2: apply RZ
        - if (p mod 3) == 0: apply RY
    Following these rotations, a hybrid entanglement layer is applied composed of:
      1. A star connectivity layer using qubit 0 as the hub (i.e., applying CNOT from qubit 0 to every other qubit),
      2. A subsequent ring entanglement layer connecting adjacent qubits in a circular fashion.

    The overall unitary is given by:
      U(x) = U_ring^(2) · U_star · (⊗_q U_q^(2)(x)) · U_ring^(1) · (⊗_q U_q^(1)(x))
    and the corresponding kernel is computed as the squared magnitude of the inner product between the output states.

    Note:
      - It is assumed that the input x is an 80-dimensional NumPy array with values in [0, 1].
      - The scaling_factor (k) is provided as a hyperparameter to adjust the rotation angles.
    """
    
    def __init__(self, n_qubits: int, scaling_factor: float = 1.0) -> None:
        """Initialize the Alternating Cycle Hybrid Star-Ring Feature Map.

        Args:
            n_qubits (int): The number of qubits in the system.
            scaling_factor (float, optional): A constant scaling factor for rotation angles (default: 1.0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling_factor: float = scaling_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternating Cycle Hybrid Star-Ring Feature Map.

        The 80-dimensional input x is assigned to the qubits using a cyclic modulo assignment. For each feature index i
        (0-indexed), the qubit assignment is given by:
            qubit = i mod n_qubits
        and its position on that qubit by:
            p = floor(i / n_qubits) + 1  (using 1-indexing for rotation decision).

        Cycle 1:
            - Each qubit applies rotations in the sequence [Rz, Rx, Ry] based on the value of (p mod 3):
                * If (p mod 3) == 1: apply RZ
                * If (p mod 3) == 2: apply RX
                * If (p mod 3) == 0: apply RY
              with angle = scaling_factor * π * x[i].
            - A ring entanglement layer is then applied via CNOT gates connecting qubit q to qubit ((q + 1) mod n_qubits).

        Cycle 2:
            - Each qubit applies rotations with an alternated order [RX, RZ, RY] according to (p mod 3):
                * If (p mod 3) == 1: apply RX
                * If (p mod 3) == 2: apply RZ
                * If (p mod 3) == 0: apply RY
            - A hybrid entanglement layer is applied, first a star connectivity layer using qubit 0 as the hub
              (CNOT from qubit 0 to all other qubits), followed by a ring entanglement layer as before.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        n_features: int = x.shape[0]  # Expected to be 80

        # -------- Cycle 1: Per-Qubit Rotations --------
        # Each feature i is assigned to qubit (i mod n_qubits) with position p = floor(i/n_qubits) + 1.
        for qubit in range(self.n_qubits):
            p: int = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx: int = qubit + p * self.n_qubits
                angle: float = self.scaling_factor * np.pi * x[idx]
                position: int = p + 1  # Using 1-indexed position for modulo decision
                if position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RX(phi=angle, wires=[qubit])
                elif position % 3 == 0:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1

        # -------- Cycle 1: Ring Entanglement Layer --------
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # -------- Cycle 2: Per-Qubit Rotations with Alternating Order --------
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                angle = self.scaling_factor * np.pi * x[idx]
                position = p + 1  # 1-indexed
                if position % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 0:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1

        # -------- Cycle 2: Hybrid Entanglement Layer --------
        # First, apply star connectivity using qubit 0 as the hub
        for qubit in range(1, self.n_qubits):
            qml.CNOT(wires=[0, qubit])

        # Then, apply ring entanglement connectivity
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
