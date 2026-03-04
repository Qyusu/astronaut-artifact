import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TripleAlternatingCyclicStarFeatureMap(BaseFeatureMap):
    """
    Triple Alternating Cyclic Star Feature Map

    This feature map divides the quantum encoding into three cycles to enhance expressiveness.

    Cycle 1:
      - For each qubit, features assigned via modulo cyclic assignment are encoded with rotations in the order:
          [Rz, Rx, Ry] where for a given position p (starting at 1):
             if (p mod 3 == 1): apply Rz
             if (p mod 3 == 2): apply Rx
             if (p mod 3 == 0): apply RY
          with angle = scaling_factor * π * x[i].
      - Followed by a ring entanglement layer using CNOT gates connecting each qubit to its neighbor.

    Cycle 2:
      - Rotations are applied in the order [Rx, Rz, Ry] with the same angle formula, distributed per qubit as before.
      - Followed by another ring entanglement layer.

    Cycle 3:
      - Rotations are applied in the order [Rz, Ry, Rx] under the same cyclic assignment rule.
      - Instead of a ring entanglement, a star connectivity pattern is applied: a designated hub qubit (qubit 0 in 0-indexing) is used
        to entangle with all other qubits via CNOT gates.

    The full unitary operator is given by:
      U(x) = U_star (⊗_q U_q^(3)(x)) · U_ring^(2) (⊗_q U_q^(2)(x)) · U_ring^(1) (⊗_q U_q^(1)(x))
    and the kernel is computed as the squared magnitude of the inner product between output states.

    Note:
      - The input x is expected to be an 80-dimensional NumPy array with values normalized to [0, 1].
      - The rotation angles are computed as: angle = scaling_factor * π * x_value.
      - The modulo-based assignment maps feature index i to qubit (i mod Q) and position p = floor(i/Q) + 1.
    """

    def __init__(self, n_qubits: int, scaling_factor: float = 1.0) -> None:
        """Initialize the Triple Alternating Cyclic Star Feature Map.

        Args:
            n_qubits (int): Number of qubits available in the quantum circuit.
            scaling_factor (float): Scaling parameter (k) to adjust the rotation angles (default is 1.0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling_factor: float = scaling_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Triple Alternating Cyclic Star Feature Map.

        The 80-dimensional input x is assigned to the qubits using a cyclic modulo assignment. For each feature index i (0-indexed),
        the qubit is given by: qubit = i mod n_qubits and its position on that qubit is: p = floor(i/n_qubits) + 1.

        Cycle 1:
          - Apply rotations in the order [Rz, Rx, Ry] using the rule:
              if (p mod 3 == 1): use RZ
              if (p mod 3 == 2): use RX
              if (p mod 3 == 0): use RY
          - Then apply a ring entanglement layer connecting qubit q to (q+1) mod n_qubits.

        Cycle 2:
          - Apply rotations in the order [RX, RZ, RY] following a similar feature assignment.
          - Then apply another ring entanglement layer.

        Cycle 3:
          - Apply rotations in the order [RZ, RY, RX] following the same feature assignment.
          - Finally, apply a star connectivity layer where qubit 0 acts as the hub, connecting to all other qubits via CNOT.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        n_features: int = x.shape[0]  # Expected to be 80

        # -------- Cycle 1: Per-Qubit Rotations [Rz, Rx, Ry] --------
        for qubit in range(self.n_qubits):
            p: int = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx: int = qubit + p * self.n_qubits
                angle: float = self.scaling_factor * np.pi * x[idx]
                position: int = p + 1  # 1-indexed for rotation decision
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

        # -------- Cycle 2: Per-Qubit Rotations [RX, RZ, RY] --------
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                angle = self.scaling_factor * np.pi * x[idx]
                position = p + 1
                if position % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 0:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1

        # -------- Cycle 2: Ring Entanglement Layer --------
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # -------- Cycle 3: Per-Qubit Rotations [Rz, Ry, RX] --------
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                angle = self.scaling_factor * np.pi * x[idx]
                position = p + 1
                if position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RY(phi=angle, wires=[qubit])
                elif position % 3 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                p += 1

        # -------- Cycle 3: Star Entanglement Layer --------
        # Designated hub is qubit 0 (corresponding to qubit 1 in one-indexing).
        hub: int = 0
        for qubit in range(self.n_qubits):
            if qubit != hub:
                qml.CNOT(wires=[hub, qubit])
