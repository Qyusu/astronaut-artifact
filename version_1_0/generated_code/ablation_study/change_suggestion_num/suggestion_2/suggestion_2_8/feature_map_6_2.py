import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PerCycleScaledTripleAlternatingExtendedHybridStarRingLayerFeatureMap(BaseFeatureMap):
    """
    Per-Cycle Scaled Triple Alternating with Extended Hybrid Star-Ring Layer Feature Map

    This feature map encodes an 80-dimensional input vector onto a quantum circuit using a modulo-based cyclic assignment to qubits.
    The encoding is performed in three cycles followed by an extended entanglement layer:

      Cycle 1:
        - For each qubit, features are encoded using rotations in the order [Rz, Rx, Ry] with the angle computed as:
            angle = k1 * π * x_value
          depending on the position (p) of the feature (with 1-indexing):
              if p mod 3 == 1: apply RZ
              if p mod 3 == 2: apply RX
              if p mod 3 == 0: apply RY
        - Followed by a nearest-neighbor ring entanglement layer (CNOT connecting each qubit to its neighbor).

      Cycle 2:
        - For each qubit, features are encoded using rotations in the order [RX, RZ, RY] with the angle computed as:
            angle = k2 * π * x_value
          where:
              if p mod 3 == 1: apply RX
              if p mod 3 == 2: apply RZ
              if p mod 3 == 0: apply RY
        - Followed by a ring entanglement layer.

      Cycle 3:
        - For each qubit, features are encoded using rotations in the order [Rz, Ry, RX] with the angle computed as:
            angle = k3 * π * x_value
          where:
              if p mod 3 == 1: apply RZ
              if p mod 3 == 2: apply RY
              if p mod 3 == 0: apply RX
        - Followed by a ring entanglement layer.

      Extended Hybrid Entanglement Layer:
        - A star connectivity is applied by selecting a hub qubit (qubit 0, corresponding to qubit 1 in 1-indexing) and
          applying CNOT gates from the hub to all other qubits.
        - An additional ring entanglement layer is then applied over all qubits.

    The overall unitary is constructed as:
      U(x) = U_ring^(extra) · U_star · U_ring^(3) (⊗_q U_q^(3)(x)) · U_ring^(2) (⊗_q U_q^(2)(x)) · U_ring^(1) (⊗_q U_q^(1)(x))

    Note:
      - The input x is assumed to be pre-normalized and is an 80-dimensional vector.
      - Feature assignment: For feature i (0-indexed), the qubit is (i mod n_qubits) and the position p is (i // n_qubits + 1).
    """

    def __init__(self, n_qubits: int, k1: float = 1.0, k2: float = 1.0, k3: float = 1.0) -> None:
        """Initialize the feature map with the number of qubits and fixed scaling factors.

        Args:
            n_qubits (int): Number of qubits for the quantum circuit.
            k1 (float): Scaling factor for cycle 1 rotations (default: 1.0).
            k2 (float): Scaling factor for cycle 2 rotations (default: 1.0).
            k3 (float): Scaling factor for cycle 3 rotations (default: 1.0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.k1: float = k1
        self.k2: float = k2
        self.k3: float = k3

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map encoding.

        The input x is an 80-dimensional vector. Each feature is assigned to a qubit based on a modulo operation:
          - qubit = (i mod n_qubits)
          - position p = (i // n_qubits) + 1  (using 1-indexing for gate selection)

        Cycle 1:
          - For each qubit, apply rotations in the order [Rz, Rx, Ry] based on the feature's position:
              if p mod 3 == 1: RZ
              if p mod 3 == 2: RX
              if p mod 3 == 0: RY
          - Use angle = k1 * π * x[i]
          - Follow with a ring entanglement layer via CNOT gates connecting each qubit to its neighbor.

        Cycle 2:
          - Apply rotations in the order [RX, RZ, RY] with angle = k2 * π * x[i]:
              if p mod 3 == 1: RX
              if p mod 3 == 2: RZ
              if p mod 3 == 0: RY
          - Follow with a ring entanglement layer.

        Cycle 3:
          - Apply rotations in the order [Rz, Ry, RX] with angle = k3 * π * x[i]:
              if p mod 3 == 1: RZ
              if p mod 3 == 2: RY
              if p mod 3 == 0: RX
          - Follow with a ring entanglement layer.

        Extended Hybrid Entanglement Layer:
          - Star connectivity: use qubit 0 as the hub and apply CNOT from the hub to every other qubit.
          - Additional ring entanglement: apply CNOT gates in a ring over all qubits.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        n_features: int = x.shape[0]  # Expected to be 80 features

        # -------- Cycle 1: Rotations [Rz, Rx, Ry] with scaling factor k1 --------
        for qubit in range(self.n_qubits):
            p: int = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx: int = qubit + p * self.n_qubits
                angle: float = self.k1 * np.pi * x[idx]
                position: int = p + 1  # 1-indexed position
                if position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RX(phi=angle, wires=[qubit])
                else:  # position % 3 == 0
                    qml.RY(phi=angle, wires=[qubit])
                p += 1

        # -------- Cycle 1: Ring Entanglement Layer --------
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # -------- Cycle 2: Rotations [RX, RZ, RY] with scaling factor k2 --------
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                angle = self.k2 * np.pi * x[idx]
                position = p + 1
                if position % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RZ(phi=angle, wires=[qubit])
                else:  # position % 3 == 0
                    qml.RY(phi=angle, wires=[qubit])
                p += 1

        # -------- Cycle 2: Ring Entanglement Layer --------
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # -------- Cycle 3: Rotations [Rz, Ry, RX] with scaling factor k3 --------
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                angle = self.k3 * np.pi * x[idx]
                position = p + 1
                if position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RY(phi=angle, wires=[qubit])
                else:  # position % 3 == 0
                    qml.RX(phi=angle, wires=[qubit])
                p += 1

        # -------- Cycle 3: Ring Entanglement Layer --------
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # -------- Extended Hybrid Entanglement Layer --------
        # Star Entanglement: Use qubit 0 as the hub; apply CNOT from qubit 0 to all other qubits
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])

        # Additional Ring Entanglement Layer: Apply CNOT in a ring over all qubits
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
