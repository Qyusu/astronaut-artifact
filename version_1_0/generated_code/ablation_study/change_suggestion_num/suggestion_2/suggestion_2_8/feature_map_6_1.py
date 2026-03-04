import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PerCycleScaledBipartiteHybridFeatureMap(BaseFeatureMap):
    """
    Per-Cycle Scaled Bipartite Hybrid Feature Map

    This feature map distributes an 80-dimensional input onto qubits using a modulo-based cyclic assignment. It implements two encoding cycles:

    Cycle 1:
      - For each qubit, features assigned via cyclic modulo assignment are encoded with rotations in the order [Rz, Rx, Ry].
        The rotation angle is computed as: angle = k1 * π * x_value, where k1 is a fixed scaling parameter.
      - This is followed by a nearest-neighbor ring entanglement layer using CNOT gates that connect qubit q to qubit (q+1) mod n_qubits.

    Cycle 2:
      - For each qubit, features are encoded using a different rotation order: [Rx, Rz, Ry], with rotation angles computed as: angle = k2 * π * x_value,
        where k2 is a distinct scaling factor.
      - A second ring entanglement layer is then applied, connecting qubits in the same nearest-neighbor ring structure.

    Additional Bipartite Entanglement Layer:
      - After the two cycles, an extra bipartite entanglement layer is applied to pair adjacent qubits (i.e., qubit 0 with 1, qubit 2 with 3, etc.).
        This layer is implemented using CNOT gates and assumes an even number of qubits.

    The full unitary operation is given by:
      U(x) = U_BP · U_ring^(2)(⊗_q U_q^(2)(x)) · U_ring^(1)(⊗_q U_q^(1)(x))
    and the quantum kernel is defined as:
      K(x, x') = |⟨0| U†(x) U(x') |0⟩|².

    Note:
      - The input x is an 80-dimensional NumPy array with values normalized to [0, 1].
      - Feature assignment: for the i-th feature (0-indexed), the qubit index is (i mod n_qubits) and the position is (i // n_qubits + 1).
    """

    def __init__(self, n_qubits: int, k1: float = 1.0, k2: float = 1.0) -> None:
        """Initialize the Per-Cycle Scaled Bipartite Hybrid Feature Map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit.
            k1 (float): Scaling factor for cycle 1 rotation angles (default: 1.0).
            k2 (float): Scaling factor for cycle 2 rotation angles (default: 1.0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.k1: float = k1
        self.k2: float = k2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Per-Cycle Scaled Bipartite Hybrid Feature Map.

        The input x is an 80-dimensional vector. For each feature index i (0-indexed):
          - The qubit assignment is: qubit = i mod n_qubits
          - The positional label on that qubit is: p = floor(i / n_qubits) + 1

        Cycle 1:
          - Encodes features using rotations in the order [Rz, Rx, Ry] with angle = k1 * π * x[i]
            determined by the rule:
              if (p mod 3 == 1): apply RZ
              if (p mod 3 == 2): apply RX
              if (p mod 3 == 0): apply RY
          - A ring entanglement layer is applied using CNOT gates connecting each qubit to its neighbor
            (i.e., q to (q+1) mod n_qubits).

        Cycle 2:
          - Encodes features using rotations in the order [RX, RZ, RY] with angle = k2 * π * x[i]
            determined by the rule:
              if (p mod 3 == 1): apply RX
              if (p mod 3 == 2): apply RZ
              if (p mod 3 == 0): apply RY
          - A second ring entanglement layer is applied in a similar manner.

        Additional Bipartite Entanglement Layer:
          - For every pair of adjacent qubits (i.e., (0,1), (2,3), etc.), a CNOT gate is applied from the first to the second qubit.
            This layer is intended to capture additional global correlations and assumes that the number of qubits is even.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        n_features: int = x.shape[0]  # Expected to be 80 features

        # -------- Cycle 1: Per-Qubit Rotations [Rz, Rx, Ry] --------
        for qubit in range(self.n_qubits):
            p: int = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx: int = qubit + p * self.n_qubits
                angle: float = self.k1 * np.pi * x[idx]
                position: int = p + 1  # 1-indexed position for determining gate order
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

        # -------- Cycle 2: Per-Qubit Rotations [RX, RZ, RY] --------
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

        # -------- Additional Bipartite Entanglement Layer --------
        # Applies CNOT gates between adjacent pairs: (0,1), (2,3), etc.
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.CNOT(wires=[i, i + 1])
