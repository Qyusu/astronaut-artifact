import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DistributedEncodingWithSplitHybridEntanglement(BaseFeatureMap):
    def __init__(self, n_qubits: int = 10, permutation: list = None, shift2: int = 3, shift3: int = 6) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        
        if permutation is None:
            self.permutation = list(range(n_qubits))[::-1]
        else:
            if sorted(permutation) != list(range(n_qubits)):
                raise ValueError("permutation must be a rearrangement of range(n_qubits)")
            self.permutation = permutation
        
        self.shift2 = shift2
        self.shift3 = shift3

        self.swap_gates_P = self._compute_swap_gates(self.permutation)

    def _compute_swap_gates(self, target: list) -> list:
        swap_gates = []
        current_order = list(range(self.n_qubits))
        for i in range(self.n_qubits):
            while current_order[i] != target[i]:
                j = current_order.index(target[i])
                swap_gates.append((i, j))
                current_order[i], current_order[j] = current_order[j], current_order[i]
        return swap_gates

    def feature_map(self, x: np.ndarray) -> None:
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        num_rotations = 8

        pattern_rot1 = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        pattern_rot2 = [qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ]
        pattern_rot3 = [qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX]

        for q in range(self.n_qubits):
            for r in range(num_rotations):
                index = q + self.n_qubits * r
                angle = np.pi * x[index]
                pattern_rot1[r](angle, wires=[q])

        for q in range(1, self.n_qubits):
            qml.CZ(wires=[0, q])

        for q in range(self.n_qubits):
            for r in range(num_rotations):
                index = (q + self.n_qubits * r + self.shift2) % 80
                angle = np.pi * x[index]
                pattern_rot2[r](angle, wires=[q])

        for i in range(0, self.n_qubits // 2):
            for j in range(i + 1, self.n_qubits // 2):
                qml.CZ(wires=[i, j])
        for i in range(self.n_qubits // 2, self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        for (i, j) in self.swap_gates_P:
            qml.SWAP(wires=[i, j])

        for q in range(self.n_qubits):
            for r in range(num_rotations):
                index = (q + self.n_qubits * r + self.shift3) % 80
                angle = np.pi * x[index]
                pattern_rot3[r](angle, wires=[q])

        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        for q in range(1, self.n_qubits):
            qml.CZ(wires=[0, q])