import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

class BlockWiseSparsePermutationWithConsistentPairing(BaseFeatureMap):
    def __init__(self, n_qubits: int = 10, blocks: int = 4,
                 ry_multiplier: float = None, rz_multiplier: float = None,
                 cp_phase: float = np.pi/4, normalize: bool = True,
                 norm_min: float = 0.0, norm_max: float = 1.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.blocks = blocks
        self.ry_multiplier = ry_multiplier if ry_multiplier is not None else 0.9 * np.pi
        self.rz_multiplier = rz_multiplier if rz_multiplier is not None else 0.6 * np.pi
        self.cp_phase = cp_phase
        self.normalize = normalize
        self.norm_min = norm_min
        self.norm_max = norm_max

    def feature_map(self, x: np.ndarray) -> None:
        expected_length = self.blocks * self.n_qubits * 2
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")

        if self.normalize:
            if self.norm_max == self.norm_min:
                raise ValueError("norm_max and norm_min cannot be equal for normalization.")
            x = (x - self.norm_min) / (self.norm_max - self.norm_min)

        for l in range(self.blocks):
            for i in range(self.n_qubits):
                ry_index = l * 20 + i
                rz_index = l * 20 + 10 + i
                qml.RY(phi=self.ry_multiplier * x[ry_index], wires=i)
                qml.RZ(phi=self.rz_multiplier * x[rz_index], wires=i)

            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_q])

            for i in range(self.n_qubits // 2):
                qml.CZ(wires=[i, i + self.n_qubits // 2])

            self._apply_permutation()

        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])

    def _apply_permutation(self) -> None:
        qml.SWAP(wires=[1, 2])
        qml.SWAP(wires=[2, 4])
        qml.SWAP(wires=[3, 6])
        qml.SWAP(wires=[4, 8])
        qml.SWAP(wires=[5, 8])
        qml.SWAP(wires=[7, 8])