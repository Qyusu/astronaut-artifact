import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

class SeedFeatureMap(BaseFeatureMap):
    def __init__(self, n_qubits: int, block_size: int = 10, c1: float = 1.0, c2: float = 1.0, epsilon: float = 1e-8) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.block_size: int = block_size
        self.input_dim: int = 80
        self.num_blocks: int = self.input_dim // self.block_size

        if self.input_dim % self.block_size != 0:
            raise ValueError(f"Input dimension {self.input_dim} is not divisible by block_size {self.block_size}.")
        if n_qubits != self.block_size * self.num_blocks:
            raise ValueError(
                f"For the Independent Register Hybrid Star-Ring Map, n_qubits must equal block_size * num_blocks = {self.block_size * self.num_blocks}. Provided: {n_qubits}"
            )

        self.c1: float = c1
        self.c2: float = c2
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector x must have {self.input_dim} features.")

        block_metrics = []
        for blk in range(self.num_blocks):
            start = blk * self.block_size
            end = start + self.block_size
            block = x[start:end]
            metric = np.var(block) + np.mean(block)
            block_metrics.append(metric)

        max_metric = max(block_metrics)

        for blk in range(self.num_blocks):
            start = blk * self.block_size
            end = start + self.block_size
            block = x[start:end]
            metric = block_metrics[blk]

            alpha = self.c1 * (metric / (max_metric + self.epsilon))
            beta  = self.c2 * (metric / (max_metric + self.epsilon))

            block_wires = list(range(start, end))

            for i, wire in enumerate(block_wires):
                angle = alpha * block[i]
                qml.RY(angle, wires=wire)

            for i in range(0, self.block_size - 1, 2):
                qml.CNOT(wires=[block_wires[i], block_wires[i + 1]])
            for i in range(1, self.block_size - 1, 2):
                qml.CNOT(wires=[block_wires[i], block_wires[i + 1]])

            for i, wire in enumerate(block_wires):
                angle = beta * block[i]
                qml.RY(angle, wires=wire)

        rep_wires = [blk * self.block_size for blk in range(self.num_blocks)]

        for wire in rep_wires[1:]:
            qml.CZ(wires=[rep_wires[0], wire])

        for i in range(len(rep_wires) - 1):
            qml.CZ(wires=[rep_wires[i], rep_wires[i + 1]])
        qml.CZ(wires=[rep_wires[-1], rep_wires[0]])