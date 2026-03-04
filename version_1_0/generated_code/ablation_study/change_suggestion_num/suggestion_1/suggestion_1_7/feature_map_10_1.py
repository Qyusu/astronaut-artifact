import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

class SeedFeatureMap(BaseFeatureMap):
    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val
        self.expected_features: int = 80
        rng = np.random.default_rng(seed=456)
        perm_indices = rng.permutation(self.expected_features)
        self.P: np.ndarray = np.eye(self.expected_features)[perm_indices]
        self.blocks = [(i * 10, (i + 1) * 10) for i in range(8)]
        self.block_qft_wires = list(range(self.n_qubits // 2))
        dim_filter = 2 ** len(self.block_qft_wires)
        self.F = np.exp(1j * np.linspace(0, np.pi, num=dim_filter))

    def _sylvester_hadamard(self, m: int) -> np.ndarray:
        if m == 1:
            return np.array([[1]])
        else:
            H_sub = self._sylvester_hadamard(m // 2)
            return np.block([[H_sub, H_sub], [H_sub, -H_sub]])

    def _create_hadamard_matrix(self, n: int) -> np.ndarray:
        m = 2 ** int(np.ceil(np.log2(n)))
        H_full = self._sylvester_hadamard(m)
        H = H_full[:n, :n]
        return H / np.sqrt(n)

    def _pad_to_length(self, vec: np.ndarray, target: int) -> np.ndarray:
        if vec.shape[0] >= target:
            return vec[:target]
        else:
            pad_width = target - vec.shape[0]
            return np.concatenate([vec, np.zeros(pad_width)])

    def feature_map(self, x: np.ndarray) -> None:
        if x.shape[0] != self.expected_features:
            raise ValueError(f"Input x must have {self.expected_features} features, but got {x.shape[0]}")
        x_permuted: np.ndarray = np.dot(self.P, x)
        for (start_idx, end_idx) in self.blocks:
            block_features: np.ndarray = x_permuted[start_idx:end_idx]
            block_size: int = end_idx - start_idx
            H_block: np.ndarray = self._create_hadamard_matrix(block_size)
            mixed_features: np.ndarray = np.dot(H_block, block_features)
            angles: np.ndarray = self._pad_to_length(mixed_features, self.n_qubits)
            for j in range(self.n_qubits):
                qml.RY(phi=self.lambda_val * angles[j], wires=j)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.QFT(wires=self.block_qft_wires)
            qml.DiagonalQubitUnitary(self.F, wires=self.block_qft_wires)
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])