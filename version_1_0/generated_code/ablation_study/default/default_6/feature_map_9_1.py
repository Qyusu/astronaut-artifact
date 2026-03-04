import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List

class GroupTheoreticAlternatingRotationFeatureMap(BaseFeatureMap):
    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 strides: Optional[List[int]] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi/4,
                 non_local_phase: float = np.pi/4,
                 non_local_pairs: Optional[dict] = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.entangler_phase = entangler_phase
        self.non_local_phase = non_local_phase
        self.window_size = 10

        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must have length {layers} (got {len(scaling_factors)}).")
            self.scaling_factors = scaling_factors

        if layers > 1:
            if strides is None:
                self.strides = [10] * (layers - 1)
            else:
                if len(strides) != layers - 1:
                    raise ValueError(f"strides must have length {layers - 1} (got {len(strides)}).")
                if self.window_size + sum(strides) != 80:
                    raise ValueError(f"The sum of strides plus window size must equal 80 (got {self.window_size + sum(strides)}).")
                self.strides = strides
        else:
            self.strides = []

        self.required_dim = self.window_size + sum(self.strides)

        if layer_permutations is None:
            if n_qubits == 10 and layers == 8:
                self.layer_permutations = [
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],
                    [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],
                    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
                    [3, 4, 5, 6, 7, 8, 9, 0, 1, 2],
                    [2, 5, 8, 1, 4, 7, 0, 3, 6, 9],
                    [8, 6, 4, 2, 0, 1, 3, 5, 7, 9],
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                    [5, 7, 9, 0, 2, 4, 6, 8, 1, 3]
                ]
            else:
                self.layer_permutations = [list(range(n_qubits)) for _ in range(layers)]
        else:
            if len(layer_permutations) != layers:
                raise ValueError(f"layer_permutations must be a list of {layers} permutations (got {len(layer_permutations)}).")
            for perm in layer_permutations:
                if len(perm) != n_qubits:
                    raise ValueError(f"Each permutation must have length equal to n_qubits ({n_qubits}).")
            self.layer_permutations = layer_permutations

        if non_local_pairs is None:
            if n_qubits == 10 and layers == 8:
                self.non_local_pairs = {
                    4: [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)],
                    5: [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
                }
            else:
                self.non_local_pairs = {}
        else:
            self.non_local_pairs = non_local_pairs

    def feature_map(self, x: np.ndarray) -> None:
        if x.shape[0] < self.required_dim:
            raise ValueError(f"Input dimension must be at least {self.required_dim} (got {x.shape[0]}).")

        x_used = x[:self.required_dim]

        for l in range(self.layers):
            base_idx = sum(self.strides[:l]) if l > 0 else 0

            for j in range(self.window_size):
                feature_index = base_idx + j
                angle = self.scaling_factors[l] * np.pi * x_used[feature_index]
                if (l + 1) % 2 == 1:
                    qml.RZ(angle, wires=j)
                    qml.RX(angle, wires=j)
                else:
                    qml.RY(angle, wires=j)
                    qml.RZ(angle, wires=j)

            for j in range(self.n_qubits):
                qml.Hadamard(wires=j)

            permutation = self.layer_permutations[l]
            self._apply_permutation(permutation)

            if (l + 1) % 2 == 1:
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            else:
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.ControlledPhaseShift(self.entangler_phase, wires=[q, target])

            if (l + 1) in self.non_local_pairs:
                for (u, v) in self.non_local_pairs[l + 1]:
                    qml.ControlledPhaseShift(self.non_local_phase, wires=[u, v])

    def _apply_permutation(self, permutation: List[int]) -> None:
        visited = [False] * self.n_qubits
        for i in range(self.n_qubits):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = permutation[j]
                if len(cycle) > 1:
                    for k in range(len(cycle) - 1):
                        qml.SWAP(wires=[cycle[k], cycle[k + 1]])