import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple
from math import gcd, ceil, sqrt, pi


class ERPKFeatureMap(BaseFeatureMap):
    """ERPK (Expander-Reupload Phase Kernel) feature map.

    - Linear-in-input RZ encodings only; nonlinearity arises from noncommuting H/CZ layers.
    - Sparse expander-style entanglement using circulant step sets per layer.
    - Sequential reupload schedule ensures all 80 PCA features are injected when qubits are fewer than 80.

    Args:
        n_qubits (int): Number of qubits.
        L (int | None): Number of encoding+mixing layers. If None, it is set as:
            - ceil(80 / n_qubits) if n_qubits < 80 (inject each feature once),
            - 3 otherwise.
        degree (int): Expander step count controlling two-qubit connectivity sparsity (approx. node degree ~ 2*degree).
        global_scale (float): Global scaling factor multiplying all layer coefficients.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int | None = None,
        degree: int = 3,
        global_scale: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.F: int = 80  # number of PCA features

        # set number of layers
        if L is None:
            self.L: int = 3 if n_qubits >= self.F else int(ceil(self.F / n_qubits))
        else:
            self.L: int = max(1, int(L))

        # expander connectivity control (effective node degree ~ 2*degree)
        self.degree: int = max(1, int(degree))

        # global scaling of the encoding strengths
        self.global_scale: float = float(global_scale)

        # precompute per-layer encoding scales gamma_l (incommensurate set)
        self._gammas: List[float] = self._build_gamma_sequence(self.L, self.global_scale)

        # precompute per-layer step sets for CZ circulant expander layers
        self._step_sets: List[List[int]] = self._build_step_sets(self.n_qubits, self.L, self.degree)

        # precompute feature index schedule per layer and wire
        self._feature_schedule: List[List[int]] = self._build_feature_schedule(self.n_qubits, self.F, self.L)

    # ---------------------- builders ----------------------
    def _build_gamma_sequence(self, L: int, scale: float) -> List[float]:
        # First layer uses pi, next layers use pi/sqrt(p) for p in a prime-like sequence
        primes_like = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
        gammas: List[float] = []
        for l in range(L):
            if l == 0:
                gammas.append(scale * pi)
            else:
                p = primes_like[(l - 1) % len(primes_like)]
                gammas.append(scale * pi / sqrt(float(p)))
        return gammas

    def _step_candidates(self, Q: int) -> List[int]:
        # Prefer steps coprime with Q, then the rest, up to floor(Q/2)
        if Q <= 1:
            return [1]
        limit = Q // 2
        coprime = [s for s in range(1, limit + 1) if gcd(s, Q) == 1]
        others = [s for s in range(1, limit + 1) if gcd(s, Q) != 1]
        # Ensure 1 is included and early
        base = []
        if 1 in coprime:
            base.append(1)
            coprime.remove(1)
        return base + coprime + others

    def _build_step_sets(self, Q: int, L: int, degree: int) -> List[List[int]]:
        if Q <= 1:
            return [[1] for _ in range(L)]
        candidates = self._step_candidates(Q)
        if len(candidates) == 0:
            candidates = [1]
        step_sets: List[List[int]] = []
        for l in range(L):
            # rotate through candidates for diversity across layers
            offset = (l * 2) % len(candidates)
            steps: List[int] = []
            for t in range(degree):
                steps.append(candidates[(offset + t) % len(candidates)])
            step_sets.append(steps)
        return step_sets

    def _build_feature_schedule(self, Q: int, F: int, L: int) -> List[List[int]]:
        schedule: List[List[int]] = []
        if Q <= 0:
            return schedule

        if Q < F:
            # Sequential, disjoint assignment so each feature is injected exactly once across layers
            needed_layers = int(ceil(F / Q))
            for l in range(L):
                layer_map = []
                base = l * Q
                for j in range(Q):
                    idx = base + j
                    layer_map.append(idx if idx < F else -1)
                schedule.append(layer_map)
            # If user requested L < needed_layers, some features will not be injected; we still proceed.
        else:
            # Q >= F: Use layer-wise permutations over the first F qubits; remaining qubits get no data
            # Stride choices co-prime with F for good mixing
            def co_primes(n: int) -> List[int]:
                return [k for k in range(1, n) if gcd(k, n) == 1]

            strides = co_primes(F)
            if not strides:
                strides = [1]

            for l in range(L):
                s = strides[l % len(strides)]
                shift = (17 * l) % F
                layer_map = []
                for j in range(Q):
                    if j < F:
                        layer_map.append((s * j + shift) % F)
                    else:
                        layer_map.append(-1)
                schedule.append(layer_map)
        return schedule

    # ------------------- circuit template -------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the ERPK feature map.
        The input data is a sample of MNIST image data reduced to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0.0, 1.0].
        """
        Q = self.n_qubits
        # 1) Initialization: apply Hadamard to all qubits
        for w in range(Q):
            qml.Hadamard(wires=w)

        # 2) L layers: RZ data encoding -> CZ on expander edges -> global H
        for l in range(self.L):
            gamma_l = self._gammas[l]
            # Data encoding E_l(x)
            fmap = self._feature_schedule[l]
            for j in range(Q):
                feat_idx = fmap[j]
                if 0 <= feat_idx < self.F:
                    angle = gamma_l * float(x[feat_idx])
                    qml.RZ(phi=angle, wires=j)
            # Mixer M_l: CZ on expander edges defined by step set, then H on all wires
            steps = self._step_sets[l]
            # build undirected edge set
            seen: set[Tuple[int, int]] = set()
            for s in steps:
                for i in range(Q):
                    j = (i + s) % Q
                    u, v = (i, j) if i < j else (j, i)
                    if u != v and (u, v) not in seen:
                        seen.add((u, v))
                        qml.CZ(wires=[u, v])
            # global basis scramble
            for w in range(Q):
                qml.Hadamard(wires=w)
