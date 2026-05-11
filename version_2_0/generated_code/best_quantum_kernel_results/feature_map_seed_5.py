import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List
from math import ceil, pi
from math import gcd as _gcd


class QSUPERFeatureMap(BaseFeatureMap):
    """Q-SUPER (Qubit‑Efficient Sequential Upload with Permutation Entanglers).

    - Sequential linear-angle uploads with RX and RZ.
    - Sparse expander CZ layers followed by global H.
    - Fixed wire permutations between uploads to diversify partners.

    Args:
        n_qubits (int): number of qubits.
        L (int | None): number of layers. If None, set to 1 when n_qubits >= 80, else ceil(80/n_qubits).
        alpha (float): RX encoding scale (default pi/2).
        beta (float): RZ encoding scale (default pi).
        degree (int): expander step count (effective degree ~ 2*degree), default 3.
        global_scale (float): global multiplier for all encoding angles.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int | None = None,
        alpha: float = pi / 2,
        beta: float = pi,
        degree: int = 3,
        global_scale: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.F: int = 80

        if L is None:
            self.L: int = 1 if n_qubits >= self.F else int(ceil(self.F / max(1, n_qubits)))
        else:
            self.L: int = max(1, int(L))

        self.alpha: float = float(alpha) * float(global_scale)
        self.beta: float = float(beta) * float(global_scale)
        self.degree: int = max(1, int(degree))

        # Precompute feature assignment schedule (inject each feature once when Q < F)
        self._feature_schedule: List[List[int]] = self._build_feature_schedule(
            Q=self.n_qubits, F=self.F, L=self.L
        )

        # Precompute layer-wise fixed permutations (cyclic shifts co-prime with Q)
        self._layer_shifts: List[int] = self._build_layer_shifts(self.n_qubits, self.L)

        # Precompute expander step sets per layer
        self._step_sets: List[List[int]] = self._build_step_sets(Q=self.n_qubits, L=self.L, degree=self.degree)

    # ---------------------- builders ----------------------
    def _build_feature_schedule(self, Q: int, F: int, L: int) -> List[List[int]]:
        schedule: List[List[int]] = []
        if Q <= 0:
            return schedule
        if Q < F:
            # disjoint blocks across layers: each feature appears once (if L >= ceil(F/Q))
            for l in range(L):
                base = l * Q
                layer_map = []
                for j in range(Q):
                    idx = base + j
                    layer_map.append(idx if idx < F else -1)
                schedule.append(layer_map)
        else:
            # Q >= F: use only first F wires and permute assignments across layers
            strides = [k for k in range(1, F) if _gcd(k, F) == 1] or [1]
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

    def _build_layer_shifts(self, Q: int, L: int) -> List[int]:
        if Q <= 1:
            return [0] * L
        coprimes = [s for s in range(1, Q) if _gcd(s, Q) == 1] or [1]
        return [coprimes[l % len(coprimes)] for l in range(L)]

    def _step_candidates(self, Q: int) -> List[int]:
        if Q <= 1:
            return [1]
        limit = Q // 2
        coprime = [s for s in range(1, limit + 1) if _gcd(s, Q) == 1]
        others = [s for s in range(1, limit + 1) if _gcd(s, Q) != 1]
        base: List[int] = []
        if 1 in coprime:
            base.append(1)
            coprime.remove(1)
        return base + coprime + others

    def _build_step_sets(self, Q: int, L: int, degree: int) -> List[List[int]]:
        if Q <= 1:
            return [[1] for _ in range(L)]
        cands = self._step_candidates(Q)
        if not cands:
            cands = [1]
        step_sets: List[List[int]] = []
        for l in range(L):
            offset = (2 * l) % len(cands)
            steps = [cands[(offset + t) % len(cands)] for t in range(degree)]
            step_sets.append(steps)
        return step_sets

    # ------------------- circuit -------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the Q-SUPER feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0.0, 1.0].
        """
        Q = self.n_qubits

        for l in range(self.L):
            fmap = self._feature_schedule[l]

            # 1) Upload: linear RX then RZ for assigned features
            for j in range(Q):
                fidx = fmap[j]
                if 0 <= fidx < self.F:
                    val = float(x[fidx])
                    qml.RX(phi=self.alpha * val, wires=j)
                    qml.RZ(phi=self.beta * val, wires=j)

            # 2) Fixed permutation to diversify partners in subsequent entangling (derangement-like shift)
            if Q >= 2:
                s = self._layer_shifts[l]
                perm = [((i + s) % Q) for i in range(Q)]
                qml.Permute(permutation=perm, wires=list(range(Q)))

            # 3) Sparse expander CZ layer
            steps = self._step_sets[l]
            seen = set()
            for s in steps:
                for i in range(Q):
                    u = i
                    v = (i + s) % Q
                    if u == v:
                        continue
                    a, b = (u, v) if u < v else (v, u)
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    qml.CZ(wires=[a, b])

            # 4) Global basis scramble
            for w in range(Q):
                qml.Hadamard(wires=w)
