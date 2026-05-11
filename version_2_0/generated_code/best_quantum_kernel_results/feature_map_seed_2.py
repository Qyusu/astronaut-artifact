import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List
from math import ceil, sqrt, pi
from math import gcd as _gcd


class TAiFMFeatureMap(BaseFeatureMap):
    """TAiFM (Tri-Axis iSWAP Feature Map).

    - Encodes each selected feature with linear-angle RZ, RX, RY on every layer.
    - Entangles with iSWAP-family gates (IsingXY) in a two-round brickwork.
    - Optional sparse CZ to inject Z-parity correlations.
    - Layer-wise permutations diversify neighbor interactions across layers.

    Args:
        n_qubits (int): number of qubits.
        L (int | None): number of layers. If None, set to ceil(80 / n_qubits) when n_qubits < 80, else 3.
        theta (float): entangler strength used in e^{-i theta (XX+YY)}; implemented via IsingXY with phi=-4*theta.
        add_cz (bool): whether to append a sparse CZ layer per layer.
        global_scale (float): global multiplier for all encoding angles.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int | None = None,
        theta: float = pi / 4,
        add_cz: bool = True,
        global_scale: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.F: int = 80  # PCA feature count

        # layers: cover all features once if Q < F; otherwise modest depth
        if L is None:
            self.L: int = int(ceil(self.F / n_qubits)) if n_qubits < self.F else 3
        else:
            self.L: int = max(1, int(L))

        # entangler strength (IsingXY uses exp(i phi/4 (XX+YY)); we set phi=-4*theta)
        self.theta: float = float(theta)
        self._xy_phi: float = -4.0 * self.theta

        # optional sparse CZ layer
        self.add_cz: bool = bool(add_cz)

        # encoding scales (fixed, incommensurate up to global scale)
        self.global_scale: float = float(global_scale)
        self.alpha: float = self.global_scale * pi
        self.beta: float = self.global_scale * (pi / sqrt(2.0))
        self.delta: float = self.global_scale * (pi / sqrt(3.0))

        # precompute feature assignment per layer and wire
        self._feature_schedule: List[List[int]] = self._build_feature_schedule(
            Q=self.n_qubits, F=self.F, L=self.L
        )

        # precompute wire permutations per layer (co-prime cyclic shifts)
        self._layer_shifts: List[int] = self._build_layer_shifts(self.n_qubits, self.L)

    # ---------------------- helpers ----------------------
    def _build_layer_shifts(self, Q: int, L: int) -> List[int]:
        if Q <= 1:
            return [0] * L
        coprimes = [s for s in range(1, Q) if _gcd(s, Q) == 1]
        if not coprimes:
            coprimes = [1]
        shifts: List[int] = []
        for l in range(L):
            shifts.append(coprimes[l % len(coprimes)])
        return shifts

    def _build_feature_schedule(self, Q: int, F: int, L: int) -> List[List[int]]:
        schedule: List[List[int]] = []
        if Q <= 0:
            return schedule
        if Q < F:
            # sequential, disjoint reupload; inject all F exactly once if L >= ceil(F/Q)
            for l in range(L):
                start = l * Q
                layer_map = []
                for j in range(Q):
                    idx = start + j
                    layer_map.append(idx if idx < F else -1)
                schedule.append(layer_map)
        else:
            # Q >= F: permute features across the first F wires each layer
            def _coprimes(n: int) -> List[int]:
                return [k for k in range(1, n) if _gcd(k, n) == 1] or [1]

            strides = _coprimes(F)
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

    def _brickwork_round(self, Q: int, parity: int) -> List[tuple[int, int]]:
        # parity=0 -> pairs (0,1),(2,3),... ; parity=1 -> (1,2),(3,4),..., wrap (Q-1,0)
        pairs: List[tuple[int, int]] = []
        if Q < 2:
            return pairs
        if parity == 0:
            for a in range(0, Q - 1, 2):
                pairs.append((a, a + 1))
        else:
            for a in range(1, Q - 1, 2):
                pairs.append((a, a + 1))
            if Q % 2 == 0:
                pairs.append((Q - 1, 0))
            else:
                pairs.append((Q - 1, 0))
        return pairs

    # ------------------- circuit -------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the TAiFM feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0.0, 1.0].
        """
        Q = self.n_qubits

        # Optional initial symmetrization (use a light touch: Hadamard only on even wires)
        if Q > 0:
            for w in range(0, Q, 2):
                qml.Hadamard(wires=w)

        for l in range(self.L):
            fmap = self._feature_schedule[l]

            # Per-qubit tri-axis linear encoding
            for j in range(Q):
                fidx = fmap[j]
                if 0 <= fidx < self.F:
                    val = float(x[fidx])
                    qml.RZ(phi=self.alpha * val, wires=j)
                    qml.RX(phi=self.beta * val, wires=j)
                    qml.RY(phi=self.delta * val, wires=j)

            # Two-round brickwork of IsingXY (iSWAP-family) gates
            if Q >= 2:
                for parity in (0, 1):
                    for (a, b) in self._brickwork_round(Q, parity):
                        qml.IsingXY(phi=self._xy_phi, wires=[a, b])

            # Optional sparse CZ (next-nearest neighbors on a ring, single parallel set)
            if self.add_cz and Q >= 3:
                for a in range(0, Q):
                    b = (a + 2) % Q
                    if a < b:
                        qml.CZ(wires=[a, b])

            # Fixed permutation before next layer (skip after final layer)
            if l < self.L - 1 and Q >= 2:
                s = self._layer_shifts[l]
                perm = [((i + s) % Q) for i in range(Q)]
                qml.Permute(permutation=perm, wires=list(range(Q)))
