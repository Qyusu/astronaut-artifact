import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List
from math import sqrt, pi, ceil, log2
from math import gcd as _gcd


class QHSMFeatureMap(BaseFeatureMap):
    """QHSM (Quantum Haar-Scattering Map) feature map.

    - Fixed, linear pre-basis change via an orthonormal Haar-like transform y = T x.
    - Multi-scale, linear-angle encodings with decaying coefficients across scales.
    - Butterfly (radix-2) CZ+H network per scale to emulate scattering interactions.
    - Sequential reupload (when Q < 80) to inject every PCA feature exactly once across layers.

    Args:
        n_qubits (int): number of qubits.
        L (int | None): number of scales/layers. If None, set to ceil(80 / n_qubits) when n_qubits < 80, else 3.
        global_scale (float): global multiplier for all encoding angles.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int | None = None,
        global_scale: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.F: int = 80  # PCA feature count

        # Choose depth to inject all features when Q < F; otherwise modest depth for mixing
        if L is None:
            self.L: int = int(ceil(self.F / n_qubits)) if n_qubits < self.F else 3
        else:
            self.L: int = max(1, int(L))

        self.global_scale: float = float(global_scale)

        # Precompute multi-scale coefficients (1-indexed scales s=1..L)
        self._alphas: List[float] = [self.global_scale * (pi / (2.0 ** (s))) for s in range(1, self.L + 1)]
        self._betas: List[float] = [self.global_scale * (pi / (sqrt(2.0) * (2.0 ** (s)))) for s in range(1, self.L + 1)]

        # Precompute feature assignment schedule per layer and wire
        self._feature_schedule: List[List[int]] = self._build_feature_schedule(
            Q=self.n_qubits, F=self.F, L=self.L
        )

        # Precompute simple co-prime cyclic shifts to permute wires between layers (diversify partners)
        self._layer_shifts: List[int] = self._build_layer_shifts(self.n_qubits, self.L)

    # ---------------------- preprocessing ----------------------
    def _haar_like_transform(self, x: np.ndarray) -> np.ndarray:
        """Orthonormal Haar-like transform for arbitrary length.
        Applies pairwise (avg, diff) with sqrt(2) normalization recursively on the prefix of averages.
        For odd sizes at a stage, the last element is carried forward unchanged (preserves orthonormality).
        """
        v = np.asarray(x, dtype=float).copy()
        n = v.shape[0]
        if n <= 1:
            return v

        work = v.copy()
        details: List[np.ndarray] = []
        length = n
        while length > 1:
            pairs = length // 2
            if pairs > 0:
                a = work[0 : 2 * pairs : 2]
                b = work[1 : 2 * pairs : 2]
                avg = (a + b) / sqrt(2.0)
                diff = (a - b) / sqrt(2.0)
                details.append(diff.copy())
            else:
                avg = np.empty((0,), dtype=float)

            if length % 2 == 1:
                avg = np.concatenate([avg, work[length - 1 : length]])

            work = avg
            length = work.shape[0]

        coeffs = work.copy()
        for d in reversed(details):
            coeffs = np.concatenate([coeffs, d])

        # Safety: ensure exact length
        if coeffs.shape[0] != n:
            if coeffs.shape[0] < n:
                coeffs = np.pad(coeffs, (0, n - coeffs.shape[0]), mode="constant", constant_values=0.0)
            else:
                coeffs = coeffs[:n]
        return coeffs

    # ---------------------- builders ----------------------
    def _build_layer_shifts(self, Q: int, L: int) -> List[int]:
        if Q <= 1:
            return [0] * L
        coprimes = [s for s in range(1, Q) if _gcd(s, Q) == 1] or [1]
        shifts: List[int] = []
        for l in range(L):
            shifts.append(coprimes[l % len(coprimes)])
        return shifts

    def _build_feature_schedule(self, Q: int, F: int, L: int) -> List[List[int]]:
        schedule: List[List[int]] = []
        if Q <= 0:
            return schedule

        if Q < F:
            # Disjoint, sequential assignment so each feature is injected exactly once if L >= ceil(F/Q)
            for l in range(L):
                start = l * Q
                layer_map = []
                for j in range(Q):
                    idx = start + j
                    layer_map.append(idx if idx < F else -1)
                schedule.append(layer_map)
        else:
            # Q >= F: permute features across the first F wires each layer via co-prime stride and shift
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

    def _butterfly_network(self, Q: int) -> None:
        """Apply a radix-2 butterfly using CZ layers followed by global H at each substage.
        Uses floor(log2(Q)) substages with disjoint pairs within each substage.
        """
        if Q < 2:
            return
        dmax = int(np.floor(np.log2(Q)))
        for d in range(dmax):
            half = 1 << d
            block = half << 1
            for start in range(0, Q, block):
                for k in range(half):
                    u = start + k
                    v = u + half
                    if v < Q:
                        qml.CZ(wires=[u, v])
            for w in range(Q):
                qml.Hadamard(wires=w)

    # ------------------- circuit -------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the QHSM feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0.0, 1.0].
        """
        Q = self.n_qubits

        # Fixed linear pre-processing: Haar-like orthonormal transform
        y = self._haar_like_transform(x)

        # Optional initialization: put all wires into balanced superposition
        for w in range(Q):
            qml.Hadamard(wires=w)

        # Scales/layers
        for l in range(self.L):
            fmap = self._feature_schedule[l]
            alpha = self._alphas[l]
            beta = self._betas[l]

            # Per-qubit linear-angle encodings (Z then X)
            for j in range(Q):
                fidx = fmap[j]
                if 0 <= fidx < self.F:
                    val = float(y[fidx])
                    qml.RZ(phi=alpha * val, wires=j)
                    qml.RX(phi=beta * val, wires=j)

            # Butterfly entanglement stage (CZ layer per radix-2 substage, then global H)
            self._butterfly_network(Q)

            # Fixed cyclic permutation of wires before the next scale (diversify pairings)
            if l < self.L - 1 and Q >= 2:
                s = self._layer_shifts[l]
                perm = [((i + s) % Q) for i in range(Q)]
                qml.Permute(permutation=perm, wires=list(range(Q)))
