import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional
from math import ceil, pi
from math import gcd as _gcd


class VESRPFeatureMap(BaseFeatureMap):
    """VESRP (Variance-Equalized Star-Ring Pauli Map).

    - Linear variance equalization: x_tilde = (x - mu) / sigma, with fixed mu/sigma.
    - Layer pattern: ring (local) then star (global); repeats if more layers are required to inject all features.
    - Sequential reupload when Q < 80 so every PCA component is injected at least once across layers.

    Args:
        n_qubits (int): number of qubits.
        L (int | None): number of layers. If None, use max(2, ceil(80 / n_qubits)) to cover all features.
        alpha (float): RX encoding strength (default pi/2).
        beta (float): RZ encoding strength (default pi).
        mu (Optional[np.ndarray]): mean vector for variance equalization (shape (80,) or scalar). If None, defaults to 0.5.
        sigma (Optional[np.ndarray]): std vector for variance equalization (shape (80,) or scalar). If None, defaults to 0.25.
        eps (float): small value to avoid division by zero in scaling.
    """

    def __init__(
        self,
        n_qubits: int,
        L: Optional[int] = None,
        alpha: float = pi / 2,
        beta: float = pi,
        mu: Optional[np.ndarray] = None,
        sigma: Optional[np.ndarray] = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.F: int = 80  # PCA feature count

        # Depth: ensure at least two layers; if Q < F, allocate layers to inject all features
        if L is None:
            self.L: int = max(2, int(ceil(self.F / max(1, n_qubits))))
        else:
            self.L: int = max(1, int(L))

        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.eps: float = float(eps)

        # Prepare variance-equalization stats
        self._mu: np.ndarray = self._prepare_stat(mu, default=0.5)
        std = self._prepare_stat(sigma, default=0.25)
        std = np.maximum(std, self.eps)
        self._inv_std: np.ndarray = 1.0 / std

        # Precompute feature assignment schedule per layer and wire
        self._feature_schedule: List[List[int]] = self._build_feature_schedule(
            Q=self.n_qubits, F=self.F, L=self.L
        )

        # Precompute layer types: even-indexed layers (0-based) -> ring, odd -> star
        self._is_star_layer: List[bool] = [(l % 2 == 1) for l in range(self.L)]

        # Precompute wire permutation shifts between layers (coprime cyclic shifts)
        self._layer_shifts: List[int] = self._build_layer_shifts(self.n_qubits, self.L)

    # ---------------------- helpers ----------------------
    def _prepare_stat(self, vec: Optional[np.ndarray], default: float) -> np.ndarray:
        if vec is None:
            return np.full(self.F, float(default), dtype=float)
        arr = np.asarray(vec, dtype=float).reshape(-1)
        if arr.size == 1:
            return np.full(self.F, float(arr.item()), dtype=float)
        if arr.size < self.F:
            out = np.full(self.F, float(default), dtype=float)
            out[: arr.size] = arr
            return out
        return arr[: self.F].copy()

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
            # Disjoint sequential assignment so each feature is injected once if L >= ceil(F/Q)
            for l in range(L):
                start = l * Q
                layer_map = []
                for j in range(Q):
                    idx = start + j
                    layer_map.append(idx if idx < F else -1)
                schedule.append(layer_map)
        else:
            # Q >= F: map first F wires to features and leave extras idle; permute across layers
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

    def _apply_ring_cz(self, Q: int) -> None:
        if Q < 2:
            return
        # Build unique undirected edges of a ring
        edges = set()
        for j in range(Q):
            u = j
            v = (j + 1) % Q
            if u != v:
                edge = tuple(sorted((u, v)))
                edges.add(edge)
        for (u, v) in sorted(edges):
            qml.CZ(wires=[u, v])

    def _apply_star_cz(self, Q: int, hub: int) -> None:
        if Q < 2:
            return
        for j in range(Q):
            if j != hub:
                qml.CZ(wires=[hub, j])

    # ------------------- circuit -------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the VESRP feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0.0, 1.0].
        """
        Q = self.n_qubits

        # Linear variance equalization
        # x_tilde = (x - mu) / sigma
        x = np.asarray(x, dtype=float)
        x_tilde = (x[: self.F] - self._mu) * self._inv_std

        # Optional symmetric initialization
        for w in range(Q):
            qml.Hadamard(wires=w)

        for l in range(self.L):
            fmap = self._feature_schedule[l]

            # Encode with linear angles: RX(alpha * x~), then RZ(beta * x~)
            for j in range(Q):
                fidx = fmap[j]
                if 0 <= fidx < self.F:
                    val = float(x_tilde[fidx])
                    qml.RX(phi=self.alpha * val, wires=j)
                    qml.RZ(phi=self.beta * val, wires=j)

            # Entanglement: ring on even layers (0-based), star on odd layers
            if self._is_star_layer[l]:
                # choose hub as wire holding the smallest feature index present (prefer 0 if available)
                hub = 0
                best = None
                for j in range(Q):
                    fidx = fmap[j]
                    if fidx >= 0:
                        if best is None or fidx < best:
                            best = fidx
                            hub = j
                self._apply_star_cz(Q, hub)
            else:
                self._apply_ring_cz(Q)

            # Permute wires to diversify neighbors before next layer
            if l < self.L - 1 and Q >= 2:
                s = self._layer_shifts[l]
                perm = [((i + s) % Q) for i in range(Q)]
                qml.Permute(permutation=perm, wires=list(range(Q)))
