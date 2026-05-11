import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Sequence, Tuple


class MBRPRFeatureMap(BaseFeatureMap):
    """Multi‑Basis Random Projection Reuploading (MB‑RPR).

    Each layer applies linear angle encodings with per‑qubit axes (X/Y/Z),
    followed by a fixed Clifford mixer and a sparse CZ entangler on an
    expander graph. All matrices and patterns are fixed (no trainables).

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of reuploading layers. Defaults to 4.
        fan_in (int, optional): nonzero entries per projection row. Defaults to 12.
        degree (int, optional): target degree of the expander CZ graph (>=2). Defaults to 4.
        alpha (float, optional): global angle scale for all encodings. Defaults to 2*np.pi.
        seed (Optional[int], optional): RNG seed for reproducibility. Defaults to 19.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 4,
        fan_in: int = 12,
        degree: int = 4,
        alpha: float = 2 * np.pi,
        seed: Optional[int] = 19,
    ) -> None:
        super().__init__(platform=PENNYLANE_PLATFORM, n_qubits=n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.fan_in: int = max(1, int(fan_in))
        self.degree: int = max(2, int(degree))
        self.alpha: float = float(alpha)
        self.seed: Optional[int] = seed

        # internal state (initialized lazily once input dim is known)
        self._rng: np.random.Generator = np.random.default_rng(self.seed)
        self._input_dim: Optional[int] = None
        self._A_list: List[np.ndarray] = []          # projections per layer, shape (n, d)
        self._axes_list: List[List[str]] = []        # per-layer axis pattern, length n
        self._layer_scales: Optional[np.ndarray] = None
        self._edges: List[Tuple[int, int]] = self._build_expander_edges(n=self.n_qubits, degree=self.degree)

    # ---------- builders ----------
    def _normalize_rows_l1(self, M: np.ndarray) -> np.ndarray:
        R = M.copy()
        s = np.sum(np.abs(R), axis=1, keepdims=True)
        s[s == 0.0] = 1.0
        R /= s
        return R

    def _build_sparse_projection(self, d: int, offset: int) -> np.ndarray:
        """Construct a sparse ±1/k projection A (n x d) with L1-normalized rows.
        Row q selects `fan_in` indices from a deterministic permutation with random signs.
        """
        n = self.n_qubits
        k = min(self.fan_in, d)
        A = np.zeros((n, d), dtype=float)
        perm = self._rng.permutation(d)
        for q in range(n):
            start = (offset + q * k) % d
            idx = perm[start : start + k]
            if idx.shape[0] < k:
                idx = np.concatenate([idx, perm[: k - idx.shape[0]]])
            signs = self._rng.choice([-1.0, 1.0], size=k)
            A[q, idx] = signs / float(k)
        return self._normalize_rows_l1(A)

    def _build_axes_pattern(self, n: int, layer_index: int) -> List[str]:
        """Balanced per-qubit axes, rotated per layer to diversify bases."""
        cycle: Sequence[str] = ("x", "y", "z")
        shift = layer_index % 3
        return [cycle[(q + shift) % 3] for q in range(n)]

    def _build_expander_edges(self, n: int, degree: int) -> List[Tuple[int, int]]:
        """Undirected expander-like ring + chords until min-degree >= degree."""
        if n <= 1:
            return []
        edges = set()
        deg = [0] * n
        # ring (degree 2)
        for i in range(n):
            a, b = i, (i + 1) % n
            u, v = (a, b) if a < b else (b, a)
            if (u, v) not in edges:
                edges.add((u, v))
                deg[u] += 1
                deg[v] += 1
        if degree <= 2:
            return sorted(edges)
        # chord steps (shuffle deterministically)
        steps = list({s for s in range(2, max(2, n // 2 + 1))})
        rng_local = np.random.default_rng(self.seed)
        rng_local.shuffle(steps)
        if n % 2 == 0 and (n // 2) in steps:
            steps.remove(n // 2)
            steps.insert(0, n // 2)
        si = 0
        while min(deg) < degree and si < len(steps):
            s = steps[si]
            si += 1
            for i in range(n):
                j = (i + s) % n
                a, b = (i, j) if i < j else (j, i)
                if a == b or (a, b) in edges:
                    continue
                if deg[a] < degree or deg[b] < degree:
                    edges.add((a, b))
                    deg[a] += 1
                    deg[b] += 1
        return sorted(edges)

    def _prepare_if_needed(self, x: np.ndarray) -> None:
        d = int(x.shape[0])
        if self._input_dim == d and self._A_list and self._axes_list and (self._layer_scales is not None):
            return
        self._input_dim = d
        # deterministic RNG
        self._rng = np.random.default_rng(self.seed)
        # mild frequency scaling to diversify Fourier bases
        self._layer_scales = 1.0 + 0.25 * np.arange(self.layers, dtype=float)
        # projections and axes per layer
        self._A_list = []
        self._axes_list = []
        for l in range(self.layers):
            offset = (3 * l) % d
            A_l = self._build_sparse_projection(d=d, offset=offset)
            axes_l = self._build_axes_pattern(n=self.n_qubits, layer_index=l)
            self._A_list.append(A_l)
            self._axes_list.append(axes_l)

    # ---------- mixers ----------
    def _clifford_layer(self, layer_index: int, wires: List[int]) -> None:
        """Fixed Clifford: H/S single-qubit pattern + one ring of CNOTs with alternating parity."""
        n = len(wires)
        if n == 0:
            return
        if (layer_index % 2) == 0:
            # Even layers: H on all, S on every second wire
            for w in wires:
                qml.Hadamard(wires=w)
            for w in wires[::2]:
                qml.S(wires=w)
        else:
            # Odd layers: S on all, H on every third wire
            for w in wires:
                qml.S(wires=w)
            for w in wires[::3]:
                qml.Hadamard(wires=w)
        # Entangling CNOT sweep with parity depending on layer index
        start = layer_index % 2
        for i in range(start, n, 2):
            c = wires[i]
            t = wires[(i + 1) % n]
            qml.CNOT(wires=[c, t])

    def _entangler_edges(self, wires: List[int]) -> None:
        """Apply CZ on precomputed expander edges."""
        for (i, j) in self._edges:
            qml.CZ(wires=[i, j])

    # ---------- circuit ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the MB‑RPR feature map.
        The input data is a sample compressed by PCA.

        Args:
            x (np.ndarray): input data shape is (d,), values in [0, 1].
        """
        self._prepare_if_needed(x=x)

        wires = list(range(self.n_qubits))
        # Initial Hadamards
        for w in wires:
            qml.Hadamard(wires=w)

        # Reuploading layers
        for l in range(self.layers):
            scale = float(self._layer_scales[l])
            A_l = self._A_list[l]
            axes_l = self._axes_list[l]
            thetas = self.alpha * scale * (A_l @ x)

            # Axis-dependent angle encodings
            for q, w in enumerate(wires):
                axis = axes_l[q]
                angle = float(thetas[q])
                if axis == "x":
                    qml.RX(phi=angle, wires=w)
                elif axis == "y":
                    qml.RY(phi=angle, wires=w)
                else:
                    qml.RZ(phi=angle, wires=w)

            # Fixed Clifford mixer
            self._clifford_layer(layer_index=l, wires=wires)
            # Fixed expander entangler (CZ)
            self._entangler_edges(wires=wires)
