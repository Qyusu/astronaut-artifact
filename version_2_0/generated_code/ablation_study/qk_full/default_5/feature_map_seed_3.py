import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Set, Tuple


class LiFIFMFeatureMap(BaseFeatureMap):
    """Linear‑Field Ising Flow Map (LiF‑IFM).

    Pipeline per layer l:
      H^{\otimes n} (only once at start),
      RY(2π W_y^{(l)} x),
      exp(-i t_l [ J sum_{(i,j)∈E} Z_i Z_j + K sum_q X_q ]),
      RZ(2π W_z^{(l)} x),
      optional fixed Clifford C_l for basis diversification.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of LiF‑IFM layers. Defaults to 4.
        fan_in (int, optional): nonzero features per projection row. Defaults to 12.
        degree (int, optional): target graph degree for ZZ couplings (>=2). Defaults to 4.
        ising_J (float, optional): ZZ coupling strength J. Defaults to 1.0.
        ising_K (float, optional): transverse X field strength K. Defaults to 0.7.
        base_time (float, optional): base evolution time t_0. Layer l uses t_l = base_time * (1+0.2*l). Defaults to 0.6.
        alpha_y (float, optional): global scale for RY encodings. Defaults to 2*np.pi.
        alpha_z (float, optional): global scale for RZ encodings. Defaults to np.pi.
        use_clifford (bool, optional): insert fixed Clifford mixers C_l. Defaults to True.
        seed (Optional[int], optional): RNG seed for reproducibility. Defaults to 42.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 4,
        fan_in: int = 12,
        degree: int = 4,
        ising_J: float = 1.0,
        ising_K: float = 0.7,
        base_time: float = 0.6,
        alpha_y: float = 2 * np.pi,
        alpha_z: float = np.pi,
        use_clifford: bool = True,
        seed: Optional[int] = 42,
    ) -> None:
        super().__init__(platform=PENNYLANE_PLATFORM, n_qubits=n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.fan_in: int = max(1, int(fan_in))
        self.degree: int = max(2, int(degree))
        self.ising_J: float = float(ising_J)
        self.ising_K: float = float(ising_K)
        self.base_time: float = float(base_time)
        self.alpha_y: float = float(alpha_y)
        self.alpha_z: float = float(alpha_z)
        self.use_clifford: bool = bool(use_clifford)
        self.seed: Optional[int] = seed

        # internal state (initialized lazily once input dimension is known)
        self._rng: np.random.Generator = np.random.default_rng(self.seed)
        self._input_dim: Optional[int] = None
        self._Wy_list: List[np.ndarray] = []  # list of (n x d)
        self._Wz_list: List[np.ndarray] = []  # list of (n x d)
        self._layer_times: Optional[np.ndarray] = None
        self._edges: List[Tuple[int, int]] = self._build_expander_edges(n=self.n_qubits, degree=self.degree)

    # ---------- builders ----------
    def _normalize_rows_l1(self, M: np.ndarray) -> np.ndarray:
        R = M.copy()
        s = np.sum(np.abs(R), axis=1, keepdims=True)
        s[s == 0.0] = 1.0
        R = R / s
        return R

    def _build_sparse_projection(self, d: int, offset: int) -> np.ndarray:
        """Build (n x d) sparse ±1/k projection with L1-normalized rows.
        Row q selects `fan_in` features from a global permutation with a layer- and row-dependent offset.
        """
        n = self.n_qubits
        k = min(self.fan_in, d)
        W = np.zeros((n, d), dtype=float)
        perm = self._rng.permutation(d)
        for q in range(n):
            start = (offset + q * k) % d
            idx = perm[start : start + k]
            if idx.shape[0] < k:  # wrap-around
                idx = np.concatenate([idx, perm[: k - idx.shape[0]]])
            signs = self._rng.choice([-1.0, 1.0], size=k)
            W[q, idx] = signs / float(k)
        return self._normalize_rows_l1(W)

    def _prepare_if_needed(self, x: np.ndarray) -> None:
        d = int(x.shape[0])
        if self._input_dim == d and self._Wy_list and self._Wz_list and (self._layer_times is not None):
            return
        self._input_dim = d
        # rebuild RNG for determinism
        self._rng = np.random.default_rng(self.seed)

        # layer times: modest growth to diversify spectra
        self._layer_times = self.base_time * (1.0 + 0.2 * np.arange(self.layers, dtype=float))

        # projections per layer (distinct offsets to schedule feature coverage)
        self._Wy_list = []
        self._Wz_list = []
        for l in range(self.layers):
            off = (3 * l) % d
            Wy = self._build_sparse_projection(d=d, offset=off)
            # different offset for phase map
            Wz = self._build_sparse_projection(d=d, offset=(off + d // 2) % d)
            self._Wy_list.append(Wy)
            self._Wz_list.append(Wz)

    def _build_expander_edges(self, n: int, degree: int) -> List[Tuple[int, int]]:
        """Construct an undirected sparse expander-like edge set on n nodes with target degree.
        Starts from a ring (degree 2) and adds chord steps until min-degree >= target.
        """
        if n <= 1:
            return []
        # start with ring
        edges: Set[Tuple[int, int]] = set()
        deg = [0] * n
        for i in range(n):
            a, b = i, (i + 1) % n
            u, v = (a, b) if a < b else (b, a)
            if (u, v) not in edges:
                edges.add((u, v))
                deg[u] += 1
                deg[v] += 1
        if degree <= 2:
            return sorted(edges)

        # candidate chord steps (skip step=1 which is ring). Shuffle deterministically.
        steps = list({s for s in range(2, max(2, n // 2 + 1))})
        rng_local = np.random.default_rng(self.seed)
        rng_local.shuffle(steps)
        # ensure antipodal step is early if even n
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
                if a == b:
                    continue
                if (a, b) in edges:
                    continue
                # add only if it helps nodes under target degree
                if deg[a] < degree or deg[b] < degree:
                    edges.add((a, b))
                    deg[a] += 1
                    deg[b] += 1
            # continue until degree reached or steps exhausted
        return sorted(edges)

    def _clifford_layer(self, layer_index: int, wires: List[int]) -> None:
        if not self.use_clifford:
            return
        # Alternate simple Clifford patterns per layer
        if layer_index % 2 == 0:
            # Even layers: H on even wires, S on odd wires
            for w in wires:
                if (w % 2) == 0:
                    qml.Hadamard(wires=w)
                else:
                    qml.S(wires=w)
        else:
            # Odd layers: H on all, then S on every 3rd wire
            for w in wires:
                qml.Hadamard(wires=w)
            for w in wires[::3]:
                qml.S(wires=w)

    # ---------- circuit ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the LiF‑IFM feature map.

        Args:
            x (np.ndarray): input data shape is (d,), values in [0, 1].
        """
        self._prepare_if_needed(x=x)

        wires = list(range(self.n_qubits))

        # Initial Hadamards
        for w in wires:
            qml.Hadamard(wires=w)

        # Layers
        for l in range(self.layers):
            t_l = float(self._layer_times[l])

            # Amplitude upload via RY with linear projection
            thetas_y = self.alpha_y * (self._Wy_list[l] @ x)
            for q, w in enumerate(wires):
                qml.RY(phi=float(thetas_y[q]), wires=w)

            # Ising flow: ZZ couplings on expander edges, then transverse RX field
            phi_zz = 2.0 * t_l * self.ising_J
            for (i, j) in self._edges:
                qml.IsingZZ(phi=float(phi_zz), wires=[i, j])
            phi_x = 2.0 * t_l * self.ising_K
            for w in wires:
                qml.RX(phi=float(phi_x), wires=w)

            # Phase upload via RZ with linear projection
            thetas_z = self.alpha_z * (self._Wz_list[l] @ x)
            for q, w in enumerate(wires):
                qml.RZ(phi=float(thetas_z[q]), wires=w)

            # Optional Clifford mixer
            self._clifford_layer(layer_index=l, wires=wires)
