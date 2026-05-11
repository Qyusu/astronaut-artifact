import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Tuple, List, Optional


class TriAxisEPEv16BandGroupStrict(BaseFeatureMap):
    """TriAxis‑EPE v16‑BandGroup‑Strict v3: BCH‑Safe Batching, Spectral Assignment & Robust CV Calibration.

    Runtime implementation:
    - Linear-in-x encoding via three axes (X, Y, Z) with multiple frequencies per axis.
    - Robust pooled normalizers (frozen, deterministic) using L1 weight surrogates.
    - ZZ entanglers from circulant generators mapped to disjoint matchings (BCH-safe batches).
    - Works for any number of qubits; defaults tuned for 10-qubit noiseless simulator.

    Args:
        n_qubits (int): number of qubits.
        depth (int, optional): encoding/entangling repetitions. Default: 4.
        alpha_singles (float, optional): scale for RX/RY/RZ singles. Default: 0.9.
        alpha_zz (float, optional): overall scale for ZZ entanglers per layer. Default: 0.55.
        freq_list (Tuple[int, ...], optional): frequency components per axis. Default: (16, 8).
        generators (Tuple[int, ...], optional): circulant distances for ZZ couplings. Default: (1, 3).
        pooling_lambda (float, optional): pooling weight toward global normalizer. Default: 0.6.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 4,
        alpha_singles: float = 0.9,
        alpha_zz: float = 0.55,
        freq_list: Tuple[int, ...] = (16, 8),
        generators: Tuple[int, ...] = (1, 3),
        pooling_lambda: float = 0.6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.alpha_singles: float = float(alpha_singles)
        self.alpha_zz: float = float(alpha_zz)
        self.freq_list: Tuple[int, ...] = tuple(freq_list)
        self.generators: Tuple[int, ...] = tuple(generators)
        self.pooling_lambda: float = float(pooling_lambda)

        # fixed design constants
        self._axes: Tuple[str, str, str] = ("X", "Y", "Z")
        self._axis_phase: Dict[str, float] = {"X": 0.0, "Y": np.pi / 2.0, "Z": np.pi / 4.0}
        self._eps_den: float = 1e-6
        self._p_surrogate: float = 0.95  # conservative quantile surrogate for pooling

        # built on demand
        self._prepared_dim: Optional[int] = None
        self._weights: Dict[Tuple[str, int], np.ndarray] = {}  # (axis,freq)->(nq,d)
        self._denoms: Dict[Tuple[str, int], np.ndarray] = {}   # (axis,freq)->(nq,)

    # -------------------- helpers: mixing and normalization --------------------
    def _prepare_mixing(self, d: int) -> None:
        if self._prepared_dim == d:
            return
        self._weights.clear()
        self._denoms.clear()

        L = d + self.n_qubits + 1
        k_idx = np.arange(1, d + 1, dtype=float)

        for axis in self._axes:
            phase = self._axis_phase[axis]
            for f in self.freq_list:
                W = np.zeros((self.n_qubits, d), dtype=float)
                for i in range(self.n_qubits):
                    i1 = float(i + 1)
                    arg = 2.0 * np.pi * float(f) * (i1 * k_idx) / float(L) + phase
                    row = np.sin(arg) if axis in ("X", "Z") else np.cos(arg)
                    W[i, :] = row
                # pooled L1 surrogate for robust quantile scaling
                local_q = self._p_surrogate * np.sum(np.abs(W), axis=1)
                global_q = float(np.mean(local_q))
                denom = (1.0 - self.pooling_lambda) * local_q + self.pooling_lambda * global_q
                denom = np.maximum(denom, self._eps_den)

                self._weights[(axis, f)] = W
                self._denoms[(axis, f)] = denom

        self._prepared_dim = d

    def _singles_coords(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        d = x.shape[0]
        self._prepare_mixing(d)
        n_terms = len(self._axes) * len(self.freq_list)
        base_gain = (np.pi / 4.0) / float(n_terms)
        coords: Dict[str, np.ndarray] = {axis: np.zeros(self.n_qubits, dtype=float) for axis in self._axes}
        for axis in self._axes:
            acc = np.zeros(self.n_qubits, dtype=float)
            for f in self.freq_list:
                W = self._weights[(axis, f)]
                denom = self._denoms[(axis, f)]
                s = (W @ x) / denom  # linear in x
                acc = acc + base_gain * s
            coords[axis] = acc
        return coords

    # -------------------- helpers: circulant pairs and matchings --------------------
    def _build_circulant_edges(self, g: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        edges: List[Tuple[int, int]] = []
        for q in range(n):
            r = (q + int(g)) % n
            if q < r:
                edges.append((q, r))
            elif r < q:
                # ensure uniqueness q<r for undirected edge
                # when r<q, store as (r,q) only if not added yet in this loop
                if (r + int(g)) % n != q:  # generic safety; practically redundant
                    pass
        edges = sorted(list(set(edges)))
        return edges

    def _edge_matchings(self, edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        remaining = list(edges)
        matchings: List[List[Tuple[int, int]]] = []
        while remaining:
            used = set()
            current: List[Tuple[int, int]] = []
            for e in list(remaining):
                q, r = e
                if (q not in used) and (r not in used):
                    current.append(e)
                    used.add(q)
                    used.add(r)
            # remove used edges
            remaining = [e for e in remaining if (e[0] in used) or (e[1] in used) is False]
            matchings.append(current)
            # remove selected edges from remaining explicitly
            remaining = [e for e in remaining if e not in current]
        return matchings

    # -------------------- layer applications --------------------
    def _apply_singles(self, coords: Dict[str, np.ndarray]) -> None:
        theta_x = self.alpha_singles * coords["X"]
        theta_y = self.alpha_singles * coords["Y"]
        theta_z = self.alpha_singles * coords["Z"]
        for q in range(self.n_qubits):
            qml.RX(phi=theta_x[q], wires=q)
            qml.RY(phi=theta_y[q], wires=q)
            qml.RZ(phi=theta_z[q], wires=q)

    def _apply_entanglers(self, zcoord: np.ndarray) -> None:
        # Build all batches (matchings) for provided generators
        all_matchings: List[List[Tuple[int, int]]] = []
        for g in self.generators:
            edges = self._build_circulant_edges(g=int(g))
            msets = self._edge_matchings(edges)
            all_matchings.extend(msets)
        total_batches = max(1, len(all_matchings))
        gain_per_batch = self.alpha_zz / float(total_batches)

        # BCH-safe application: each matching is a set of disjoint pairs => commuting IsingZZs
        for matching in all_matchings:
            for (q, r) in matching:
                theta = gain_per_batch * (zcoord[q] + zcoord[r])  # linear in x
                qml.IsingZZ(phi=theta, wires=[q, r])

    # -------------------- public API --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        coords = self._singles_coords(x)
        for _t in range(self.depth):
            self._apply_singles(coords=coords)
            self._apply_entanglers(zcoord=coords["Z"])