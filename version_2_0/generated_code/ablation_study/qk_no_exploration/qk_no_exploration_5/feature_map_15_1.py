import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import Iterable, List, Tuple


class C1LRCliffordCycleV3FeatureMap(BaseFeatureMap):
    """C1LR‑Clifford‑Cycle v3 feature map.

    Deterministic, depth-budgeted, ZX-aware long-range Ising feature map with
    analytic worst-case normalization (dataset-aware option supported via precomputed stats).

    Args:
        n_qubits (int): number of qubits (dynamic, any value >= 2 supported)
        depth (int, optional): number of scheduled passes (layers). Defaults to 32.
        alpha_lr (float, optional): encoding scale for long-range two-qubit Ising interactions. Defaults to 0.12.
        alpha_single (float, optional): encoding scale for single-qubit Z channels. Defaults to 0.06.

    Notes:
        - Input x must be a length-80 feature vector in [0,1]. If length differs, indices wrap mod len(x).
        - Angles are linear in x and safely normalized by analytic maxima; option to inject dataset-aware
          percentiles can be added by overriding _channel_normalizer() if needed.
    """

    def __init__(self, n_qubits: int, depth: int = 32, alpha_lr: float = 0.12, alpha_single: float = 0.06) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(max(1, depth))
        self.alpha_lr: float = float(alpha_lr)
        self.alpha_single: float = float(alpha_single)

        # fixed design constants (non-essential hyperparameters)
        self._theta_max: float = np.pi / 4  # safety reference (not enforced, informational)
        self._delta_span: float = 0.03  # small per-pass modulation magnitude
        # algebraic constants for channel mixing (ZX-aware de-correlation)
        self._lambda_set: Tuple[float, ...] = (
            np.sqrt(2) / 2.0,
            np.sqrt(3) / 2.0,
            (1.0 + np.sqrt(5)) / 4.0,
        )
        # basis cycle to reduce Clifford fusion: map to IsingXX/YY/ZZ
        self._basis_cycle: Tuple[str, ...] = ("Z", "X", "Y")

    # ---------------------- utility helpers ----------------------
    def _feature(self, x: np.ndarray, idx: int) -> float:
        """Safe feature access with modular indexing."""
        L = int(x.shape[0])
        if L == 0:
            return 0.0
        return float(x[int(idx) % L])

    def _base_feature_index_map(self, num_feats: int = 80) -> List[int]:
        """Map each wire to a primary feature index deterministically, spreading across 80 dims.

        Uses a stride chosen to distribute indices as evenly as possible.
        """
        step = max(1, num_feats // max(1, self.n_qubits))
        return [int((i * step) % num_feats) for i in range(self.n_qubits)]

    def _long_range_distances(self, k_max: int = 3) -> List[int]:
        """Choose up to k_max long-range leap distances that are co-prime to n to improve coverage."""
        n = self.n_qubits
        if n < 2:
            return []
        # candidate distances: prefer far connections (>= n/3) and gcd(d, n) == 1 for coverage
        candidates = [d for d in range(1, n) if d >= max(1, n // 3) and gcd(d, n) == 1]
        if not candidates:
            # fallback: include the furthest available distance
            candidates = [n // 2]
        # sort by proximity to n/2 (furthest first)
        candidates.sort(key=lambda d: abs(n / 2.0 - d))
        # unique and limit
        out: List[int] = []
        for d in candidates:
            if d not in out:
                out.append(d)
            if len(out) >= k_max:
                break
        return out

    def _pair_edges_for_distance(self, d: int) -> List[Tuple[int, int]]:
        """Return non-duplicate pairs (i, j) with j = (i + d) mod n."""
        n = self.n_qubits
        edges: List[Tuple[int, int]] = []
        for i in range(n):
            j = (i + d) % n
            if i < j:
                edges.append((i, j))
        return edges

    def _basis_gate(self, basis: str):
        """Map basis label to the corresponding PennyLane Ising gate constructor."""
        if basis == "X":
            return qml.IsingXX
        if basis == "Y":
            return qml.IsingYY
        return qml.IsingZZ

    def _delta_factor(self, p: int) -> float:
        """Small per-pass modulation to break symmetries deterministically."""
        # bounded in [1 - span, 1 + span]
        return 1.0 + self._delta_span * np.sin(2.0 * np.pi * (p + 1) / (self.depth + 1.0) + 0.37)

    def _channel_normalizer(self, kind: str, lam: float) -> float:
        """Analytic worst-case normalization constants per channel family.

        Args:
            kind: 'single' or 'pair'
            lam: lambda mixing coefficient for pair channels
        Returns:
            c_max such that max_{x in [0,1]} |ell(x)| <= c_max
        """
        if kind == "single":
            # ell = x_i, max |ell| = 1 since x_i in [0,1]
            return 1.0
        # pair: ell = x_a + lam * s * x_b, max |ell| = 1 + |lam|
        return 1.0 + abs(lam)

    # ---------------------- main circuit ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure 1D np array
        x = np.asarray(x).ravel()
        if x.ndim != 1:
            x = x.reshape(-1)
        # base feature index map per wire
        base_idx = self._base_feature_index_map(num_feats=max(1, x.shape[0]))
        # distances to realize long-range couplings
        distances = self._long_range_distances(k_max=3)
        # precompute a secondary stride for pair-channel second feature
        sec_stride = max(1, 80 // (self.n_qubits + 3))

        # schedule passes
        for p in range(self.depth):
            basis = self._basis_cycle[p % len(self._basis_cycle)]
            ising_gate = self._basis_gate(basis)
            lam = self._lambda_set[p % len(self._lambda_set)]
            delta = self._delta_factor(p)
            dist = distances[p % len(distances)] if distances else 1
            edges = self._pair_edges_for_distance(dist)

            # long-range pairwise interactions
            for (i, j) in edges:
                # sign pattern to break parity
                sgn = 1.0 if ((i + j + p) % 2 == 0) else -1.0
                # select two features deterministically
                fa = (base_idx[i] + 7 * p + 37 * i + 11) % max(1, x.shape[0])
                fb = (base_idx[j] + 5 * p + 53 * j + sec_stride) % max(1, x.shape[0])
                ell = self._feature(x, fa) + sgn * lam * self._feature(x, fb)
                c_max = self._channel_normalizer(kind="pair", lam=lam)
                ell_norm = ell / c_max
                phi = 2.0 * np.pi * self.alpha_lr * delta * ell_norm
                ising_gate(phi=phi, wires=(i, j))

            # minimal deterministic parity-breaking local ZZ on short edges (budgeted, small angle)
            if self.n_qubits >= 2:
                i0 = p % self.n_qubits
                j0 = (i0 + 1) % self.n_qubits
                # anti-symmetric channel using neighboring features
                fa = (base_idx[i0] + 19 * p + 3) % max(1, x.shape[0])
                fb = (base_idx[j0] + 23 * p + 7) % max(1, x.shape[0])
                ell_break = self._feature(x, fa) - self._feature(x, fb)
                c_break = 1.0  # max |x_a - x_b| over [0,1] is 1
                phi_break = 2.0 * np.pi * (0.04) * (ell_break / c_break)
                qml.IsingZZ(phi=phi_break, wires=(i0, j0))

            # single-qubit Z channels (phase budget spread, ZX-aware since basis changes across passes)
            for i in range(self.n_qubits):
                fi = (base_idx[i] + 13 * p + 29 * i) % max(1, x.shape[0])
                ell_s = self._feature(x, fi)
                c_s = self._channel_normalizer(kind="single", lam=0.0)
                phi_s = 2.0 * np.pi * self.alpha_single * (ell_s / c_s)
                qml.RZ(phi=phi_s, wires=i)
