import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class ALT1LRZXPeriodicV12FeatureMap(BaseFeatureMap):
    """ALT-1LR-ZXperiodic v1.2 feature map (bounded-merge, transpiler-aware, spectrum-protocolized).

    Architecture per pass:
      - Local ZZ checkerboard (alternating parity across passes)
      - One long-range checkerboard selected from an offset pool with greedy matching; axis alternates
        XX ↔ YY; on every Kth odd pass a ZX family is substituted.
      - Optional single-qubit Z phases for mild de-correlation.

    Angles are linear in the input features and deterministically normalized by analytic maxima.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of passes/layers. Defaults to 32.
        alpha_lr (float, optional): base scale for long-range couplings. Defaults to 0.11.
        alpha_local (float, optional): base scale for local ZZ couplings. Defaults to 0.085.
        alpha_single (float, optional): base scale for single-qubit Z phases. Defaults to 0.06.
        eta (float, optional): deterministic per-layer linear scale increment. Defaults to 0.01.
        k_period (int, optional): ZX substitution period on odd passes. Defaults to 3.
        m_max (int, optional): cap on long-range micro-steps (bounded merge). Defaults to 2.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 32,
        alpha_lr: float = 0.11,
        alpha_local: float = 0.085,
        alpha_single: float = 0.06,
        eta: float = 0.01,
        k_period: int = 3,
        m_max: int = 2,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(max(1, depth))
        self.alpha_lr: float = float(alpha_lr)
        self.alpha_local: float = float(alpha_local)
        self.alpha_single: float = float(alpha_single)
        self.eta: float = float(max(0.0, eta))
        self.k_period: int = int(max(1, k_period))
        self.m_max: int = int(max(1, m_max))

        # fixed constants (non-essential hyperparameters)
        self._lambda_set = (
            np.sqrt(2) / 2.0,  # ~0.7071
            np.sqrt(3) / 2.0,  # ~0.8660
            (1.0 + np.sqrt(5.0)) / 4.0,  # ~0.8090
        )
        self._dither: float = 0.02  # small multiplicative dither to reduce fusion

    # ---------------- utility helpers ----------------
    def _L(self, x: np.ndarray) -> int:
        return int(x.shape[0])

    def _feature(self, x: np.ndarray, idx: int) -> float:
        L = self._L(x)
        if L == 0:
            return 0.0
        return float(x[idx % L])

    def _base_index_map(self, nfeat: int) -> List[int]:
        # spread wires over feature slots deterministically
        return [int(np.floor(i * nfeat / max(1, self.n_qubits))) % nfeat for i in range(self.n_qubits)]

    def _checkerboard_edges(self, parity: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        start = parity % 2
        for i in range(start, self.n_qubits - 1, 2):
            edges.append((i, i + 1))
        return edges

    def _canonical_distance(self, d: int) -> int:
        n = self.n_qubits
        d = int(abs(d) % n)
        if d == 0:
            d = 1
        if d > n - d:
            d = n - d
        return d

    def _offset_pool(self) -> List[int]:
        # deterministic pool emphasizing long-range coverage
        n = self.n_qubits
        if n <= 2:
            return [1]
        cand = {
            self._canonical_distance(int(round(n / 2))),
            self._canonical_distance(int(round(n / 3))),
            self._canonical_distance(int(round(n * 2 / 5))),
            self._canonical_distance(int(round(n * 3 / 5))),
            self._canonical_distance(max(1, int(round(n / 2) - 1))),
            self._canonical_distance(max(1, int(round(n / 3) + 1))),
        }
        pool = sorted(cand)
        # keep modest pool size (practical defaults |D_pool|<=8)
        return pool[:6]

    def _distance_edges(self, d: int) -> List[Tuple[int, int]]:
        # build unique undirected pairs for given distance
        n = self.n_qubits
        edges: List[Tuple[int, int]] = []
        for i in range(n):
            j = (i + d) % n
            if i < j:
                edges.append((i, j))
        return edges

    def _greedy_matchings(self, edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        # partition edges into disjoint matchings using a deterministic greedy strategy
        remaining = edges.copy()
        matchings: List[List[Tuple[int, int]]] = []
        while remaining:
            used = set()
            matching: List[Tuple[int, int]] = []
            for (u, v) in list(remaining):
                if (u not in used) and (v not in used):
                    matching.append((u, v))
                    used.add(u)
                    used.add(v)
            # remove chosen edges
            remaining = [e for e in remaining if (e[0] in used) or (e[1] in used) is False]
            # Actually remove edges in matching; the above condition is reversed
            rem: List[Tuple[int, int]] = []
            used2 = set()
            for e in edges:
                if e not in matching:
                    used2.add(e)
            # reconstruct remaining properly
            remaining = [e for e in edges if e not in matching]
            edges = remaining.copy()
            matchings.append(matching)
        return matchings

    def _pair_channel(self, x: np.ndarray, fa: int, fb: int, lam: float, sgn: int) -> Tuple[float, float]:
        # linear channel and analytic max for normalization
        ell = self._feature(x, fa) + sgn * lam * self._feature(x, fb)
        cmax = 1.0 + abs(lam)
        return ell, cmax

    def _axis_kind(self, layer: int) -> str:
        # XX on even layers, YY on odd; every k_period-th odd layer use ZX
        if layer % 2 == 0:
            return "XX"
        odd_block = (layer // 2) + 1
        if odd_block % self.k_period == 0:
            return "ZX"
        return "YY"

    def _dither_factor(self, layer: int, micro: int) -> float:
        return 1.0 + self._dither * float(np.sin(2.0 * np.pi * (layer + 1) * (micro + 1) / (self.depth + 1.0) + 0.17))

    # ---------------- feature map circuit ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x).ravel()
        L = self._L(x)
        if L == 0:
            return

        base_idx = self._base_index_map(L)
        offsets = self._offset_pool()

        for p in range(self.depth):
            scale = 1.0 + self.eta * float(p)
            lam = self._lambda_set[p % len(self._lambda_set)]

            # ----- (1) Local ZZ checkerboard -----
            parity = p % 2
            loc_edges = self._checkerboard_edges(parity)
            for (i, j) in loc_edges:
                # rotating prefix start (feature shift) per layer
                shift = (3 * p + 7 * i + 11 * j) % L
                fa = (base_idx[i] + shift) % L
                fb = (base_idx[j] + shift + 13) % L
                sgn = 1 if ((i + j + p) % 2 == 0) else -1
                ell, cmax = self._pair_channel(x, fa, fb, lam, sgn)
                phi = 2.0 * np.pi * self.alpha_local * scale * (ell / cmax)
                qml.IsingZZ(phi=phi, wires=(i, j))

            # ----- (2) Long-range checkerboard (bounded merge) -----
            d = offsets[p % len(offsets)] if offsets else 1
            all_edges = self._distance_edges(d)
            matchings = self._greedy_matchings(all_edges)
            # enforce bounded micro-steps (M_max)
            for m, matching in enumerate(matchings[: self.m_max]):
                axis = self._axis_kind(p)
                lam_lr = self._lambda_set[(p + m) % len(self._lambda_set)]
                mul = self._dither_factor(p, m)
                for (i, j) in matching:
                    shift = (5 * p + 17 * i + 23 * j + 3 * m) % L
                    fa = (base_idx[i] + shift) % L
                    fb = (base_idx[j] + shift + 19) % L
                    sgn = 1 if (((i * 3 + j * 5 + p + m) % 2) == 0) else -1
                    ell, cmax = self._pair_channel(x, fa, fb, lam_lr, sgn)
                    phi = 2.0 * np.pi * self.alpha_lr * scale * mul * (ell / cmax)

                    if axis == "XX":
                        qml.IsingXX(phi=phi, wires=(i, j))
                    elif axis == "YY":
                        qml.IsingYY(phi=phi, wires=(i, j))
                    else:  # ZX via conjugation on second wire
                        qml.Hadamard(wires=j)
                        qml.IsingZZ(phi=phi, wires=(i, j))
                        qml.Hadamard(wires=j)

            # ----- (3) Single-qubit Z phases (mild) -----
            for i in range(self.n_qubits):
                shift = (13 * p + 29 * i) % L
                fi = (base_idx[i] + shift) % L
                phi_s = 2.0 * np.pi * self.alpha_single * (1.0 + 0.5 * self.eta * float(p)) * self._feature(x, fi)
                qml.RZ(phi=phi_s, wires=i)
