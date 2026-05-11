import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional, Dict


class EncoreBCHDSFeatureMap(BaseFeatureMap):
    """ENCORE-BCH-DS: Gray-code uploads + echoed RZX/RYZ with sparse BCH booster and dataset-calibrated scaling.

    - Independent of n_qubits; tested target: n_qubits=10.
    - Angles are linear in x and non-trainable; per-row scalings are fixed at init.

    Args:
        n_qubits: number of qubits
        n_layers: number of ENCORE layers (depth)
        input_dim: input feature dimension (default 80)
        calibration_data: optional held-out subset (N, input_dim) for dataset-calibrated scaling. If None, use L1 bounds.
        steps: optional list of ring-chord steps for entanglers; if None, defaults to [1, floor(n/2), floor(n/3)].
        alpha: optional per-layer pre-upload amplitudes (defaults [0.45,0.40,0.35]*pi truncated/extended to n_layers)
        beta: optional per-layer post-upload amplitudes (defaults [0.40,0.35,0.30]*pi)
        gamma1: optional per-layer amplitudes for RZX in echoed pair (defaults [0.30,0.26,0.24]*pi)
        gamma2: optional per-layer amplitudes for RYZ in echoed pair (defaults [0.28,0.24,0.22]*pi)
        eps: optional per-layer RX amplitudes in BCH booster (defaults [0.12,0.10,0.08]*pi)
        delta: optional per-layer RZZ amplitudes in BCH booster (defaults [0.14,0.12,0.10]*pi)
    """

    # Row is represented as (indices, weights), both np.ndarray
    Row = Tuple[np.ndarray, np.ndarray]

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        input_dim: int = 80,
        calibration_data: Optional[np.ndarray] = None,
        steps: Optional[List[int]] = None,
        alpha: Optional[np.ndarray] = None,
        beta: Optional[np.ndarray] = None,
        gamma1: Optional[np.ndarray] = None,
        gamma2: Optional[np.ndarray] = None,
        eps: Optional[np.ndarray] = None,
        delta: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.L: int = int(n_layers)
        self.d: int = int(input_dim)
        self._eps_floor: float = 1e-6
        self._angle_clip: float = 0.95 * np.pi

        # Gray-code axis cycle
        self._axes_cycle: Tuple[str, str, str, str] = ("X", "Y", "Z", "Y")

        # Entangling steps (ring-chord)
        if steps is None:
            steps = [1, max(1, self.n_qubits // 2), max(1, self.n_qubits // 3)]
        # De-duplicate while preserving order
        seen_s = set()
        self.steps: List[int] = []
        for s in steps:
            if s not in seen_s:
                self.steps.append(int(s))
                seen_s.add(int(s))

        # Per-layer amplitude schedules (fixed, non-trainable)
        def _sched(defaults: List[float], L: int) -> np.ndarray:
            if len(defaults) >= L:
                arr = np.array(defaults[:L], dtype=float)
            else:
                # extend by last value
                arr = np.array(defaults + [defaults[-1]] * (L - len(defaults)), dtype=float)
            return arr * np.pi

        if alpha is None:
            alpha = _sched([0.45, 0.40, 0.35], self.L)
        if beta is None:
            beta = _sched([0.40, 0.35, 0.30], self.L)
        if gamma1 is None:
            gamma1 = _sched([0.30, 0.26, 0.24], self.L)
        if gamma2 is None:
            gamma2 = _sched([0.28, 0.24, 0.22], self.L)
        if eps is None:
            eps = _sched([0.12, 0.10, 0.08], self.L)
        if delta is None:
            delta = _sched([0.14, 0.12, 0.10], self.L)

        self.alpha = np.asarray(alpha, dtype=float).reshape(self.L)
        self.beta = np.asarray(beta, dtype=float).reshape(self.L)
        self.gamma1 = np.asarray(gamma1, dtype=float).reshape(self.L)
        self.gamma2 = np.asarray(gamma2, dtype=float).reshape(self.L)
        self.eps = np.asarray(eps, dtype=float).reshape(self.L)
        self.delta = np.asarray(delta, dtype=float).reshape(self.L)

        # Walsh mask bits (Rademacher family)
        self._walsh_bits = max(1, int(np.ceil(np.log2(self.d))))

        # Deterministic co-prime offsets per layer for tiling
        self._q_offsets = self._layer_coprimes(self.L, self.d)

        # Build ring-chord pair list once (same for all layers)
        self.pairs: List[Tuple[int, int]] = self._build_pairs(self.steps)

        # BCH subset per layer: take one of every 3 edges with layer-dependent offset
        self.pairs_B: List[List[int]] = [
            [idx for idx in range(len(self.pairs)) if (idx % 3) == (l % 3)] for l in range(self.L)
        ]

        # Base offsets per family to diversify deterministic tiling across rows
        self._base_offsets: Dict[str, int] = {
            "pre": 0,
            "post": self.d // 3,
            "w1": self.d // 5,
            "w2": (2 * self.d) // 5,
            "bcha": (3 * self.d) // 5,
            "bchb": (4 * self.d) // 5,
        }

        # Pre-build all row definitions used by the circuit (per layer, per slot)
        self.rows_pre: List[List[EncoreBCHDSFeatureMap.Row]] = [
            [self._row_for_qubit_slot(l, q, kind="pre") for q in range(self.n_qubits)]
            for l in range(self.L)
        ]
        self.rows_post: List[List[EncoreBCHDSFeatureMap.Row]] = [
            [self._row_for_qubit_slot(l, q, kind="post") for q in range(self.n_qubits)]
            for l in range(self.L)
        ]
        self.rows_w1: List[List[EncoreBCHDSFeatureMap.Row]] = [
            [self._row_for_edge_slot(l, e, kind="w1") for e in range(len(self.pairs))]
            for l in range(self.L)
        ]
        self.rows_w2: List[List[EncoreBCHDSFeatureMap.Row]] = [
            [self._row_for_edge_slot(l, e, kind="w2") for e in range(len(self.pairs))]
            for l in range(self.L)
        ]
        self.rows_bcha: List[List[EncoreBCHDSFeatureMap.Row]] = [
            [self._row_for_edge_slot(l, e, kind="bcha") for e in self.pairs_B[l]]
            for l in range(self.L)
        ]
        self.rows_bchb: List[List[EncoreBCHDSFeatureMap.Row]] = [
            [self._row_for_edge_slot(l, e, kind="bchb") for e in self.pairs_B[l]]
            for l in range(self.L)
        ]

        # Dataset-calibrated per-row scales (or L1 bounds if no calibration)
        Xc = None
        if calibration_data is not None:
            Xc = np.asarray(calibration_data, dtype=float)
            if Xc.ndim != 2:
                raise ValueError("calibration_data must be 2D (N, d)")
            if Xc.shape[1] < self.d:
                pad = np.zeros((Xc.shape[0], self.d - Xc.shape[1]), dtype=float)
                Xc = np.concatenate([Xc, pad], axis=1)
            elif Xc.shape[1] > self.d:
                Xc = Xc[:, : self.d]

        self.s_pre = self._compute_scales(self.rows_pre, Xc)
        self.s_post = self._compute_scales(self.rows_post, Xc)
        self.s_w1 = self._compute_scales(self.rows_w1, Xc)
        self.s_w2 = self._compute_scales(self.rows_w2, Xc)
        self.s_bcha = self._compute_scales(self.rows_bcha, Xc)
        self.s_bchb = self._compute_scales(self.rows_bchb, Xc)

    # -------------------- helpers: arithmetic and structure --------------------
    def _gcd(self, a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    def _layer_coprimes(self, count: int, modulus: int) -> List[int]:
        out: List[int] = []
        k = 1
        while len(out) < count:
            if self._gcd(k, modulus) == 1:
                out.append(k)
            k += 2
        return out

    def _build_pairs(self, steps: List[int]) -> List[Tuple[int, int]]:
        n = self.n_qubits
        seen = set()
        pairs: List[Tuple[int, int]] = []
        for s in steps:
            for i in range(n):
                j = (i + s) % n
                a, b = (i, j) if i < j else (j, i)
                if a == b:
                    continue
                if (a, b) not in seen:
                    seen.add((a, b))
                    pairs.append((a, b))
        return pairs

    def _walsh_sign(self, layer: int, j: int) -> float:
        bit = layer % self._walsh_bits
        return 1.0 if ((j >> bit) & 1) == 0 else -1.0

    def _gray_axes(self, l: int, q: int) -> Tuple[str, str]:
        G = self._axes_cycle
        return G[(l + q) % 4], G[(l + q + 1) % 4]

    def _axis_gate(self, axis: str):
        if axis == "X":
            return qml.RX
        if axis == "Y":
            return qml.RY
        if axis == "Z":
            return qml.RZ
        raise ValueError(f"Unknown axis {axis}")

    # -------------------- helpers: row generation --------------------
    def _one_hot_row(self, idx: int) -> Row:
        idx = int(idx) % self.d
        return np.array([idx], dtype=int), np.array([1.0], dtype=float)

    def _window_row(self, start: int, width: int) -> Row:
        width = max(1, int(width))
        inds = (np.arange(width, dtype=int) + int(start)) % self.d
        weights = np.full(width, 1.0 / float(width), dtype=float)
        return inds, weights

    def _dct_row(self, freq: int, phase: float = 0.0) -> Row:
        j = np.arange(self.d, dtype=float)
        w = np.cos((2.0 * np.pi * float(freq) * j / float(self.d)) + float(phase))
        # Normalize to unit L1 for a conservative bound and consistent scaling
        denom = np.sum(np.abs(w))
        w = w / (denom if denom > 0 else 1.0)
        inds = np.arange(self.d, dtype=int)
        return inds, w.astype(float)

    def _slot_index(self, l: int, slot: int, kind: str) -> int:
        base = self._base_offsets[kind]
        qoff = self._q_offsets[l]
        return int((slot * qoff + (base + l)) % self.d)

    def _row_for_qubit_slot(self, l: int, q: int, kind: str) -> Row:
        sidx = self._slot_index(l, l * self.n_qubits + q, kind)
        # Cycle local window sizes for coverage and low coherence
        cycle = [1, 2, 4]
        width = cycle[(q + (0 if kind == "pre" else 1)) % len(cycle)]
        return self._window_row(start=sidx, width=width)

    def _row_for_edge_slot(self, l: int, e: int, kind: str) -> Row:
        sidx = self._slot_index(l, l * max(1, len(self.pairs)) + e, kind)
        if kind in ("w1",):
            return self._window_row(start=sidx, width=2)
        if kind in ("w2",):
            return self._window_row(start=sidx, width=4)
        if kind == "bcha":
            return self._one_hot_row(idx=sidx)
        if kind == "bchb":
            # Diverse global row via DCT with layer/edge-dependent freq and phase
            freq = 1 + ((e + 2 * l) % max(2, self.d // 8))
            phase = (np.pi / 4.0) * ((l + e) % 2)
            return self._dct_row(freq=freq, phase=phase)
        # Fallback
        return self._one_hot_row(idx=sidx)

    # -------------------- helpers: scaling and masked dot --------------------
    def _masked_row(self, l: int, row: Row) -> Row:
        inds, w = row
        # Apply layer-dependent Walsh sign mask to weights
        signs = np.array([self._walsh_sign(layer=l, j=int(j)) for j in inds], dtype=float)
        return inds, w * signs

    def _compute_scales(self, rows: List[List[Row]], Xc: Optional[np.ndarray]) -> List[np.ndarray]:
        scales: List[np.ndarray] = []
        for l in range(self.L):
            rowset = rows[l]
            s_list: List[float] = []
            for row in rowset:
                inds, w = self._masked_row(l, row)
                if Xc is not None:
                    # Max over calibration set of |r^T x|
                    proj = Xc[:, inds] @ w
                    M = float(np.max(np.abs(proj)))
                    s_val = 1.0 / max(M, self._eps_floor)
                else:
                    # Conservative L1 bound since x in [0,1]
                    s_val = 1.0 / max(float(np.sum(np.abs(w))), self._eps_floor)
                s_list.append(s_val)
            scales.append(np.asarray(s_list, dtype=float))
        return scales

    def _dot_masked(self, l: int, row: Row, x: np.ndarray) -> float:
        inds, w = self._masked_row(l, row)
        return float(np.dot(w, x[inds]))

    # -------------------- helpers: decompositions --------------------
    def _apply_RZZ(self, i: int, j: int, theta: float) -> None:
        # Decomposition: CNOT(i,j) - RZ(j, theta) - CNOT(i,j)
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=theta, wires=j)
        qml.CNOT(wires=[i, j])

    def _apply_RZX(self, i: int, j: int, theta: float) -> None:
        # (I ⊗ H) RZZ(theta) (I ⊗ H) => exp(-i theta/2 Z ⊗ X)
        qml.H(wires=j)
        self._apply_RZZ(i=i, j=j, theta=theta)
        qml.H(wires=j)

    def _apply_RYZ(self, i: int, j: int, theta: float) -> None:
        # (RX_i(pi/2) ⊗ I) RZZ(theta) (RX_i(-pi/2) ⊗ I) => exp(-i theta/2 Y ⊗ Z)
        qml.RX(phi=np.pi / 2.0, wires=i)
        self._apply_RZZ(i=i, j=j, theta=theta)
        qml.RX(phi=-np.pi / 2.0, wires=i)

    # -------------------- helpers: twirl --------------------
    def _twirl_start(self, l: int) -> None:
        if l % 2 == 0:
            for w in range(self.n_qubits):
                qml.H(wires=w)
        else:
            # S on even wires, then H on all wires (diverse axis twirl)
            for w in range(self.n_qubits):
                if (w % 2) == 0:
                    qml.S(wires=w)
            for w in range(self.n_qubits):
                qml.H(wires=w)

    def _twirl_end(self, l: int) -> None:
        # Adjoint of start sequence
        if l % 2 == 0:
            for w in range(self.n_qubits):
                qml.H(wires=w)
        else:
            for w in range(self.n_qubits):
                qml.H(wires=w)
            for w in range(self.n_qubits):
                if (w % 2) == 0:
                    # S† is S three times
                    qml.S(wires=w)
                    qml.S(wires=w)
                    qml.S(wires=w)

    # -------------------- feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the ENCORE-BCH-DS feature map.

        Args:
            x: input data shape is (input_dim,).
        """
        # Prepare input vector (pad/truncate)
        x = np.asarray(x, dtype=float).ravel()
        if x.size < self.d:
            x = np.concatenate([x, np.zeros(self.d - x.size, dtype=float)])
        elif x.size > self.d:
            x = x[: self.d]

        n = self.n_qubits
        E = len(self.pairs)

        for l in range(self.L):
            # Start twirl T_l
            self._twirl_start(l)

            # Pre uploads: Gray-code axes
            for q in range(n):
                a_axis, _ = self._gray_axes(l=l, q=q)
                gate = self._axis_gate(a_axis)
                angle = self.alpha[l] * self.s_pre[l][q] * self._dot_masked(l, self.rows_pre[l][q], x)
                angle = float(np.clip(angle, -self._angle_clip, self._angle_clip))
                gate(phi=angle, wires=q)

            # Echoed non-commuting core
            # First CZ layer (E_l)
            for (i, j) in self.pairs:
                qml.CZ(wires=[i, j])

            # Apply RZX and RYZ per edge
            for e_idx, (i, j) in enumerate(self.pairs):
                theta1 = self.gamma1[l] * self.s_w1[l][e_idx] * self._dot_masked(l, self.rows_w1[l][e_idx], x)
                theta2 = self.gamma2[l] * self.s_w2[l][e_idx] * self._dot_masked(l, self.rows_w2[l][e_idx], x)
                theta1 = float(np.clip(theta1, -self._angle_clip, self._angle_clip))
                theta2 = float(np.clip(theta2, -self._angle_clip, self._angle_clip))
                self._apply_RZX(i=i, j=j, theta=theta1)
                self._apply_RYZ(i=i, j=j, theta=theta2)

            # Second CZ layer (E_l)
            for (i, j) in self.pairs:
                qml.CZ(wires=[i, j])

            # Sparse, time-symmetric BCH booster on subset E_l^B
            for idx_in_B, e_idx in enumerate(self.pairs_B[l]):
                i, j = self.pairs[e_idx]
                th_a = self.eps[l] * self.s_bcha[l][idx_in_B] * self._dot_masked(l, self.rows_bcha[l][idx_in_B], x)
                th_b = self.delta[l] * self.s_bchb[l][idx_in_B] * self._dot_masked(l, self.rows_bchb[l][idx_in_B], x)
                th_a = float(np.clip(th_a, -self._angle_clip, self._angle_clip))
                th_b = float(np.clip(th_b, -self._angle_clip, self._angle_clip))
                # U_BCH(i,j): RX_i(th_a) · RZZ_ij(th_b) · RX_i(-th_a) · RZZ_ij(-th_b)
                qml.RX(phi=th_a, wires=i)
                self._apply_RZZ(i=i, j=j, theta=th_b)
                qml.RX(phi=-th_a, wires=i)
                self._apply_RZZ(i=i, j=j, theta=-th_b)

            # Post uploads
            for q in range(n):
                _, b_axis = self._gray_axes(l=l, q=q)
                gate = self._axis_gate(b_axis)
                angle = self.beta[l] * self.s_post[l][q] * self._dot_masked(l, self.rows_post[l][q], x)
                angle = float(np.clip(angle, -self._angle_clip, self._angle_clip))
                gate(phi=angle, wires=q)

            # End twirl T_l^†
            self._twirl_end(l)
