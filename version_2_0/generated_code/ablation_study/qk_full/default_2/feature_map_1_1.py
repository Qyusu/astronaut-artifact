import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class AMXCMRPQFMv12(BaseFeatureMap):
    """AMX-CMRP-QFM v1.2 — Canonical‑Embedded, Overlapping Blockwise Ancilla‑Mixed
    Coherent Multi‑Head Random‑Projection Feature Map.

    Deterministic, non-trainable feature map with overlapping window mixers, Hadamard
    orthogonalized contrasts, and layered cyclic partitions. Works for any number of qubits
    (>=2) and designed to perform strongly on a 10-qubit noiseless simulator.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of re-upload layers. Controls circuit depth. Default 2.
        gamma (float, optional): Z-encoding strength for work-qubit projections. Default ~0.9π.
        eta (float, optional): X-encoding strength for work-qubit projections. Default ~0.6π.
        overlap_ratio (float, optional): target window overlap fraction in (0,1). Default 0.5.
        seed (int, optional): deterministic seed to set projection patterning. Default 13.

    Notes:
        - All parameters are fixed (non-trainable). Linearity in inputs is preserved.
        - The map dynamically partitions qubits into ancillas and work qubits.
    """

    # Fixed design constants (non-essential as init args)
    INPUT_DIM: int = 80
    SMOOTH_EPS: float = 0.05  # deterministic smoothing for ancilla weights
    DELTA_CYCLE: Tuple[float, ...] = (np.pi / 8.0, np.pi / 5.0, np.pi / 4.0)
    CTRL_ENC_SCALE: float = 0.3 * np.pi  # strength for controlled encodings

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 2,
        gamma: float = 0.9 * np.pi,
        eta: float = 0.6 * np.pi,
        overlap_ratio: float = 0.5,
        seed: int = 13,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.overlap_ratio: float = float(np.clip(overlap_ratio, 0.1, 0.9))
        self.seed: int = int(seed)

        # Dynamic logical partition: ancillas (m0) + work (Q0)
        self.m0, self.Q0 = self._choose_logical_partition(self.n_qubits)
        # Wire layout: [ancillas | work]
        self.ancilla_wires: List[int] = list(range(self.m0))
        self.work_wires: List[int] = list(range(self.m0, self.m0 + self.Q0))

        # Overlapping windows over work qubits
        self.Q_w, self.stride = self._choose_window_params(self.Q0, self.overlap_ratio)

        # Precompute global sign reference vector for smoothing (length = INPUT_DIM)
        self._H_size: int = 1 << int(np.ceil(np.log2(self.INPUT_DIM)))  # next pow2
        self.global_sign_vec: np.ndarray = self._hadamard_row(self.INPUT_DIM, idx=self.seed)

    # ----------------------------- helpers ---------------------------------
    def _choose_logical_partition(self, n_qubits: int) -> Tuple[int, int]:
        # Aim for m0 ~ floor(log2(n_qubits)) but ensure at least one work qubit, ideally >=2
        m0 = max(1, int(np.floor(np.log2(max(2, n_qubits)))))
        # keep ancillas moderate
        m0 = min(m0, 5)
        while m0 > n_qubits - 1:
            m0 -= 1
        Q0 = max(1, n_qubits - m0)
        # Prefer at least two work qubits if possible by trimming ancillas
        if Q0 < 2 and n_qubits >= 3 and m0 >= 2:
            m0 -= 1
            Q0 = n_qubits - m0
        return m0, Q0

    def _choose_window_params(self, Q0: int, overlap_ratio: float) -> Tuple[int, int]:
        if Q0 <= 2:
            return Q0, 1
        Q_w = max(2, int(np.ceil(0.6 * Q0)))  # window size ~60% of work qubits
        # stride chosen to achieve closest to desired overlap: overlap = 1 - stride/Q_w
        ideal_stride = max(1, int(round(Q_w * (1.0 - overlap_ratio))))
        stride = max(1, min(Q_w, ideal_stride))
        return Q_w, stride

    def _hadamard_row(self, length: int, idx: int) -> np.ndarray:
        """Return first `length` entries of Sylvester-Hadamard row `idx` as +/-1."""
        n = self._H_size
        r = idx % n
        out = np.empty(length, dtype=float)
        # H[r,c] = (-1)^{popcount(r & c)} for c in [0, n)
        for c in range(length):
            out[c] = 1.0 if (bin((r & c)).count("1") % 2 == 0) else -1.0
        return out

    def _windows(self, Q0: int, Q_w: int, stride: int, layer_shift: int) -> List[List[int]]:
        if Q0 <= Q_w:
            return [list(range(Q0))]
        wins = []
        start = layer_shift % Q0
        while True:
            win = [(start + i) % Q0 for i in range(Q_w)]
            wins.append(win)
            start = (start + stride) % Q0
            if start % Q0 == (layer_shift % Q0):
                break
        return wins

    def _normalize_l1(self, v: np.ndarray) -> np.ndarray:
        s = np.sum(np.abs(v))
        if s <= 1e-12:
            return v
        return v / s

    def _project(self, x: np.ndarray, idx: int) -> float:
        # Deterministic +/-1 projection, L1-normalized so |dot|<=1 for x in [0,1]
        w = self._hadamard_row(self.INPUT_DIM, idx)
        w = self._normalize_l1(w)
        return float(np.dot(w, x))

    def _ancilla_weight(self, x: np.ndarray, features_mask: np.ndarray, base_idx: int) -> float:
        # Build masked hadamard +/-1 vector, smooth with global sign, L1 normalize
        w = self._hadamard_row(self.INPUT_DIM, base_idx)
        w = w * features_mask.astype(float)
        if np.any(features_mask):
            g = self.global_sign_vec * features_mask.astype(float)
            w = (1.0 - self.SMOOTH_EPS) * w + self.SMOOTH_EPS * g
        w = self._normalize_l1(w)
        return float(np.dot(w, x))

    def _feature_mask_for_window(self, window_qubits: List[int]) -> np.ndarray:
        # Map features to work qubits via j % Q0; mask features that fall into this window
        mask = np.zeros(self.INPUT_DIM, dtype=bool)
        if self.Q0 <= 0:
            return mask
        for j in range(self.INPUT_DIM):
            q_assigned = j % self.Q0
            if q_assigned in window_qubits:
                mask[j] = True
        return mask

    # --------------------------- circuit body -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the AMX-CMRP-QFM v1.2 feature map.
        The input data is a sample reduced to 80 features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare and normalize input to expected length (pad/truncate deterministically)
        x = np.asarray(x, dtype=float).ravel()
        if x.size < self.INPUT_DIM:
            pad = np.zeros(self.INPUT_DIM - x.size, dtype=float)
            x = np.concatenate([x, pad])
        elif x.size > self.INPUT_DIM:
            x = x[: self.INPUT_DIM]

        # Split wires
        anc = self.ancilla_wires
        wrk = self.work_wires

        # Initialize: Hadamard on ancillas and work (canonical embedding flavor)
        for a in anc:
            qml.Hadamard(wires=a)
        for q in wrk:
            qml.Hadamard(wires=q)

        # Layered encoding with overlapping windows and ancilla mixing
        for layer in range(self.n_layers):
            # Compute overlapping windows with a cyclic layer shift
            layer_shift = (layer * (self.stride // 2 + 1)) % max(1, self.Q0)
            windows = self._windows(self.Q0, self.Q_w, self.stride, layer_shift)
            B = max(1, len(windows))

            # Work-qubit local projections (linear in x)
            for qi, q in enumerate(wrk):
                # Deterministic indices for Hadamard sign rows
                idx_rx = (self.seed + 101 * (layer + 1) + 17 * (qi + 1)) % self._H_size
                idx_rz = (self.seed + 211 * (layer + 1) + 29 * (qi + 1)) % self._H_size
                theta_x = self.eta * self._project(x, idx_rx)
                theta_z = self.gamma * self._project(x, idx_rz)
                qml.RX(phi=theta_x, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # Fixed entanglement within each window (ring of CZ)
            for win in windows:
                if len(win) >= 2:
                    for i in range(len(win)):
                        q1 = wrk[win[i]]
                        q2 = wrk[win[(i + 1) % len(win)]]
                        qml.CZ(wires=[q1, q2])

            # Ancilla mixer: H_A -> diag RZ(δ_a * weighted proj) -> H_A
            for a in anc:
                qml.Hadamard(wires=a)
            for ai, a in enumerate(anc):
                # Assign ancilla to a window cyclically across layers
                win_idx = (ai + layer) % B
                win_qubits = windows[win_idx]
                feat_mask = self._feature_mask_for_window(win_qubits)
                base_idx = (self.seed + 37 * (layer + 1) + 73 * (ai + 1)) % self._H_size
                proj = self._ancilla_weight(x, feat_mask, base_idx)
                delta = self.DELTA_CYCLE[ai % len(self.DELTA_CYCLE)]
                qml.RZ(phi=delta * proj, wires=a)
            for a in anc:
                qml.Hadamard(wires=a)

            # Coherent multi-head coupling via controlled encodings within assigned windows
            # Deterministic small-angle controlled RX/ RZ from each ancilla to its window
            for ai, a in enumerate(anc):
                win_idx = (ai + layer) % B
                win_qubits = windows[win_idx]
                for local_pos, wq in enumerate(win_qubits):
                    q_wire = wrk[wq]
                    idx_cx = (self.seed + 331 * (layer + 1) + 19 * (ai + 1) + 7 * (local_pos + 1)) % self._H_size
                    idx_cz = (self.seed + 443 * (layer + 1) + 23 * (ai + 1) + 11 * (local_pos + 1)) % self._H_size
                    ang_cx = 0.5 * self.CTRL_ENC_SCALE * self._project(x, idx_cx)
                    ang_cz = 0.5 * self.CTRL_ENC_SCALE * self._project(x, idx_cz)
                    # Use native controlled rotations to avoid custom decomposition
                    qml.CRX(phi=ang_cx, wires=[a, q_wire])
                    qml.CRZ(phi=ang_cz, wires=[a, q_wire])

            # Lightweight cross-window entanglement shuffle (optional but fixed)
            if self.Q0 >= 2:
                # Pair first half with second half (wrap if odd)
                half = self.Q0 // 2
                for i in range(half):
                    q1 = wrk[i]
                    q2 = wrk[(i + half) % self.Q0]
                    qml.CZ(wires=[q1, q2])

        # Final balancing rotations (fixed, x-independent) to improve spread
        for q in wrk:
            qml.RY(phi=0.25 * np.pi, wires=q)
        for a in anc:
            qml.RX(phi=0.25 * np.pi, wires=a)
