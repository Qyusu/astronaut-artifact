import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Tuple


class ABShiftMixRMK99FeatureMap(BaseFeatureMap):
    """AB‑Shift‑Mix‑RMK99 (refined) feature map.

    Linear, non-trainable embedding with stride-locked finite-difference rows,
    RM/Kerdock-style mask bank, alternating CZ echoes and shifted CNOT ladders,
    and cyclic/Gray axis scheduling. Independent of qubit count.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of encoding layers (circuit depth). Default 3.
        s_set (Optional[List[int]], optional): stride set for echo shells and row families. Default [1, 2, 4].
        c_pre (float, optional): pre-echo rotation scale in radians. Default 0.28*pi.
        c_A (float, optional): center-A (CZ) rotation scale in radians. Default 0.34*pi.
        c_B (float, optional): center-B (CNOT) rotation scale in radians. Default 0.36*pi.
        c_post (float, optional): post-echo rotation scale in radians. Default 0.22*pi.
        seed (int, optional): deterministic seed for mask-bank generation. Default 2027.
        axis_mode (str, optional): axis scheduling mode: 'cycle' or 'gray'. Default 'cycle'.
    """

    # fixed constants
    _EPS: float = 1e-8
    _MASK_COUNT: int = 256  # mask bank size
    _INPUT_SCALE: float = 2.0  # map [0,1] -> [-1,1]

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        s_set: Optional[List[int]] = None,
        c_pre: float = 0.28 * np.pi,
        c_A: float = 0.34 * np.pi,
        c_B: float = 0.36 * np.pi,
        c_post: float = 0.22 * np.pi,
        seed: int = 2027,
        axis_mode: str = "cycle",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.layers: int = int(layers)
        self.s_set: List[int] = [1, 2, 4] if s_set is None else list(s_set)
        self.c_pre: float = float(c_pre)
        self.c_A: float = float(c_A)
        self.c_B: float = float(c_B)
        self.c_post: float = float(c_post)
        self.seed: int = int(seed)
        self.axis_mode: str = str(axis_mode)
        # caches keyed by input dimension
        self._prepared_dim: Optional[int] = None
        self._row_pool: Optional[np.ndarray] = None  # (R, d)
        self._mask_bank: Optional[np.ndarray] = None  # (M, d) in {+1,-1}

    # ---------------------------- helpers ---------------------------- #
    def _hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1.0]])
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H

    def _build_row_pool(self, d: int) -> np.ndarray:
        rows: List[np.ndarray] = []
        # stride-locked width-3 triads and width-5 stencil
        for s in self.s_set:
            for o in range(d):
                # triad gradient [-1, 0, +1]
                r = np.zeros(d, dtype=float)
                idx = [(o) % d, (o + s) % d, (o + 2 * s) % d]
                coeff = [-1.0, 0.0, +1.0]
                for t, c in zip(idx, coeff):
                    r[t] += c
                r -= np.mean(r)
                r /= (np.linalg.norm(r) + self._EPS)
                rows.append(r)
                # 5-point [1, -4, 6, -4, 1]
                r5 = np.zeros(d, dtype=float)
                idx5 = [
                    (o - 2 * s) % d,
                    (o - 1 * s) % d,
                    (o) % d,
                    (o + 1 * s) % d,
                    (o + 2 * s) % d,
                ]
                coeff5 = [1.0, -4.0, 6.0, -4.0, 1.0]
                for t, c in zip(idx5, coeff5):
                    r5[t] += c
                r5 -= np.mean(r5)
                r5 /= (np.linalg.norm(r5) + self._EPS)
                rows.append(r5)
        # low-frequency global bank (cos/sin)
        for k in range(1, 5):
            j = np.arange(d)
            for vec in (np.cos(2 * np.pi * k * j / d), np.sin(2 * np.pi * k * j / d)):
                v = vec - np.mean(vec)
                v = v / (np.linalg.norm(v) + self._EPS)
                rows.append(v)
        return np.stack(rows, axis=0)

    def _build_mask_bank(self, d: int) -> np.ndarray:
        rng = np.random.RandomState(self.seed)
        M = self._MASK_COUNT
        # structured part from Hadamard
        HN = 1
        while HN < max(64, d):
            HN *= 2
        H = self._hadamard(HN)
        masks = np.empty((M, d), dtype=float)
        take = min(HN, M)
        masks[:take, :] = np.sign(H[:take, :d])
        if take < M:
            masks[take:, :] = rng.choice([-1.0, 1.0], size=(M - take, d))
        return masks

    def _prepare_if_needed(self, d: int) -> None:
        if self._prepared_dim == d and self._row_pool is not None and self._mask_bank is not None:
            return
        self._row_pool = self._build_row_pool(d)
        self._mask_bank = self._build_mask_bank(d)
        self._prepared_dim = d

    # axis scheduling
    def _axis_from_cycle(self, idx: int) -> int:
        # cycle G = [X, Y, Z, Y]
        return [0, 1, 2, 1][idx % 4]

    def _gray(self, i: int) -> int:
        return i ^ (i >> 1)

    def _axis_for(self, stage: str, q: int, l: int) -> int:
        if self.axis_mode == "gray":
            gq = self._gray(q)
            if stage == "A":
                return (gq + l) % 3
            if stage == "B":
                return (gq + 2 * l + 1) % 3
            # pre/post use Z mainly to stabilize spectra
            return 2
        # cycle mode
        if stage in ("pre", "post"):
            return self._axis_from_cycle(l + q)
        if stage == "A":
            return self._axis_from_cycle(l + 2 * q)
        return self._axis_from_cycle(1 + l + q)  # B

    def _rot_gate(self, axis_id: int):
        return [qml.RX, qml.RY, qml.RZ][axis_id]

    # deterministic assignment (row, mask) per (layer, wire, stage)
    def _assign_indices(self, l: int, q: int, stage: str) -> Tuple[int, int]:
        assert self._row_pool is not None and self._mask_bank is not None
        R = self._row_pool.shape[0]
        M = self._mask_bank.shape[0]
        if stage == "pre":
            a, b, c = 17, 31, 7
        elif stage == "A":
            a, b, c = 29, 13, 11
        elif stage == "B":
            a, b, c = 37, 19, 23
        else:  # post
            a, b, c = 43, 17, 5
        r_idx = (a * l + b * q + c) % R
        m_idx = ((a + 5) * l + (b + 3) * q + (c + 11)) % M
        return r_idx, m_idx

    def _angle_linear(self, x_tilde: np.ndarray, l: int, q: int, stage: str, base_scale: float) -> float:
        r_idx, m_idx = self._assign_indices(l=l, q=q, stage=stage)
        r = self._row_pool[r_idx]
        m = self._mask_bank[m_idx]
        r_masked = r * m
        denom = max(self._EPS, np.linalg.norm(r_masked, ord=1))
        # mild per-layer attenuation to spread spectrum
        layer_gain = max(0.75, 1.0 - 0.07 * l)
        return float(layer_gain * base_scale * np.dot(r_masked, x_tilde) / denom)

    # entangling echoes
    def _echo_cz(self, s: int) -> None:
        n = self.n_qubits
        if n <= 1:
            return
        dist = s % n
        if dist == 0:
            return
        for q in range(n):
            qml.CZ(wires=[q, (q + dist) % n])
            qml.CZ(wires=[(q + dist) % n, (q + 2 * dist) % n])

    def _echo_cnot_shifted(self, s: int, shift: int = 1) -> None:
        n = self.n_qubits
        if n <= 1:
            return
        dist = s % n
        if dist == 0:
            return
        start = shift % n
        for k in range(n):
            q = (start + k) % n
            ctrl = q
            tgt = (q + dist) % n
            qml.CNOT(wires=[ctrl, tgt])
            ctrl2 = tgt
            tgt2 = (tgt + dist) % n
            qml.CNOT(wires=[ctrl2, tgt2])

    # ----------------------------- circuit ---------------------------- #
    def feature_map(self, x: np.ndarray) -> None:
        """Create the AB‑Shift‑Mix‑RMK99 (refined) feature map circuit.
        Input x is 80-D in [0,1], but any dimension is supported.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        d = int(x.shape[0])
        self._prepare_if_needed(d)
        # linear preprocessing: center and scale to [-1,1]
        x_tilde = self._INPUT_SCALE * (x.astype(float) - 0.5)

        # layers
        for l in range(self.layers):
            # pre uploads
            for q in range(self.n_qubits):
                axis_id = self._axis_for(stage="pre", q=q, l=l)
                angle = self._angle_linear(x_tilde=x_tilde, l=l, q=q, stage="pre", base_scale=self.c_pre)
                self._rot_gate(axis_id)(phi=angle, wires=q)

            # choose order: odd layers A then B, even layers B then A
            order_AB = ("A", "B") if (l % 2 == 1) else ("B", "A")

            for block in order_AB:
                if block == "A":
                    for s in self.s_set:
                        self._echo_cz(s)
                        for q in range(self.n_qubits):
                            axis_id = self._axis_for(stage="A", q=q, l=l)
                            angle = self._angle_linear(x_tilde=x_tilde, l=l, q=q, stage="A", base_scale=self.c_A)
                            self._rot_gate(axis_id)(phi=angle, wires=q)
                        self._echo_cz(s)
                else:  # B
                    for s in self.s_set:
                        self._echo_cnot_shifted(s, shift=1)
                        for q in range(self.n_qubits):
                            axis_id = self._axis_for(stage="B", q=q, l=l)
                            angle = self._angle_linear(x_tilde=x_tilde, l=l, q=q, stage="B", base_scale=self.c_B)
                            self._rot_gate(axis_id)(phi=angle, wires=q)
                        self._echo_cnot_shifted(s, shift=1)

            # post uploads
            for q in range(self.n_qubits):
                axis_id = self._axis_for(stage="post", q=q, l=l)
                angle = self._angle_linear(x_tilde=x_tilde, l=l, q=q, stage="post", base_scale=self.c_post)
                self._rot_gate(axis_id)(phi=angle, wires=q)
