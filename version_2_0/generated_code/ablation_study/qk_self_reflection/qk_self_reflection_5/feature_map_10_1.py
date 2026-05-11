import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Tuple


class MiXEchoStrideLockRMK99V2FeatureMap(BaseFeatureMap):
    """MiXEcho‑StrideLock‑RMK99 (refined v2) feature map.

    Linear, non-trainable data embedding with mixed CZ/CNOT echo shells,
    stride-locked finite-difference triads, deterministic mask bank, and
    Gray-coded single-axis uploads. Works for any number of qubits.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): circuit depth (number of encoding layers). Default 3.
        s_set (Optional[List[int]], optional): stride set for echo shells. Default [1, 2, 4].
        c_pre (float, optional): scaling coefficient (radians) for pre-echo single-qubit uploads. Default 0.28*pi.
        c_A (float, optional): scaling coefficient (radians) for A (CZ-echo) uploads. Default 0.34*pi.
        c_B (float, optional): scaling coefficient (radians) for B (CNOT-echo) uploads. Default 0.36*pi.
        c_post (float, optional): scaling coefficient (radians) for post-echo single-qubit uploads. Default 0.22*pi.
        seed (int, optional): deterministic seed for mask bank. Default 1337.
        axis_mode (str, optional): axis selection mode; 'gray' uses Gray-coded axes. Default 'gray'.
    """

    # fixed constants (not exposed as __init__ args)
    _EPS: float = 1e-8
    _MASK_COUNT: int = 256  # size of mask bank
    _THETA_CAP: float = 1.0  # used in linear scaling bound (dimensionless)
    _INPUT_SCALE: float = 2.0  # map [0,1] -> [-1,1] by 2*(x-0.5)

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        s_set: Optional[List[int]] = None,
        c_pre: float = 0.28 * np.pi,
        c_A: float = 0.34 * np.pi,
        c_B: float = 0.36 * np.pi,
        c_post: float = 0.22 * np.pi,
        seed: int = 1337,
        axis_mode: str = "gray",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.s_set: List[int] = [1, 2, 4] if s_set is None else list(s_set)
        self.c_pre: float = float(c_pre)
        self.c_A: float = float(c_A)
        self.c_B: float = float(c_B)
        self.c_post: float = float(c_post)
        self.seed: int = int(seed)
        self.axis_mode: str = str(axis_mode)
        # lazy-built banks keyed by input dimension
        self._prepared_dim: Optional[int] = None
        self._row_pool: Optional[np.ndarray] = None  # shape (R, d)
        self._mask_bank: Optional[np.ndarray] = None  # shape (M, d) in {+1,-1}

    # ---------------------------- builders ---------------------------- #
    def _gray(self, i: int) -> int:
        return i ^ (i >> 1)

    def _rot_gate(self, axis_id: int):
        if axis_id == 0:
            return qml.RX
        if axis_id == 1:
            return qml.RY
        return qml.RZ

    def _axis_for(self, stage: str, q: int, layer_idx: int) -> int:
        # 0->X, 1->Y, 2->Z
        if self.axis_mode != "gray":
            return 2  # fallback to Z-only uploads
        g = self._gray(q)
        if stage == "A":
            return (g + 2 * layer_idx + 1) % 3
        if stage == "B":
            return (g + layer_idx) % 3
        # pre/post single-axis Z
        return 2

    def _hadamard(self, n: int) -> np.ndarray:
        # Sylvester construction, n must be power of two
        H = np.array([[1.0]])
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H

    def _build_row_pool(self, d: int) -> np.ndarray:
        rows: List[np.ndarray] = []
        # stride-locked finite-difference triads and width-5 stencil
        for s in self.s_set:
            for o in range(d):
                # gradient-like triad: indices [o, o+s, o+2s] with coeffs [-1, 0, +1]
                r = np.zeros(d, dtype=float)
                idx = [(o) % d, (o + s) % d, (o + 2 * s) % d]
                coeff = [-1.0, 0.0, +1.0]
                for t, c in zip(idx, coeff):
                    r[t] += c
                r -= np.mean(r)
                nrm = np.linalg.norm(r) + self._EPS
                rows.append(r / nrm)
                # 5-point Laplacian-like stencil [1,-4,6,-4,1]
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
                nrm5 = np.linalg.norm(r5) + self._EPS
                rows.append(r5 / nrm5)
        # optional global rows (sinusoidal patterns)
        g_rows = []
        for k in range(1, 5):
            j = np.arange(d)
            c = np.cos(2 * np.pi * k * j / d)
            s = np.sin(2 * np.pi * k * j / d)
            for vec in (c, s):
                v = vec - np.mean(vec)
                v = v / (np.linalg.norm(v) + self._EPS)
                g_rows.append(v)
        rows.extend(g_rows)
        return np.stack(rows, axis=0)  # (R, d)

    def _build_mask_bank(self, d: int) -> np.ndarray:
        rng = np.random.RandomState(self.seed)
        M = self._MASK_COUNT
        # start from Hadamard rows to inject structure
        HN = 1
        while HN < max(64, d):
            HN *= 2
        H = self._hadamard(HN)  # (HN, HN)
        masks = np.empty((M, d), dtype=float)
        take = min(HN, M)
        masks[:take, :] = np.sign(H[:take, :d])
        if take < M:
            rnd = rng.choice([-1.0, 1.0], size=(M - take, d))
            masks[take:, :] = rnd
        return masks

    def _prepare_banks_if_needed(self, d: int) -> None:
        if self._prepared_dim == d and self._row_pool is not None and self._mask_bank is not None:
            return
        self._row_pool = self._build_row_pool(d)
        self._mask_bank = self._build_mask_bank(d)
        self._prepared_dim = d

    # deterministic assignment from (layer, wire, stage) -> (row_idx, mask_idx)
    def _assign_indices(self, layer_idx: int, wire: int, stage: str) -> Tuple[int, int]:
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
        r_idx = (a * layer_idx + b * wire + c) % R
        m_idx = ((a + 7) * layer_idx + (b + 7) * wire + (c + 7)) % M
        return r_idx, m_idx

    def _linear_angle(self, x_tilde: np.ndarray, layer_idx: int, wire: int, stage: str, c_scale: float) -> float:
        # θ = c_g * (theta_cap / denom) * ( (m ⊙ r)^T x_tilde ), denom = ||m ⊙ r||_1 to bound |θ| ≤ c_g*theta_cap
        r_idx, m_idx = self._assign_indices(layer_idx=layer_idx, wire=wire, stage=stage)
        r = self._row_pool[r_idx]
        m = self._mask_bank[m_idx]
        rtilde = r * m
        denom = max(self._EPS, np.linalg.norm(rtilde, ord=1))
        s_mult = self._THETA_CAP / denom
        return float(c_scale * s_mult * np.dot(rtilde, x_tilde))

    def _echo_block_cz(self, s: int) -> None:
        # E_CZ(s): ring CZ at distance s
        for q in range(self.n_qubits):
            qml.CZ(wires=[q, (q + s) % self.n_qubits])

    def _echo_block_cnot(self, s: int) -> None:
        # E_CNOT(s): directed ring CNOT at distance s
        for q in range(self.n_qubits):
            qml.CNOT(wires=[q, (q + s) % self.n_qubits])

    # ----------------------------- circuit ---------------------------- #
    def feature_map(self, x: np.ndarray) -> None:
        """Create the MiXEcho‑StrideLock‑RMK99 (refined v2) feature map circuit.
        The input data is a sample with 80 PCA features in [0, 1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # preprocess: linear centering/scaling -> [-1, 1]
        d = int(x.shape[0])
        self._prepare_banks_if_needed(d=d)
        x_tilde = self._INPUT_SCALE * (x.astype(float) - 0.5)

        # per-layer encoding
        for l in range(self.layers):
            # pre single-qubit uploads (Z-axis)
            for q in range(self.n_qubits):
                theta = self._linear_angle(x_tilde=x_tilde, layer_idx=l, wire=q, stage="pre", c_scale=self.c_pre)
                qml.RZ(phi=theta, wires=q)

            # A block: CZ-echo sandwiched single-qubit uploads with Gray-coded axes
            for s in self.s_set:
                self._echo_block_cz(s)
                for q in range(self.n_qubits):
                    axis_id = self._axis_for(stage="A", q=q, layer_idx=l)
                    theta = self._linear_angle(x_tilde=x_tilde, layer_idx=l, wire=q, stage="A", c_scale=self.c_A)
                    self._rot_gate(axis_id)(phi=theta, wires=q)
                self._echo_block_cz(s)

            # B block: CNOT-echo sandwiched uploads with Gray-coded axes
            for s in self.s_set:
                self._echo_block_cnot(s)
                for q in range(self.n_qubits):
                    axis_id = self._axis_for(stage="B", q=q, layer_idx=l)
                    theta = self._linear_angle(x_tilde=x_tilde, layer_idx=l, wire=q, stage="B", c_scale=self.c_B)
                    self._rot_gate(axis_id)(phi=theta, wires=q)
                self._echo_block_cnot(s)

            # post single-qubit uploads (Z-axis)
            for q in range(self.n_qubits):
                theta = self._linear_angle(x_tilde=x_tilde, layer_idx=l, wire=q, stage="post", c_scale=self.c_post)
                qml.RZ(phi=theta, wires=q)
