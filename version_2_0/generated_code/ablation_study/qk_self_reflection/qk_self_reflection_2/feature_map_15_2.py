import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import List, Tuple, Optional


class HC_Lambda_DualMaskZ_DoubleEcho_Dither(BaseFeatureMap):
    """Head-conditioned λ DualMask-Z DoubleEcho with deterministic dithering.

    Qubit-count independent feature map implementing:
      - Head superposition with per-head controlled pre-/post-encoders.
      - Z-only mixer with two dual-mask echoes per layer (DoubleEcho).
      - Circulant, deterministic entangling structure with per-layer dithering.
      - All angles linear in x and frozen (non-trainable).

    Args:
        n_qubits (int): number of device qubits
        depth (int, optional): number of layers. Defaults to 3.
        m_head (Optional[int], optional): head qubits; if None, chosen as
            min(3, max(1, n_qubits//4)) but < n_qubits. Defaults to None.
        lambda_bandwidth (float, optional): global λ scale. Defaults to 0.35.
        seed (int, optional): integer seed for frozen LCG banks. Defaults to 23.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        m_head: Optional[int] = None,
        lambda_bandwidth: float = 0.35,
        seed: int = 23,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        if m_head is None:
            m_auto = min(3, max(1, n_qubits // 4)) if n_qubits >= 2 else 0
        else:
            m_auto = max(0, int(m_head))
        self.m_head: int = min(m_auto, max(0, n_qubits - 1))
        self.lmbd: float = float(lambda_bandwidth)
        self.seed: int = int(seed) & 0xFFFFFFFF

        # input dimension after PCA compression
        self.d_in: int = 80

        # deterministic layer multipliers
        self._cset = [1.0, np.sqrt(2) / 2.0, np.sqrt(3) / 2.0, np.sqrt(5) / 3.0]
        self._alphaX = [float(np.pi / 2.0 * self._cset[(l + 0) % 4]) for l in range(self.depth)]
        self._alphaZ = [float(np.pi * self._cset[(l + 1) % 4]) for l in range(self.depth)]
        self._alphaY = [float(np.pi / np.sqrt(2.0) * self._cset[(l + 2) % 4]) for l in range(self.depth)]

        # conservative two-qubit scales (degree-1 matchings)
        self._betaX0 = float(np.pi / 80.0)  # pre side (effective small XX via H–RZZ–H)
        self._betaZ0 = float(np.pi / 48.0)  # post side (small ZZ)
        self._betaX = [self._betaX0 * self._cset[(l + 3) % 4] for l in range(self.depth)]
        self._betaZ = [self._betaZ0 * self._cset[(l + 3) % 4] for l in range(self.depth)]

        # dual-mask Z-echo small scales
        self._delta_c = float(np.pi / 80.0)   # single-qubit Z in echo
        self._delta_cw = float(np.pi / 80.0)  # two-qubit ZZ in echo

        # circulant offsets for ZZ in echo (dithered per layer)
        self.offsets: Tuple[int, ...] = (1, 2, 3)

        # sparse fan-in for frozen rows
        self._fanin_1q = 4
        self._fanin_2q = 3
        self._fanin_diag1 = 4
        self._fanin_diag2 = 3

        # mask/shift parameters for Walsh-like coding
        self._sigma_base = 7
        self._sigma_side = 13

        # small prime set for LCG step selection
        self._primes = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]

    # ------------------------------ helpers: wires ------------------------------
    def _work_wires(self) -> List[int]:
        return list(range(self.m_head, self.n_qubits))

    def _k_bits(self, k: int, m: int) -> List[int]:
        return [int((k >> i) & 1) for i in range(m)]

    def _matching_edges(self, Q: int, stride: int) -> List[Tuple[int, int]]:
        if Q <= 1:
            return []
        stride = max(1, int(stride)) % Q
        if stride == 0:
            stride = 1
        used = [False] * Q
        edges: List[Tuple[int, int]] = []
        for q in range(Q):
            if used[q]:
                continue
            p = (q + stride) % Q
            if p == q or used[p]:
                continue
            edges.append((q, p))
            used[q] = True
            used[p] = True
        return edges

    def _circulant_pairs(self, Q: int, offsets: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if Q <= 1:
            return pairs
        seen = set()
        for s in offsets:
            s_mod = s % Q
            if s_mod == 0:
                continue
            for q in range(Q):
                p = (q + s_mod) % Q
                a, b = (q, p) if q < p else (p, q)
                if a == b:
                    continue
                if (a, b) not in seen:
                    seen.add((a, b))
                    pairs.append((a, b))
        return pairs

    def _swap_cyclic(self, w_wires: List[int], shift: int) -> None:
        Q = len(w_wires)
        if Q <= 1:
            return
        s = shift % Q
        for _ in range(s):
            for i in range(Q - 1, 0, -1):
                qml.SWAP(wires=[w_wires[i], w_wires[i - 1]])

    # -------------------------- helpers: frozen banks ---------------------------
    def _int_hash(self, *args) -> int:
        h = 2166136261  # 32-bit FNV-1a
        for a in args:
            v = a if isinstance(a, int) else hash(a)
            v = int(v) & 0xFFFFFFFF
            for shift in (0, 8, 16, 24):
                h ^= (v >> shift) & 0xFF
                h = (h * 16777619) & 0xFFFFFFFF
        return h & 0xFFFFFFFF

    def _lcg_next(self, s: int) -> int:
        return (1664525 * s + 1013904223) & 0xFFFFFFFF

    def _sparse_row(self, key: int, fan_in: int, d: int) -> np.ndarray:
        s = self._int_hash(self.seed, key)
        # step coprime with d
        step = self._primes[(s >> 3) % len(self._primes)]
        while gcd(step, d) != 1:
            step += 1
        s = self._lcg_next(s)
        start = s % d
        inds: List[int] = []
        j = 0
        while len(inds) < fan_in and j < 4 * d:
            cand = (start + j * step) % d
            if cand not in inds:
                inds.append(cand)
            j += 1
        vec = np.zeros(d, dtype=float)
        tau = 1.0 / float(fan_in)
        for pos in range(fan_in):
            s = self._lcg_next(s)
            sign = 1.0 if ((s >> 31) & 1) == 0 else -1.0
            vec[inds[pos]] = sign * tau
        return vec

    def _mask_shift(self, vec: np.ndarray, head_idx: int, side_code: int) -> np.ndarray:
        d = vec.shape[0]
        idxs = np.arange(d)
        mask = np.where(((idxs + head_idx + side_code) % 2) == 0, 1.0, -1.0)
        shifted = np.roll(vec, int((head_idx * self._sigma_base + side_code * self._sigma_side) % d))
        return shifted * mask

    def _vec_for(self, kind: str, l: int, idx: int, head: int, side: int) -> np.ndarray:
        if kind in ("t", "s", "u"):
            fan = self._fanin_1q
        elif kind in ("xx_pre", "zz_post"):
            fan = self._fanin_2q
        elif kind in ("cpos1q_e1", "cneg1q_e1", "cpos1q_e2", "cneg1q_e2"):
            fan = self._fanin_diag1
        elif kind in ("cpos2q_e1", "cneg2q_e1", "cpos2q_e2", "cneg2q_e2"):
            fan = self._fanin_diag2
        else:
            fan = self._fanin_1q
        key = self._int_hash(kind.__hash__(), l, idx)
        base = self._sparse_row(key=key, fan_in=fan, d=self.d_in)
        return self._mask_shift(base, head_idx=head, side_code=side)

    def _clip(self, phi: float) -> float:
        return float(np.clip(phi, -np.pi, np.pi))

    # --------------------------------- circuit ---------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            raise ValueError("Input x must not be None.")
        if x.shape[0] != self.d_in:
            if x.shape[0] < self.d_in:
                pad = np.zeros(self.d_in - x.shape[0], dtype=float)
                x = np.concatenate([x.astype(float), pad], axis=0)
            else:
                x = x[: self.d_in].astype(float)
        else:
            x = x.astype(float)

        w_wires = self._work_wires()
        Q = len(w_wires)

        # prepare head superposition
        if self.m_head > 0:
            for hw in range(self.m_head):
                qml.Hadamard(wires=hw)
        num_heads = 1 << self.m_head if self.m_head > 0 else 1

        for l in range(self.depth):
            for k in range(num_heads):
                # ----------------------------- pre-encoder -----------------------------
                def pre_block() -> None:
                    # per-qubit RX-RZ-RY
                    for q_idx, wq in enumerate(w_wires):
                        vX = self._vec_for("t", l, q_idx, head=k, side=0)
                        vZ = self._vec_for("s", l, q_idx, head=k, side=0)
                        vY = self._vec_for("u", l, q_idx, head=k, side=0)
                        thx = self._clip(self.lmbd * self._alphaX[l] * float(np.dot(vX, x)))
                        thz = self._clip(self.lmbd * self._alphaZ[l] * float(np.dot(vZ, x)))
                        thy = self._clip(self.lmbd * self._alphaY[l] * float(np.dot(vY, x)))
                        qml.RX(phi=thx, wires=wq)
                        qml.RZ(phi=thz, wires=wq)
                        qml.RY(phi=thy, wires=wq)
                    # degree-1 pre entangler: H–RZZ–H (effective small XX)
                    edges_pre = self._matching_edges(Q, stride=1 + (l % max(1, Q)))
                    for e_idx, (a, b) in enumerate(edges_pre):
                        if a == b:
                            continue
                        vE = self._vec_for("xx_pre", l, e_idx, head=k, side=0)
                        phi = self._clip(self.lmbd * self._betaX[l] * float(np.dot(vE, x)))
                        qa, qb = w_wires[a], w_wires[b]
                        qml.Hadamard(wires=qa)
                        qml.Hadamard(wires=qb)
                        qml.IsingZZ(phi=phi, wires=[qa, qb])
                        qml.Hadamard(wires=qa)
                        qml.Hadamard(wires=qb)

                # --------------------------- dual-mask echoes -------------------------
                def echo_block(echo_idx: int) -> None:
                    # POS diagonal (RZ and ZZ) with mask A
                    for q_idx, wq in enumerate(w_wires):
                        kind = "cpos1q_e1" if echo_idx == 1 else "cpos1q_e2"
                        vC = self._vec_for(kind, l, q_idx, head=k, side=2 * echo_idx)
                        phi = self._clip(self.lmbd * self._delta_c * float(np.dot(vC, x)))
                        qml.RZ(phi=phi, wires=wq)
                    used_off = list(self.offsets)
                    # dither by layer/head/echo
                    rot = (l + k + echo_idx) % len(used_off)
                    used_off = used_off[rot:] + used_off[:rot]
                    for e_idx, (a, b) in enumerate(self._circulant_pairs(Q, used_off)):
                        kind2 = "cpos2q_e1" if echo_idx == 1 else "cpos2q_e2"
                        vCW = self._vec_for(kind2, l, e_idx, head=k, side=2 * echo_idx)
                        phi = self._clip(self.lmbd * self._delta_cw * float(np.dot(vCW, x)))
                        if a != b:
                            qml.IsingZZ(phi=phi, wires=[w_wires[a], w_wires[b]])
                    # S_aw permutation (cyclic SWAP network)
                    if Q > 1:
                        self._swap_cyclic(w_wires, shift=(l + k + echo_idx + 1))
                    # NEG diagonal (opposite sign) with mask B
                    for q_idx, wq in enumerate(w_wires):
                        kind = "cneg1q_e1" if echo_idx == 1 else "cneg1q_e2"
                        vN = self._vec_for(kind, l, q_idx, head=k, side=2 * echo_idx + 1)
                        phi = -self._clip(self.lmbd * self._delta_c * float(np.dot(vN, x)))
                        qml.RZ(phi=phi, wires=wq)
                    for e_idx, (a, b) in enumerate(self._circulant_pairs(Q, used_off)):
                        kind2 = "cneg2q_e1" if echo_idx == 1 else "cneg2q_e2"
                        vNW = self._vec_for(kind2, l, e_idx, head=k, side=2 * echo_idx + 1)
                        phi = -self._clip(self.lmbd * self._delta_cw * float(np.dot(vNW, x)))
                        if a != b:
                            qml.IsingZZ(phi=phi, wires=[w_wires[a], w_wires[b]])

                # ----------------------------- post-encoder ----------------------------
                def post_block() -> None:
                    # degree-1 post entangler (ZZ)
                    edges_post = self._matching_edges(Q, stride=2 + (l % max(1, Q)))
                    for e_idx, (a, b) in enumerate(edges_post):
                        if a == b:
                            continue
                        vE = self._vec_for("zz_post", l, e_idx, head=k, side=1)
                        phi = self._clip(self.lmbd * self._betaZ[l] * float(np.dot(vE, x)))
                        qml.IsingZZ(phi=phi, wires=[w_wires[a], w_wires[b]])
                    # per-qubit RX-RZ-RY (post)
                    for q_idx, wq in enumerate(w_wires):
                        vX = self._vec_for("t", l, q_idx, head=k, side=1)
                        vZ = self._vec_for("s", l, q_idx, head=k, side=1)
                        vY = self._vec_for("u", l, q_idx, head=k, side=1)
                        thx = self._clip(self.lmbd * self._alphaX[l] * float(np.dot(vX, x)))
                        thz = self._clip(self.lmbd * self._alphaZ[l] * float(np.dot(vZ, x)))
                        thy = self._clip(self.lmbd * self._alphaY[l] * float(np.dot(vY, x)))
                        qml.RX(phi=thx, wires=wq)
                        qml.RZ(phi=thz, wires=wq)
                        qml.RY(phi=thy, wires=wq)

                if self.m_head > 0:
                    ctrl_vals = self._k_bits(k, self.m_head)
                    qml.ctrl(pre_block, control=list(range(self.m_head)), control_values=ctrl_vals)()
                    qml.ctrl(lambda: echo_block(1), control=list(range(self.m_head)), control_values=ctrl_vals)()
                    qml.ctrl(lambda: echo_block(2), control=list(range(self.m_head)), control_values=ctrl_vals)()
                    qml.ctrl(post_block, control=list(range(self.m_head)), control_values=ctrl_vals)()
                else:
                    pre_block()
                    echo_block(1)
                    echo_block(2)
                    post_block()
