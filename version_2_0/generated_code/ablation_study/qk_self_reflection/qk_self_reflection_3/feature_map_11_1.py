import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional, List, Tuple, Dict
import pennylane as qml
import math


class OGPSxP235CZPreSyncLFSRFeatureMap(BaseFeatureMap):
    """OGP-Sx-P235-CZ-PreSync-LFSR feature map with BK-style parity option.

    Deterministic, non-trainable feature map implementing:
      - Local linear data upload with RY then neighbor-aligned RZ
      - Single conjugated parity RZ layer on tail qubits using classical orthonormal transforms (DCT-II / Walsh-Hadamard)
      - Conservative scrambler sandwich around a CZ brickwork
      - Sign masks from long-period, pairwise-coprime LFSRs (distinct channels)
      - Optional BK-style (binary-tree) parity aggregator or ladder fallback

    Args:
        n_qubits (int): number of qubits
        blocks (Optional[int]): number of blocks (depth). If None, computed dynamically as max(4, ceil(F/(2Q))).
        parity_mode (str): 'bk' (default) for BK-style binary-tree aggregator, or 'ladder' for simple ladder.
        use_scrambler (bool): whether to apply the scrambler sandwich C_b E_b^{CZ} C_b† (default: True).
    """

    # fixed scales and constants (non-trainable)
    _ALPHA_Y: float = math.pi / 2.0
    _ALPHA_Z: float = math.pi / (2.0 * math.sqrt(2.0))
    _PHI: float = (1.0 + math.sqrt(5.0)) / 2.0
    _ALPHA_P_EVEN: float = math.pi / _PHI
    _ALPHA_P_ODD: float = math.pi / math.sqrt(7.0)

    # LFSR configurations: pairwise coprime periods via pairwise coprime m
    # m=16,15,13 => periods 2^m-1 are pairwise coprime
    _LFSR_CFG: Dict[str, Tuple[int, int]] = {
        # (m, tap_mask for Fibonacci with MSB taps; polynomial degrees shown in comments)
        # taps mask constructed from degrees relative to MSB indexing
        # y-channel: x^16 + x^14 + x^13 + x^11 + 1
        "y": (16, (1 << 15) | (1 << 13) | (1 << 12) | (1 << 10)),
        # z-channel: x^15 + x^14 + 1
        "z": (15, (1 << 14) | (1 << 13)),
        # p-channel: x^13 + x^12 + x^11 + x^8 + 1
        "p": (13, (1 << 12) | (1 << 11) | (1 << 10) | (1 << 7)),
    }

    # distinct nonzero seeds for each channel (deterministic)
    _LFSR_SEEDS: Dict[str, int] = {
        "y": 0xACE1,
        "z": 0x5A3D,
        "p": 0x1D2B,
    }

    def __init__(self, n_qubits: int, blocks: Optional[int] = None, parity_mode: str = "bk", use_scrambler: bool = True) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: Optional[int] = blocks
        self.parity_mode: str = parity_mode.lower()
        if self.parity_mode not in {"bk", "ladder"}:
            self.parity_mode = "bk"
        self.use_scrambler: bool = bool(use_scrambler)

        # precompute full-period LFSR sign sequences for channels (length 2^m - 1 each)
        self._seq_y: np.ndarray = self._build_lfsr_sequence(channel="y")
        self._seq_z: np.ndarray = self._build_lfsr_sequence(channel="z")
        self._seq_p: np.ndarray = self._build_lfsr_sequence(channel="p")

    # -------------------- helpers: arithmetic / schedules --------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    @classmethod
    def _coprime_ge(cls, m: int, start: int) -> int:
        x = max(1, start)
        while cls._gcd(m, x) != 1:
            x += 1
        return x

    @staticmethod
    def _mod(a: int, m: int) -> int:
        return int(a % m) if m > 0 else 0

    # -------------------- helpers: classical transforms --------------------
    @staticmethod
    def _dct2_orthonormal(x: np.ndarray) -> np.ndarray:
        F = int(x.size)
        if F == 0:
            return np.array([], dtype=float)
        y = np.empty(F, dtype=float)
        factor = math.pi / F
        s0 = 1.0 / math.sqrt(F)
        sk = math.sqrt(2.0 / F)
        n = np.arange(F, dtype=float)
        for k in range(F):
            ck = np.cos(factor * (n + 0.5) * k)
            s = float(np.dot(x, ck))
            y[k] = s0 * s if k == 0 else sk * s
        return y

    @classmethod
    def _walsh_hadamard_orthonormal(cls, x: np.ndarray) -> np.ndarray:
        F = int(x.size)
        # use FWHT when F is a power of two; otherwise fallback to DCT-II to preserve orthonormal scaling
        if F > 0 and (F & (F - 1)) == 0:
            a = x.astype(float).copy()
            h = 1
            while h < F:
                for i in range(0, F, h * 2):
                    for j in range(i, i + h):
                        u = a[j]
                        v = a[j + h]
                        a[j] = u + v
                        a[j + h] = u - v
                h *= 2
            a /= math.sqrt(F)
            return a
        # fallback (keeps orthonormal linear transform property)
        return cls._dct2_orthonormal(x)

    # -------------------- helpers: LFSR sequences --------------------
    @classmethod
    def _build_lfsr_sequence(cls, channel: str) -> np.ndarray:
        m, tap_mask = cls._LFSR_CFG[channel]
        seed = cls._LFSR_SEEDS[channel] & ((1 << m) - 1)
        if seed == 0:
            seed = 1
        L = (1 << m) - 1
        state = seed
        seq = np.empty(L, dtype=np.int8)
        for i in range(L):
            # Fibonacci LFSR with taps at MSB positions described by tap_mask
            # new bit is parity of tapped bits
            tapped = state & tap_mask
            # compute parity efficiently
            parity = 0
            while tapped:
                parity ^= (tapped & 1)
                tapped >>= 1
            state = ((state << 1) & ((1 << m) - 1)) | parity
            # map output to +/- 1 using LSB
            seq[i] = 1 if (state & 1) else -1
        return seq

    def _sign(self, channel: str, b: int, q: int) -> int:
        # tile sequences with index (b*Q + q) mod L
        if channel == "y":
            seq = self._seq_y
        elif channel == "z":
            seq = self._seq_z
        else:
            seq = self._seq_p
        idx = (b * self.n_qubits + q) % seq.size
        return int(seq[idx])

    # -------------------- helpers: indices and schedules --------------------
    def _sigma(self, b: int, q: int, F: int, r: int, t: int, Delta: int) -> int:
        return self._mod(r * q + t + b * Delta, F)

    def _tau_neighbor(self, b: int, q: int, F: int, r: int, t: int, Delta: int, delta: int, delta_p: int) -> int:
        Q = self.n_qubits
        if (b % 2) == 0:
            qp = self._mod(q + 1, Q)
            base = self._sigma(b, qp, F, r=r, t=t, Delta=Delta)
            return self._mod(base + b * delta, F)
        else:
            qp = self._mod(q - 1, Q)
            base = self._sigma(b, qp, F, r=r, t=t, Delta=Delta)
            return self._mod(base + b * delta_p, F)

    def _tau_S(self, b: int, q: int, F: int, r: int, t: int, Delta: int, d2: int, d3: int, d5: int, w: int) -> int:
        Q = self.n_qubits
        if w == 2:
            qp = self._mod(q + 1, Q)
            base = self._sigma(b, qp, F, r=r, t=t, Delta=Delta)
            return self._mod(base + self._mod(b * d2, F), F)
        elif w == 3:
            base = self._sigma(b, q, F, r=r, t=t, Delta=Delta)
            return self._mod(base + self._mod(b * d3, F), F)
        else:  # w == 5
            qp = self._mod(q + 2, Q)
            base = self._sigma(b, qp, F, r=r, t=t, Delta=Delta)
            return self._mod(base + self._mod(b * d5, F), F)

    # -------------------- helpers: parity aggregators --------------------
    def _apply_ladder_aggregate(self, sources: List[int], target: int) -> List[Tuple[int, int]]:
        plan: List[Tuple[int, int]] = []
        for s in sources:
            if s == target:
                continue
            qml.CNOT(wires=[s, target])
            plan.append((s, target))
        return plan

    def _build_bk_tree_levels(self, leaves: List[int]) -> List[List[Tuple[int, int]]]:
        # returns list of levels (each a list of (control, target) CNOTs) for balanced reduction
        levels: List[List[Tuple[int, int]]] = []
        current = leaves[:]
        while len(current) > 1:
            level: List[Tuple[int, int]] = []
            nxt: List[int] = []
            i = 0
            while i + 1 < len(current):
                a = current[i]
                b = current[i + 1]
                level.append((a, b))  # CNOT a->b merges parity
                nxt.append(b)
                i += 2
            if i < len(current):
                nxt.append(current[-1])
            levels.append(level)
            current = nxt
        return levels

    def _apply_bk_aggregate(self, sources: List[int], target: int) -> Tuple[List[List[Tuple[int, int]]], Optional[int]]:
        # sources exclude target; returns (levels, root) with root possibly None if no sources
        if len(sources) == 0:
            return [], None
        levels = self._build_bk_tree_levels(sources)
        for level in levels:
            for (a, b) in level:
                qml.CNOT(wires=[a, b])
        # root is the last remaining node after reductions
        root = sources[-1]
        # emulate final root via levels' construction
        cur = sources[:]
        while len(cur) > 1:
            nxt = []
            i = 0
            while i + 1 < len(cur):
                nxt.append(cur[i + 1])
                i += 2
            if i < len(cur):
                nxt.append(cur[-1])
            cur = nxt
        root = cur[0]
        if root != target:
            qml.CNOT(wires=[root, target])
        return levels, (root if root != target else None)

    def _uncompute_bk_aggregate(self, levels: List[List[Tuple[int, int]]], root: Optional[int], target: int) -> None:
        if root is not None and root != target:
            qml.CNOT(wires=[root, target])
        for level in reversed(levels):
            for (a, b) in reversed(level):
                qml.CNOT(wires=[a, b])

    # -------------------- main feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map. Linear, non-trainable embedding.

        Args:
            x (np.ndarray): input data shape is (80,). Values are assumed in [0,1].
        """
        Q = self.n_qubits
        F = int(x.size)
        if F <= 0 or Q <= 0:
            return

        # depth (blocks): default ensures coverage; conservative minimum 4
        B = int(self.blocks) if self.blocks is not None else max(4, math.ceil(F / max(1, 2 * Q)))

        # choose schedule parameters coprime to F / Q where needed
        r = self._coprime_ge(F, 7)
        Delta = self._coprime_ge(F, 9)
        t = 3  # fixed shift
        delta = self._coprime_ge(F, 11)
        delta_p = self._coprime_ge(F, 13)
        d2 = self._coprime_ge(F, 17)
        d3 = self._coprime_ge(F, 19)
        d5 = self._coprime_ge(F, 23)
        r_step = self._coprime_ge(Q, 3)
        s0 = 0

        # precompute CZ brickwork pairs on ring
        even_pairs: List[Tuple[int, int]] = [(i, (i + 1) % Q) for i in range(0, Q, 2)]
        odd_pairs: List[Tuple[int, int]] = [(i, (i + 1) % Q) for i in range(1, Q, 2)]

        for b in range(B):
            # 1) Local upload: RY then neighbor-aligned RZ (rightmost executed first in math; code order matches physical execution)
            for q in range(Q):
                sig_idx = self._sigma(b=b, q=q, F=F, r=r, t=t, Delta=Delta)
                tau_idx = self._tau_neighbor(b=b, q=q, F=F, r=r, t=t, Delta=Delta, delta=delta, delta_p=delta_p)
                sy = self._sign(channel="y", b=b, q=q)
                sz = self._sign(channel="z", b=b, q=q)
                theta_y = self._ALPHA_Y * sy * float(x[sig_idx])
                theta_z = self._ALPHA_Z * sz * float(x[tau_idx])
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # 2) Parity preparation: compute classical transform y_b = S_b x
            if (b % 2) == 0:
                y_b = self._dct2_orthonormal(x=x)
            else:
                y_b = self._walsh_hadamard_orthonormal(x=x)

            # parity scale and tail basis change
            alpha_p = self._ALPHA_P_EVEN if (b % 2) == 0 else self._ALPHA_P_ODD

            # tail selection: w in {2,3,5} cycling
            w = [2, 3, 5][b % 3]
            n_groups = Q // w  # disjoint groups
            if n_groups > 0:
                s_b = self._mod(s0 + b * r_step, Q)
                tails: List[int] = [self._mod(s_b + k * w, Q) for k in range(n_groups)]
            else:
                tails = []

            # Apply basis change on tails
            if (b % 2) == 0:
                for q in tails:
                    qml.H(wires=q)
            else:
                for q in tails:
                    qml.S(wires=q)
                    qml.H(wires=q)

            # Parity aggregation, parity RZ on tails, then uncompute
            for tail in tails:
                # define disjoint support segment for this tail
                sources = [self._mod(tail + k, Q) for k in range(w)]
                # ensure tail is the designated target
                # build parity index from transformed coordinates
                idx_S = self._tau_S(b=b, q=tail, F=F, r=r, t=t, Delta=Delta, d2=d2, d3=d3, d5=d5, w=w)
                sp = self._sign(channel="p", b=b, q=tail)
                theta_p = alpha_p * sp * float(y_b[idx_S])

                if self.parity_mode == "bk" and len(sources) > 1:
                    src_wo_target = [s for s in sources if s != tail]
                    levels, root = self._apply_bk_aggregate(sources=src_wo_target, target=tail)
                    qml.RZ(phi=theta_p, wires=tail)
                    self._uncompute_bk_aggregate(levels=levels, root=root, target=tail)
                else:
                    plan = self._apply_ladder_aggregate(sources=sources, target=tail)
                    qml.RZ(phi=theta_p, wires=tail)
                    # uncompute ladder by reversing the plan
                    for (s, t_) in reversed(plan):
                        qml.CNOT(wires=[s, t_])

            # Undo basis change on tails
            if (b % 2) == 0:
                for q in tails:
                    qml.H(wires=q)
            else:
                for q in tails:
                    qml.H(wires=q)
                    qml.adjoint(qml.S)(wires=q)

            # 3) Conservative scrambler sandwich around CZ brickwork
            if self.use_scrambler:
                # C_b pre
                if (b % 2) == 1:
                    tail_set = set(tails)
                    for q in range(Q):
                        if q in tail_set:
                            qml.H(wires=q)
                        else:
                            qml.S(wires=q)
                # E_b^{CZ}
                if (b % 2) == 0:
                    for i, j in even_pairs:
                        qml.CZ(wires=[i, j])
                    for i, j in odd_pairs:
                        qml.CZ(wires=[i, j])
                else:
                    for i, j in odd_pairs:
                        qml.CZ(wires=[i, j])
                    for i, j in even_pairs:
                        qml.CZ(wires=[i, j])
                # C_b† post
                if (b % 2) == 1:
                    tail_set = set(tails)
                    for q in range(Q):
                        if q in tail_set:
                            qml.H(wires=q)
                        else:
                            qml.adjoint(qml.S)(wires=q)
        # end for blocks
