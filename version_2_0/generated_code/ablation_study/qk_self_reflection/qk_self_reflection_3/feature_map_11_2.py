import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional, List, Tuple
import math
import pennylane as qml


class OGPSxP235CZPreSyncStagFeatureMap(BaseFeatureMap):
    """OGP‑Sx‑P235‑CZ‑PreSync‑Stag feature map (Refined v2).

    Deterministic, non-trainable feature map:
      - Per block: local RY->neighbor-aligned RZ upload; single conjugated parity RZ on staggered tails; CZ brickwork with scrambler alignment.
      - Classical orthonormal transforms S_b on inputs: even b -> DCT-II, odd b -> Walsh-Hadamard (fallback to DCT if size not power-of-two).
      - Long-period LFSR sign masks for channels (RY/RZ/parity), lengths chosen so period > B*Q.
      - Parity ladder direction synchronized with CZ sublayer ordering (even b: aggregate from lower to higher indices; odd b: reverse).

    Args:
        n_qubits (int): number of qubits
        blocks (Optional[int]): number of blocks; if None, set to max(6, ceil(F/(2Q))).
        use_scrambler (bool): apply scrambler sandwich C_b E_b^{CZ} C_b^† (default: True).
    """

    # fixed non-trainable scales
    _ALPHA_Y: float = math.pi / 2.0
    _ALPHA_Z: float = math.pi / (2.0 * math.sqrt(2.0))
    _PHI: float = (1.0 + math.sqrt(5.0)) / 2.0
    _ALPHA_P_EVEN: float = math.pi / _PHI
    _ALPHA_P_ODD: float = math.pi / math.sqrt(7.0)

    # stagger and support defaults
    _U: int = 2  # w cycle step: (b*U + v) mod 3
    _V: int = 0
    _W_CYCLE: Tuple[int, int, int] = (2, 3, 5)
    _KAPPA: int = 5  # s_b stagger denominator

    def __init__(self, n_qubits: int, blocks: Optional[int] = None, use_scrambler: bool = True) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: Optional[int] = blocks
        self.use_scrambler: bool = bool(use_scrambler)
        # LFSR sequences will be built lazily per-call since B depends on input size; cache last built settings
        self._cached_lfsr_key: Optional[Tuple[int, int]] = None
        self._seq_y: Optional[np.ndarray] = None
        self._seq_z: Optional[np.ndarray] = None
        self._seq_p: Optional[np.ndarray] = None

    # -------------------- math helpers --------------------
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

    # -------------------- classical orthonormal transforms --------------------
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
        return cls._dct2_orthonormal(x)

    # -------------------- LFSR sequences (deterministic, long period) --------------------
    @staticmethod
    def _lfsr_fibonacci_left(m: int, taps: List[int], seed: int, length: int) -> np.ndarray:
        # Fibonacci LFSR; bits indexed [0..m-1] with bit m-1 as MSB; taps list gives degrees (0-based index positions)
        if seed == 0:
            seed = 1
        state = seed & ((1 << m) - 1)
        out = np.empty(length, dtype=np.int8)
        for i in range(length):
            # output sign from LSB for decorrelated parity
            out[i] = 1 if (state & 1) else -1
            # newbit = XOR of tap bits (including MSB)
            newbit = 0
            for t in taps:
                newbit ^= (state >> t) & 1
            state = ((state << 1) & ((1 << m) - 1)) | newbit
        return out

    @staticmethod
    def _primitive_taps_for_m(m: int) -> List[int]:
        # Provide taps indices (0-based) approximating primitive polynomials; include MSB position (m-1) and others
        taps_map = {
            7: [6, 2, 0],       # x^7 + x^3 + 1 -> indices 6,2,0 (approx for Fibonacci style)
            9: [8, 3, 0],       # x^9 + x^4 + 1
            11: [10, 1, 0],     # x^11 + x^2 + 1
            13: [12, 3, 2, 0],  # x^13 + x^4 + x^3 + 1
            15: [14, 13, 0],    # x^15 + x^14 + 1
            16: [15, 13, 12, 10, 0],  # x^16 + x^14 + x^13 + x^11 + 1
        }
        return taps_map.get(m, [m - 1, 1, 0])

    def _ensure_lfsr_sequences(self, B: int, Q: int) -> None:
        key = (B, Q)
        if self._cached_lfsr_key == key and self._seq_y is not None:
            return
        need = max(1, B * Q + 1)
        # choose m such that 2^m - 1 > need for each channel; prefer distinct, pairwise coprime periods
        choices = [7, 9, 11, 13, 15, 16]
        ms = []
        idx = 0
        while len(ms) < 3:
            m = choices[idx % len(choices)]
            if (1 << m) - 1 > need and m not in ms:
                ms.append(m)
            idx += 1
        my, mz, mp = ms[0], ms[1], ms[2]
        # seeds distinct and nonzero
        seed_y = 0x5D3  # arbitrary nonzero
        seed_z = 0x2B7
        seed_p = 0x7A9
        self._seq_y = self._lfsr_fibonacci_left(m=my, taps=self._primitive_taps_for_m(my), seed=seed_y, length=(1 << my) - 1)
        self._seq_z = self._lfsr_fibonacci_left(m=mz, taps=self._primitive_taps_for_m(mz), seed=seed_z, length=(1 << mz) - 1)
        self._seq_p = self._lfsr_fibonacci_left(m=mp, taps=self._primitive_taps_for_m(mp), seed=seed_p, length=(1 << mp) - 1)
        self._cached_lfsr_key = key

    def _sign(self, channel: str, b: int, q: int) -> int:
        assert self._seq_y is not None and self._seq_z is not None and self._seq_p is not None
        if channel == "y":
            seq = self._seq_y
        elif channel == "z":
            seq = self._seq_z
        else:
            seq = self._seq_p
        idx = (b * self.n_qubits + q) % seq.size
        return int(seq[idx])

    # -------------------- index schedules --------------------
    def _sigma(self, b: int, q: int, F: int, r: int, t: int, Delta: int) -> int:
        return self._mod(r * q + t + b * Delta, F)

    def _tau_neighbor(self, b: int, q: int, F: int, r: int, t: int, Delta: int, delta: int, delta_p: int) -> int:
        Q = self.n_qubits
        if (b % 2) == 0:
            qp = self._mod(q + 1, Q)
            base = self._sigma(b=b, q=qp, F=F, r=r, t=t, Delta=Delta)
            return self._mod(base + b * delta, F)
        else:
            qp = self._mod(q - 1, Q)
            base = self._sigma(b=b, q=qp, F=F, r=r, t=t, Delta=Delta)
            return self._mod(base + b * delta_p, F)

    def _tau_S(self, b: int, q: int, F: int, r: int, t: int, Delta: int, d2: int, d3: int, d5: int, w: int) -> int:
        Q = self.n_qubits
        if w == 2:
            qp = self._mod(q + 1, Q)
            base = self._sigma(b=b, q=qp, F=F, r=r, t=t, Delta=Delta)
            return self._mod(base + self._mod(b * d2, F), F)
        elif w == 3:
            base = self._sigma(b=b, q=q, F=F, r=r, t=t, Delta=Delta)
            return self._mod(base + self._mod(b * d3, F), F)
        else:  # w == 5
            qp = self._mod(q + 2, Q)
            base = self._sigma(b=b, q=qp, F=F, r=r, t=t, Delta=Delta)
            return self._mod(base + self._mod(b * d5, F), F)

    # -------------------- CZ brickwork pairs --------------------
    @staticmethod
    def _ring_pairs(Q: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        even_pairs = [(i, (i + 1) % Q) for i in range(0, Q, 2)]
        odd_pairs = [(i, (i + 1) % Q) for i in range(1, Q, 2)]
        return even_pairs, odd_pairs

    # -------------------- parity aggregation (ladder; directional) --------------------
    def _apply_directional_ladder(self, target: int, w: int, direction: int) -> List[Tuple[int, int]]:
        # direction: +1 aggregates from lower indices up to target; -1 aggregates from higher down to target
        Q = self.n_qubits
        plan: List[Tuple[int, int]] = []
        if w <= 1:
            return plan
        if direction > 0:
            # sources at target-(w-1), ..., target-1 (mod Q); apply CNOT source->target in ascending order toward target
            for k in range(w - 1, 0, -1):
                s = self._mod(target - k, Q)
                qml.CNOT(wires=[s, target])
                plan.append((s, target))
        else:
            # sources at target+1, ..., target+(w-1)
            for k in range(1, w):
                s = self._mod(target + k, Q)
                qml.CNOT(wires=[s, target])
                plan.append((s, target))
        return plan

    # -------------------- main feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        F = int(x.size)
        if Q <= 0 or F <= 0:
            return

        # depth selection
        B = int(self.blocks) if self.blocks is not None else max(6, math.ceil(F / max(1, 2 * Q)))

        # build LFSR masks with periods > B*Q
        self._ensure_lfsr_sequences(B=B, Q=Q)

        # coprime parameters for schedules (fixed, deterministic)
        rF = self._coprime_ge(F, 7)       # feature stride
        Delta = self._coprime_ge(F, 9)    # block stride over features
        t = 1                             # constant offset
        delta = self._coprime_ge(F, 11)   # neighbor index offset (even blocks)
        delta_p = self._coprime_ge(F, 13) # neighbor index offset (odd blocks)
        d2 = self._coprime_ge(F, 17)
        d3 = self._coprime_ge(F, 19)
        d5 = self._coprime_ge(F, 23)

        # ring-step for staggered tails; coprime to Q
        rQ = self._coprime_ge(Q, 3)
        s0 = 0

        even_pairs, odd_pairs = self._ring_pairs(Q)

        for b in range(B):
            # 1) Local upload: RY then neighbor-aligned RZ
            for q in range(Q):
                idx_sigma = self._sigma(b=b, q=q, F=F, r=rF, t=t, Delta=Delta)
                idx_tau = self._tau_neighbor(b=b, q=q, F=F, r=rF, t=t, Delta=Delta, delta=delta, delta_p=delta_p)
                sy = self._sign(channel="y", b=b, q=q)
                sz = self._sign(channel="z", b=b, q=q)
                qml.RY(phi=self._ALPHA_Y * sy * float(x[idx_sigma]), wires=q)
                qml.RZ(phi=self._ALPHA_Z * sz * float(x[idx_tau]), wires=q)

            # 2) Single parity layer on staggered tails, conjugated by basis change
            # choose transform S_b
            if (b % 2) == 0:
                y_b = self._dct2_orthonormal(x=x)
            else:
                y_b = self._walsh_hadamard_orthonormal(x=x)
            alpha_p = self._ALPHA_P_EVEN if (b % 2) == 0 else self._ALPHA_P_ODD

            # support size cycle via (b*U + V) mod 3 => {2,3,5}
            w = self._W_CYCLE[(b * self._U + self._V) % 3]
            n_groups = Q // max(1, w)
            # staggered tail start with alternating drift
            s_b = self._mod(s0 + b * rQ + (b // self._KAPPA), Q)

            # CZ alignment: even b -> ladder aggregates upward; odd b -> downward
            direction = +1 if (b % 2) == 0 else -1

            # compute target tails (one per group) with staggered step of w
            tails: List[int] = []
            for k in range(n_groups):
                base = self._mod(s_b + k * w, Q)
                tail = base if direction < 0 else self._mod(base + (w - 1), Q)
                tails.append(tail)

            # apply basis change on tails (Z->X for even b; Z->Y for odd b)
            if (b % 2) == 0:
                for q in tails:
                    qml.H(wires=q)
            else:
                for q in tails:
                    qml.S(wires=q)
                    qml.H(wires=q)

            # aggregate parity into each tail, apply single RZ with transformed index, then uncompute
            for tail in tails:
                idxS = self._tau_S(b=b, q=tail, F=F, r=rF, t=t, Delta=Delta, d2=d2, d3=d3, d5=d5, w=w)
                sp = self._sign(channel="p", b=b, q=tail)
                theta_p = alpha_p * sp * float(y_b[idxS])
                plan = self._apply_directional_ladder(target=tail, w=w, direction=direction)
                qml.RZ(phi=theta_p, wires=tail)
                for (s_ctrl, t_tgt) in reversed(plan):
                    qml.CNOT(wires=[s_ctrl, t_tgt])

            # undo basis change
            if (b % 2) == 0:
                for q in tails:
                    qml.H(wires=q)
            else:
                for q in tails:
                    qml.H(wires=q)
                    qml.adjoint(qml.S)(wires=q)

            # 3) Scrambler sandwich around CZ brickwork with aligned sublayer order
            if self.use_scrambler:
                # C_b pre: H on alternating pattern for odd b to encourage cancellations; identity on even b
                if (b % 2) == 1:
                    for q in range(Q):
                        if ((q + b) % 2) == 0:
                            qml.H(wires=q)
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
                # C_b^† post
                if (b % 2) == 1:
                    for q in range(Q):
                        if ((q + b) % 2) == 0:
                            qml.H(wires=q)
        # end blocks
