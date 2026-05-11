import numpy as np
import math
from typing import Optional
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CSCRAMD2ALegFeatureMap(BaseFeatureMap):
    """C‑SCRAM D2A‑Leg: Dual‑Axis Dither with Directed 1–2‑Hop Alignment feature map.

    Block structure per b:
    - Scrambler C_b (diagonal Clifford) -> brickwork CZ E_b (1-hop then 2-hop) -> C_b^dagger
    - Parity mixer: U_P^dagger [⊗_q RZ(pi s'_bq x_{σ_b(q+2)})] U_P
    - Local dual-axis uploads: for each q, RZ(pi (-s_bq) x_{σ_b(q-1)}) then RY(pi s_bq x_{σ_b(q)})

    Angles are linear, non-trainable, of the form ±π x_j.
    Defaults tailored for F=80, Q≈10; works for any qubit count.
    """

    def __init__(
        self,
        n_qubits: int,
        feature_dim: int = 80,
        # indexing parameters (coprime to F preferred)
        r: Optional[int] = None,
        Delta: Optional[int] = None,
        t: int = 0,
        # scrambler / layout controls
        swap_period: int = 4,
        ring_toggle: bool = True,
        # sign-mask generator
        mseq_degree: int = 7,
        sign_step: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core dims
        self.n_qubits: int = int(n_qubits)
        self.feature_dim: int = int(feature_dim)
        # block count: B = ceil(F / (2Q))
        self.B: int = int(math.ceil(self.feature_dim / (2 * max(1, self.n_qubits))))

        # scheduling parameters
        self.t: int = int(t % max(1, self.feature_dim))
        self.r, self.Delta = self._init_coprime_strides(F=self.feature_dim, r=r, Delta=Delta)

        # scrambler / entangler behavior
        self.swap_period: int = int(max(0, swap_period))  # 0 disables swaps
        self.ring_toggle: bool = bool(ring_toggle)

        # sign masks via m-sequence
        self.mseq_degree: int = int(max(3, mseq_degree))
        self.sign_step: int = self._choose_sign_step(self.mseq_degree, sign_step)
        self.s_mask, self.sp_mask = self._build_sign_masks()

    # --------------------- arithmetic helpers ---------------------
    @staticmethod
    def _coprime_candidates(F: int) -> list[int]:
        out = []
        c = 2
        while len(out) < 6 and c < 6 * F + 20:
            if math.gcd(c, F) == 1:
                out.append(c)
            c += 1
        if not out:
            out = [1]
        return out

    def _init_coprime_strides(self, F: int, r: Optional[int], Delta: Optional[int]) -> tuple[int, int]:
        cands = self._coprime_candidates(F)
        r_def = cands[0] if r is None else r
        D_def = (cands[1] if len(cands) > 1 else cands[0]) if Delta is None else Delta
        r_out = int(r_def) % F or 1
        D_out = int(D_def) % F or 1
        if math.gcd(r_out, F) != 1:
            for v in cands:
                if math.gcd(v, F) == 1:
                    r_out = v
                    break
        if math.gcd(D_out, F) != 1:
            for v in cands[1:] + cands[:1]:
                if math.gcd(v, F) == 1 and v != r_out:
                    D_out = v
                    break
        return r_out, D_out

    def _sigma(self, b: int, q: int) -> int:
        # σ_b(q) = (r*q + t + b*Δ) mod F
        return (self.r * q + self.t + b * self.Delta) % self.feature_dim

    # --------------------- sign mask (m-sequence) ---------------------
    @staticmethod
    def _lfsr_mseq_bits(degree: int, length: Optional[int] = None) -> np.ndarray:
        # Default taps: (deg, 1) often primitive for small degrees; degree=7 -> period 127
        taps = (degree, 1)
        L = (1 << degree) - 1 if length is None else int(length)
        state = (1 << degree) - 1  # nonzero seed
        bits = []
        for _ in range(L):
            out = state & 1
            fb = 0
            for tp in taps:
                fb ^= (state >> (tp - 1)) & 1
            state = (state >> 1) | (fb << (degree - 1))
            bits.append(out)
        return np.array(bits, dtype=int)

    def _choose_sign_step(self, degree: int, sign_step: Optional[int]) -> int:
        L = (1 << degree) - 1
        if sign_step is not None and math.gcd(sign_step, L) == 1:
            return int(sign_step)
        for s in (5, 7, 9, 11, 13, 17):
            if math.gcd(s, L) == 1:
                return s
        for s in range(2, L):
            if math.gcd(s, L) == 1:
                return s
        return 1

    def _build_sign_masks(self) -> tuple[np.ndarray, np.ndarray]:
        B, Q = self.B, self.n_qubits
        L = (1 << self.mseq_degree) - 1
        seq = self._lfsr_mseq_bits(self.mseq_degree)
        step = self.sign_step
        # offsets for two masks
        off_s = 0
        off_sp = L // 2
        def bit_to_sign(bit: int) -> int:
            return 1 if bit == 0 else -1
        s = np.empty((B, Q), dtype=int)
        sp = np.empty((B, Q), dtype=int)
        for b in range(B):
            for q in range(Q):
                idx = b * Q + q
                s[b, q] = bit_to_sign(seq[(off_s + step * idx) % L])
                sp[b, q] = bit_to_sign(seq[(off_sp + step * idx) % L])
        return s, sp

    # --------------------- circuit primitives ---------------------
    def _apply_scrambler(self, b: int) -> None:
        # C_b in {I, S^⊗Q}; alternate deterministically
        if (b % 2) == 1:
            for w in range(self.n_qubits):
                qml.S(wires=w)
        # else: identity

    def _apply_minimal_swaps(self, b: int) -> None:
        if self.swap_period <= 0:
            return
        if (b % self.swap_period) != (self.swap_period - 1):
            return
        Q = self.n_qubits
        if Q < 2:
            return
        # alternate parity of disjoint pairs across swap events
        parity = (b // self.swap_period) % 2
        start = parity  # 0 -> (0,1),(2,3)...; 1 -> (1,2),(3,4)...
        for i in range(start, Q - 1, 2):
            qml.SWAP(wires=[i, i + 1])

    def _apply_UP(self) -> None:
        # U_P = L_odd L_even L_odd; nearest-neighbor CNOT ring
        Q = self.n_qubits
        if Q < 2:
            return
        # L_odd: (1->2), (3->4), ..., ((Q-1)->(Q mod Q)) with ring on last odd
        for i in range(1, Q, 2):
            tgt = (i + 1) % Q
            qml.CNOT(wires=[i, tgt])
        # L_even: (0->1), (2->3), ... (no wrap)
        for i in range(0, Q - 1, 2):
            qml.CNOT(wires=[i, i + 1])
        # L_odd again
        for i in range(1, Q, 2):
            tgt = (i + 1) % Q
            qml.CNOT(wires=[i, tgt])

    def _apply_brickwork_E(self, b: int) -> None:
        # Two sublayers: 1-hop then 2-hop; alternate even/odd start; ring closure toggle
        Q = self.n_qubits
        if Q < 2:
            return
        start = 0 if (b % 2) == 0 else 1  # even-first vs odd-first
        ring_on = self.ring_toggle and ((b % 2) == 1)  # include ring edge on odd-first blocks to keep disjointness
        # 1-hop sublayer
        for i in range(start, Q - 1, 2):
            qml.CZ(wires=[i, i + 1])
        if ring_on and Q > 2 and start == 1:
            qml.CZ(wires=[Q - 1, 0])
        # 2-hop sublayer (directed alignment)
        if Q >= 3:
            start2 = start
            for i in range(start2, Q - 2, 2):
                qml.CZ(wires=[i, i + 2])
            if ring_on:
                if start2 == 0 and Q > 2:
                    qml.CZ(wires=[Q - 2, 0])
                elif start2 == 1 and Q > 3:
                    qml.CZ(wires=[Q - 1, 1])

    # --------------------- main feature map ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the C‑SCRAM D2A‑Leg feature map circuit.

        Args:
            x (np.ndarray): input data shape is (F,), values in [0, 1].
        """
        F = self.feature_dim
        Q = self.n_qubits
        B = self.B

        for b in range(B):
            # C_b E_b C_b^†
            self._apply_scrambler(b=b)
            self._apply_brickwork_E(b=b)
            qml.adjoint(self._apply_scrambler)(b=b)

            # periodic minimal SWAPs (diversify neighborhoods without deep scrambling)
            self._apply_minimal_swaps(b=b)

            # Parity-mixed RZ layer: U_P^† (⊗ RZ(pi s'_bq x_{σ_b(q+2)})) U_P
            qml.adjoint(self._apply_UP)()
            for q in range(Q):
                idx = self._sigma(b=b, q=(q + 2) % max(1, Q))
                angle = float(np.pi * self.sp_mask[b, q] * x[idx % F])
                qml.RZ(phi=angle, wires=q)
            self._apply_UP()

            # Local dual-axis uploads: RZ(pi (-s_bq) x_{σ_b(q-1)}), then RY(pi s_bq x_{σ_b(q)})
            for q in range(Q):
                idx_z = self._sigma(b=b, q=(q - 1) % max(1, Q))
                angle_z = float(np.pi * (-self.s_mask[b, q]) * x[idx_z % F])
                qml.RZ(phi=angle_z, wires=q)
            for q in range(Q):
                idx_y = self._sigma(b=b, q=q)
                angle_y = float(np.pi * self.s_mask[b, q] * x[idx_y % F])
                qml.RY(phi=angle_y, wires=q)
