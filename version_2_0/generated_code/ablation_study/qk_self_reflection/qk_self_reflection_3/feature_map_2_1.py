import numpy as np
import math
from typing import Optional
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CSCRAMPPPMNAFeatureMap(BaseFeatureMap):
    """C‑SCRAM++ PMNA: Parity‑Mixed, Neighbor‑Aligned feature map.

    Implements a depth-B data re-uploading feature map with balanced single-qubit uploads (RY/RZ),
    deterministic Clifford scramblers, a shallow brickwork CZ entangler, and a 3-layer CNOT parity
    mixer U_P that conjugates local RZs into short-range Z-parities.

    Angles are strictly linear in inputs: {± pi * x_j}, non-trainable.

    Default parameters are chosen for F=80 and typical Q=10.
    """

    def __init__(
        self,
        n_qubits: int,
        feature_dim: int = 80,
        ent_layers: int = 1,
        ring_connect: bool = True,
        use_swaps: bool = True,
        # index scheduling parameters; if None, chosen adaptively to be coprime to F
        r: Optional[int] = None,
        Delta: Optional[int] = None,
        t: int = 0,
        delta: Optional[int] = None,
        # sign mask generator (m-sequence)
        mseq_degree: int = 7,
        sign_step: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.feature_dim: int = int(feature_dim)
        self.ent_layers: int = int(max(1, ent_layers))
        self.ring_connect: bool = bool(ring_connect)
        self.use_swaps: bool = bool(use_swaps)
        self.t: int = int(t % max(1, self.feature_dim))

        # choose coprime strides to F for scheduling
        self.r: int
        self.delta_sigma: int  # corresponds to Delta in the formula
        self.delta_tau: int    # corresponds to delta in the formula
        self.r, self.delta_sigma, self.delta_tau = self._init_coprime_strides(
            F=self.feature_dim, r=r, Delta=Delta, delta=delta
        )

        # blocks B = ceil(F / (2Q))
        self.B: int = int(math.ceil(self.feature_dim / (2 * max(1, self.n_qubits))))

        # sign masks via m-sequence
        self.mseq_degree: int = int(max(3, mseq_degree))
        self.sign_step: int = self._choose_sign_step(self.mseq_degree, sign_step)
        self.s_y, self.s_z, self.s_p = self._build_sign_masks()

    # ------------------------- helpers: arithmetic/scheduling -------------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        return math.gcd(a, b)

    def _init_coprime_strides(
        self, F: int, r: Optional[int], Delta: Optional[int], delta: Optional[int]
    ) -> tuple[int, int, int]:
        def first_coprimes(nn: int, k: int) -> list[int]:
            vals = []
            c = 2
            while len(vals) < k and c < 5 * nn + 10:
                if math.gcd(c, nn) == 1:
                    vals.append(c)
                c += 1
            if len(vals) < k:
                # fallback to arbitrary distinct positives
                vals += list(range(c, c + (k - len(vals))))
            return vals

        if r is None or Delta is None or delta is None:
            choices = first_coprimes(F, 3)
            r_default, Delta_default, delta_default = choices[0], choices[1], choices[2]
            rr = r_default if r is None else r
            DD = Delta_default if Delta is None else Delta
            dd = delta_default if delta is None else delta
        else:
            rr, DD, dd = r, Delta, delta
        # ensure within modulo F domain and coprime
        rr = int(rr) % F or 1
        DD = int(DD) % F or 1
        dd = int(dd) % F or 1
        if math.gcd(rr, F) != 1:
            rr = rr + 1 if math.gcd(rr + 1, F) == 1 else rr
        if math.gcd(DD, F) != 1:
            DD = DD + 1 if math.gcd(DD + 1, F) == 1 else DD
        if math.gcd(dd, F) != 1:
            dd = dd + 1 if math.gcd(dd + 1, F) == 1 else dd
        return rr, DD, dd

    def _sigma(self, b: int, q: int) -> int:
        # sigma_b(q) = (r*q + t + b*Delta) mod F
        return (self.r * q + self.t + b * self.delta_sigma) % self.feature_dim

    def _tau(self, b: int, q: int) -> int:
        # tau_b(q) = (sigma_b((q+1) mod Q) + d_b) mod F, with d_b = b*delta mod F
        q1 = (q + 1) % self.n_qubits
        sigma_next = (self.r * q1 + self.t + b * self.delta_sigma) % self.feature_dim
        d_b = (b * self.delta_tau) % self.feature_dim
        return (sigma_next + d_b) % self.feature_dim

    # ------------------------- helpers: sign masks via m-sequence -------------------------
    @staticmethod
    def _lfsr_mseq_bits(degree: int, taps: Optional[tuple[int, int]] = None, length: Optional[int] = None) -> np.ndarray:
        # Default primitive polynomial taps for degree 7: x^7 + x + 1 -> (7,1)
        if taps is None:
            if degree == 7:
                taps = (7, 1)
            else:
                # heuristic: use (deg, 1); often primitive for many degrees
                taps = (degree, 1)
        L = (1 << degree) - 1 if length is None else int(length)
        state = (1 << degree) - 1  # non-zero seed: all ones
        bits = []
        for _ in range(L):
            out = state & 1
            # XOR taps (1-based indexing)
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
        # pick a small odd step coprime to L
        for s in (5, 7, 9, 11, 13):
            if math.gcd(s, L) == 1:
                return s
        # fallback
        for s in range(2, L):
            if math.gcd(s, L) == 1:
                return s
        return 1

    def _build_sign_masks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        B, Q = self.B, self.n_qubits
        L = (1 << self.mseq_degree) - 1
        seq = self._lfsr_mseq_bits(self.mseq_degree)
        step = self.sign_step
        # remap bits -> {+1,-1}: 0 -> +1, 1 -> -1
        def bit_to_sign(bit: int) -> int:
            return 1 if bit == 0 else -1

        s_y = np.empty((B, Q), dtype=int)
        s_z = np.empty((B, Q), dtype=int)
        s_p = np.empty((B, Q), dtype=int)
        # use three offsets spaced across the cycle
        offs_y = 0
        offs_z = L // 3
        offs_p = (2 * L) // 3
        for b in range(B):
            for q in range(Q):
                idx = b * Q + q
                s_y[b, q] = bit_to_sign(seq[(offs_y + step * idx) % L])
                s_z[b, q] = bit_to_sign(seq[(offs_z + step * idx) % L])
                s_p[b, q] = bit_to_sign(seq[(offs_p + step * idx) % L])
        return s_y, s_z, s_p

    # ------------------------- circuit subroutines -------------------------
    def _apply_scrambler(self, b: int) -> None:
        kind = b % 4  # periodic small Clifford set: I, H, S, HS
        Q = self.n_qubits
        if kind == 0:
            return
        elif kind == 1:
            for w in range(Q):
                qml.Hadamard(wires=w)
        elif kind == 2:
            for w in range(Q):
                qml.S(wires=w)
        else:  # kind == 3, apply H then S on each wire
            for w in range(Q):
                qml.Hadamard(wires=w)
                qml.S(wires=w)

    def _apply_brickwork_cz(self) -> None:
        Q = self.n_qubits
        if Q < 2:
            return
        for _ in range(self.ent_layers):
            # even layer: (0,1), (2,3), ...
            for i in range(0, Q - 1, 2):
                qml.CZ(wires=[i, i + 1])
            # odd layer: (1,2), (3,4), ... plus ring (Q-1,0) if enabled
            for i in range(1, Q - 1, 2):
                qml.CZ(wires=[i, i + 1])
            if self.ring_connect:
                qml.CZ(wires=[Q - 1, 0])

    def _apply_even_swaps(self) -> None:
        Q = self.n_qubits
        if Q < 2:
            return
        for i in range(0, Q - 1, 2):
            qml.SWAP(wires=[i, i + 1])

    def _apply_UP(self) -> None:
        # U_P = L_odd L_even L_odd (nearest-neighbor CNOT ring)
        Q = self.n_qubits
        if Q < 2:
            return
        # L_odd
        for i in range(1, Q, 2):
            tgt = (i + 1) % Q
            qml.CNOT(wires=[i, tgt])
        # L_even
        for i in range(0, Q - 1, 2):
            qml.CNOT(wires=[i, i + 1])
        # L_odd again
        for i in range(1, Q, 2):
            tgt = (i + 1) % Q
            qml.CNOT(wires=[i, tgt])

    # ------------------------- main feature map -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the C‑SCRAM++ PMNA feature map.
        The input data is a sample compressed into F features by PCA, normalized in [0, 1].

        Args:
            x (np.ndarray): input data shape is (F,).
        """
        Q = self.n_qubits
        F = self.feature_dim
        B = self.B

        # Iterate over blocks
        for b in range(B):
            # C_b E_b C_b^
            self._apply_scrambler(b=b)
            self._apply_brickwork_cz()
            qml.adjoint(self._apply_scrambler)(b=b)

            # occasional small swaps to vary neighborhoods (at most once every 2 blocks)
            if self.use_swaps and (b % 2 == 1):
                self._apply_even_swaps()

            # U_P^\dagger (⊗ RZ(pi * s_p * x_{tau})) U_P
            qml.adjoint(self._apply_UP)()
            for q in range(Q):
                idx_tau = self._tau(b, q)
                angle_p = float(np.pi * self.s_p[b, q] * x[idx_tau % F])
                qml.RZ(phi=angle_p, wires=q)
            self._apply_UP()

            # (⊗ RZ(pi * s_z * x_{tau}) RY(pi * s_y * x_{sigma}))
            for q in range(Q):
                idx_tau = self._tau(b, q)
                angle_z = float(np.pi * self.s_z[b, q] * x[idx_tau % F])
                qml.RZ(phi=angle_z, wires=q)
            for q in range(Q):
                idx_sigma = self._sigma(b, q)
                angle_y = float(np.pi * self.s_y[b, q] * x[idx_sigma % F])
                qml.RY(phi=angle_y, wires=q)
