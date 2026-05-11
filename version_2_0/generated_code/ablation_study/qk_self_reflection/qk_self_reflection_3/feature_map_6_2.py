import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List
from math import gcd


class OGPSxP235CZFeatureMap(BaseFeatureMap):
    """OGP‑Sx‑P235‑CZ feature map.

    Single Orthogonal Parity with 2/3/5‑Body Cycling Adjacent to CZ (Refined).
    Deterministic, non-trainable, and qubit-agnostic. Angles are linear in x or in y = S x̄.

    Args:
        n_qubits (int): number of qubits
        scales (Optional[np.ndarray]): Optional fixed positive per-feature scale c, used as x̄ = x / c.
            If None, defaults to vector of ones (no rescaling). Shape must match feature dimension F.
    """

    def __init__(self, n_qubits: int, scales: Optional[np.ndarray] = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # Optional user-provided linear scales (fixed, non-trainable)
        self._user_scales: Optional[np.ndarray] = None if scales is None else np.array(scales, dtype=float)

        # Constants (non-trainable)
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self._alpha_y: float = float(np.pi / 2.0)
        self._alpha_z: float = float(np.pi / (2.0 * np.sqrt(2.0)))
        self._alpha_p: float = float(np.pi / phi)

        # Lazy caches dependent on (F, Q)
        self._F: Optional[int] = None
        self._B: Optional[int] = None
        self._scales: Optional[np.ndarray] = None  # length F
        self._S_DCT: Optional[np.ndarray] = None   # (F, F)

        # Modular schedule integers (coprime with F)
        self._r: Optional[int] = None
        self._t: Optional[int] = None
        self._Delta: Optional[int] = None
        self._delta: Optional[int] = None
        self._delta2: Optional[int] = None
        self._delta3: Optional[int] = None
        self._delta5: Optional[int] = None

        # Sign masks (B, Q) for Y, Z, and parity (deterministic LFSR-based)
        self._sign_y: Optional[np.ndarray] = None
        self._sign_z: Optional[np.ndarray] = None
        self._sign_p: Optional[np.ndarray] = None

    # -------------------- internal utilities --------------------
    def _pick_coprime(self, F: int, candidates: List[int]) -> int:
        for c in candidates:
            if gcd(c, F) == 1:
                return c
        # fallback linear scan for safety
        k = 3
        while gcd(k, F) != 1:
            k += 2
        return k

    def _build_dct2_matrix(self, F: int) -> np.ndarray:
        # Orthonormal DCT-II (rows orthonormal)
        n = np.arange(F, dtype=float)
        k = np.arange(F, dtype=float)[:, None]
        S = np.sqrt(2.0 / F) * np.cos(np.pi * (n + 0.5) * k / F)
        S[0, :] *= 1.0 / np.sqrt(2.0)
        return S

    def _lfsr_signs(self, length: int, seed: int = 0xACE1) -> np.ndarray:
        # 16-bit LFSR, taps x^16 + x^14 + x^13 + x^11 + 1 (0xB400)
        if length <= 0:
            return np.zeros(0, dtype=int)
        state = int(seed) & 0xFFFF or 0xACE1
        taps = 0xB400
        bits = []
        for _ in range(length):
            lsb = state & 1
            bits.append(lsb)
            state >>= 1
            if lsb:
                state ^= taps
        signs = np.where(np.array(bits, dtype=int) == 1, 1, -1)
        # balance to ensure roughly equal ±1 counts
        diff = int(np.sum(signs))  # in steps of 2
        if diff != 0:
            # Flip the first |diff|//2 entries to reduce imbalance
            flips_needed = abs(diff) // 2
            idx = 0
            while flips_needed > 0 and idx < length:
                signs[idx] *= -1
                flips_needed -= 1
                idx += 1
        return signs

    def _ensure_precomputed(self, x: np.ndarray) -> None:
        Q = self.n_qubits
        F = int(x.size)
        if self._F == F and self._sign_y is not None:
            return

        self._F = F
        self._B = int(np.ceil(F / (2 * Q))) if Q > 0 else 0

        # Scales
        if self._user_scales is not None and self._user_scales.size == F:
            self._scales = np.clip(self._user_scales.astype(float), 1e-12, None)
        else:
            self._scales = np.ones(F, dtype=float)

        # Orthonormal transform S (DCT-II)
        self._S_DCT = self._build_dct2_matrix(F)

        # Modular schedule with gcd(..., F) = 1
        self._r = self._pick_coprime(F, [1, 3, 5, 7, 9, 11])
        self._t = 1 % F
        self._Delta = self._pick_coprime(F, [7, 9, 11, 13, 17])
        self._delta = self._pick_coprime(F, [11, 13, 17, 19])
        self._delta2 = self._pick_coprime(F, [5, 7, 11, 13])
        self._delta3 = self._pick_coprime(F, [13, 17, 19, 23])
        self._delta5 = self._pick_coprime(F, [17, 19, 23, 29])

        # Deterministic sign masks via LFSR, reshape to (B, Q)
        L = self._B * Q
        base_seed_y = (0xA5A5 ^ F ^ (Q << 8)) & 0xFFFF
        base_seed_z = (0x5A5A ^ (F << 1) ^ (Q << 7)) & 0xFFFF
        base_seed_p = (0x1D0F ^ (F << 2) ^ (Q << 6)) & 0xFFFF
        self._sign_y = self._lfsr_signs(L, seed=base_seed_y).reshape(self._B, Q) if L > 0 else np.zeros((0, Q), dtype=int)
        self._sign_z = self._lfsr_signs(L, seed=base_seed_z).reshape(self._B, Q) if L > 0 else np.zeros((0, Q), dtype=int)
        self._sign_p = self._lfsr_signs(L, seed=base_seed_p).reshape(self._B, Q) if L > 0 else np.zeros((0, Q), dtype=int)

    # -------------------- indexing maps --------------------
    def _sigma(self, b: int, q: int) -> int:
        # Local upload index
        return (self._r * q + self._t + b * self._Delta) % self._F

    def _tau_local(self, b: int, q: int) -> int:
        # Neighbor-aligned local Z index
        q1 = (q + 1) % self.n_qubits
        d_b = (b * self._delta) % self._F
        return (self._r * q1 + self._t + b * self._Delta + d_b) % self._F

    def _tau_parity(self, b: int, q_target: int, w: int) -> int:
        # Support-aware parity index; simple lookahead depending on weight
        if w == 2:
            offs = 0
            d = (b * self._delta2) % self._F
        elif w == 3:
            offs = 1
            d = (b * self._delta3) % self._F
        else:
            offs = 2
            d = (b * self._delta5) % self._F
        qk = (q_target + offs) % self.n_qubits
        return (self._r * qk + self._t + b * self._Delta + d) % self._F

    # -------------------- building blocks --------------------
    def _apply_scrambler(self, b: int) -> None:
        # C_b: even b -> Hadamard on even wires, odd b -> identity
        if b % 2 == 0:
            for q in range(self.n_qubits):
                if q % 2 == 0:
                    qml.Hadamard(wires=q)

    def _apply_scrambler_dagger(self, b: int) -> None:
        # Hadamard is self-inverse
        self._apply_scrambler(b)

    def _groups_disjoint(self, Q: int, w: int) -> List[List[int]]:
        # Disjoint contiguous groups of length w along ring, starting at 0
        if w > Q:
            return []
        groups: List[List[int]] = []
        s = 0
        while s + w <= Q:
            g = [ (s + k) % Q for k in range(w) ]
            groups.append(g)
            s += w
        return groups

    def _parity_conjugation(self, b: int, y: np.ndarray, w: int) -> None:
        # Implement U_P^(w)† [⊗ RZ(...) on group targets] U_P^(w) using palindromic disjoint ladders
        Q = self.n_qubits
        if Q < 2 or w < 2:
            return
        w = min(w, Q)
        groups = self._groups_disjoint(Q, w)
        if not groups:
            return
        # forward ladders for all groups (disjoint => commute)
        for g in groups:
            for i in range(w - 1):
                qml.CNOT(wires=[g[i], g[i + 1]])
        # apply RZ on each group tail (target)
        for g in groups:
            t = g[-1]
            angle = self._alpha_p * self._sign_p[b, t] * y[self._tau_parity(b, t, w)]
            qml.RZ(phi=angle, wires=t)
        # reverse ladders (palindrome)
        for g in reversed(groups):
            for i in reversed(range(w - 1)):
                qml.CNOT(wires=[g[i], g[i + 1]])

    def _cz_brickwork(self) -> None:
        Q = self.n_qubits
        if Q < 2:
            return
        # even bonds
        for i in range(0, Q, 2):
            qml.CZ(wires=[i, (i + 1) % Q])
        # odd bonds
        for i in range(1, Q, 2):
            qml.CZ(wires=[i, (i + 1) % Q])

    # -------------------- public API --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the OGP‑Sx‑P235‑CZ feature map.

        Args:
            x (np.ndarray): input data shape is (F,). F can vary; defaults target F=80.
        """
        # Prepare constants and schedules lazily
        self._ensure_precomputed(x)

        # Preprocess: x̄ = D^{-1} x, y = S x̄ (orthonormal DCT-II)
        xbar = x / self._scales
        y = self._S_DCT @ xbar

        Q = self.n_qubits
        B = self._B

        for b in range(B):
            # (i) Local single-qubit uploads: RY then RZ on raw x̄
            for q in range(Q):
                idx_y = self._sigma(b, q)
                idx_z = self._tau_local(b, q)
                ang_y = self._alpha_y * self._sign_y[b, q] * xbar[idx_y]
                ang_z = self._alpha_z * self._sign_z[b, q] * xbar[idx_z]
                qml.RY(phi=ang_y, wires=q)
                qml.RZ(phi=ang_z, wires=q)

            # (ii) Scrambler C_b
            self._apply_scrambler(b)

            # (iii) Parity lift with 2/3/5-body cycling, using y=S x̄
            w_cycle = [2, 3, 5]
            w = w_cycle[b % 3]
            self._parity_conjugation(b, y, w)

            # (iv) CZ brickwork entangler
            self._cz_brickwork()

            # (v) Undo scrambler
            self._apply_scrambler_dagger(b)
