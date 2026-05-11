import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional
from math import gcd


class OGPSxPS5CZASDFeatureMap(BaseFeatureMap):
    """OGP‑Sx‑PS5‑CZ‑ASD feature map.

    Single Orthogonal Parity adjacent to CZ with Angle‑Scale Dithering.
    Deterministic, non-trainable, qubit-agnostic mapping with:
      - Linear preprocessing with fixed per-feature scales
      - Orthonormal DCT (type II) basis transform y = S x̄
      - Single-parity palindromic CNOT ladder per block (m_b in {3,5})
      - Alternating scrambler C_b ∈ {I, H_alt}
      - CZ brickwork entangler with ring closure
      - Modular, coprime indexing schedules covering all features
      - Deterministic sign masks and dithering scales per family (Y, Z, parity)

    Args:
        n_qubits (int): number of qubits (wires)
        scales (Optional[np.ndarray], optional): fixed positive per-feature scale vector c (x̄ = x / c).
            If None, defaults to all-ones. Shape must match number of features F in the incoming sample.
    """

    def __init__(self, n_qubits: int, scales: Optional[np.ndarray] = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # Fixed dithering base sets (non-trainable)
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self._A_y = np.array([np.pi / 2.0, np.pi / np.sqrt(3.0)], dtype=float)
        self._A_z = np.array([np.pi / (2.0 * np.sqrt(2.0)), np.pi / (2.0 * np.sqrt(5.0))], dtype=float)
        self._A_p = np.array([np.pi / phi, np.pi / np.sqrt(7.0)], dtype=float)
        self._p_candidates = [3, 5, 7, 11]

        # Deterministic seeds for sign masks (non-trainable)
        self._seed_base_y = 314159
        self._seed_base_z = 271828
        self._seed_base_p = 161803

        # User-provided per-feature scales (may be None -> set on first call)
        self._user_scales: Optional[np.ndarray] = None if scales is None else np.array(scales, dtype=float)

        # Lazy-built caches dependent on feature count F and wires Q
        self._F: Optional[int] = None
        self._B: Optional[int] = None
        self._S_DCT: Optional[np.ndarray] = None
        self._scales: Optional[np.ndarray] = None
        self._r: Optional[int] = None
        self._t: Optional[int] = None
        self._Delta: Optional[int] = None
        self._delta: Optional[int] = None
        self._delta3: Optional[int] = None
        self._delta5: Optional[int] = None
        self._alpha_y: Optional[np.ndarray] = None
        self._alpha_z: Optional[np.ndarray] = None
        self._alpha_p: Optional[np.ndarray] = None
        self._sign_y: Optional[np.ndarray] = None  # shape (B, Q)
        self._sign_z: Optional[np.ndarray] = None  # shape (B, Q)
        self._sign_p: Optional[np.ndarray] = None  # shape (B, Q)

    # -------------------- internal helpers --------------------
    def _pick_coprime(self, F: int, candidates: list[int], fallback_start: int = 3) -> int:
        for c in candidates:
            if gcd(c, F) == 1:
                return c
        # Fallback: search upwards for first coprime
        k = fallback_start
        while True:
            if gcd(k, F) == 1:
                return k
            k += 2  # odd scan is fine

    def _pick_period(self, Q: int) -> int:
        # Minimal candidate in the set with gcd(p, Q) = 1
        for p in self._p_candidates:
            if gcd(p, Q) == 1:
                return p
        # Fallback: find next odd coprime
        p = 3
        while gcd(p, Q) != 1:
            p += 2
        return p

    def _build_dct2_matrix(self, F: int) -> np.ndarray:
        # Orthonormal DCT-II matrix S with S^T S = I
        n = np.arange(F, dtype=float)
        k = np.arange(F, dtype=float)[:, None]
        # base orthonormal scale
        scale = np.sqrt(2.0 / F) * np.cos(np.pi * (n + 0.5) * (k) / F)
        scale[0, :] *= 1.0 / np.sqrt(2.0)
        return scale

    def _gen_balanced_signs(self, length: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        # Balanced +/-1 with |count(+1) - count(-1)| <= 1
        half = length // 2
        signs = np.array([1] * (length - half) + [-1] * half, dtype=int)
        rng.shuffle(signs)
        return signs

    def _ensure_precomputed(self, x: np.ndarray) -> None:
        Q = self.n_qubits
        F = int(x.size)
        if self._F == F and self._alpha_y is not None:
            return

        # Feature count and blocks
        self._F = F
        self._B = int(np.ceil(F / (2 * Q))) if Q > 0 else 0

        # Per-feature scales
        if self._user_scales is not None:
            if self._user_scales.size != F:
                # If mismatched, fall back to ones for safety
                self._scales = np.ones(F, dtype=float)
            else:
                self._scales = np.clip(self._user_scales, 1e-12, None)
        else:
            self._scales = np.ones(F, dtype=float)

        # Orthonormal DCT S
        self._S_DCT = self._build_dct2_matrix(F)

        # Modular schedule constants with gcd(..., F) = 1
        self._r = self._pick_coprime(F, [3, 5, 7, 9, 11])
        self._t = 1 % F
        self._Delta = self._pick_coprime(F, [7, 9, 11, 13, 17])
        self._delta = self._pick_coprime(F, [11, 13, 17, 19])
        self._delta3 = self._pick_coprime(F, [13, 17, 19, 23])
        self._delta5 = self._pick_coprime(F, [17, 19, 23, 29])

        # Dithering scales per qubit with period coprime to Q
        p_y = self._pick_period(Q)
        p_z = self._pick_period(Q)
        p_p = self._pick_period(Q)

        def build_alpha(base_vals: np.ndarray, p: int, Q: int) -> np.ndarray:
            arr = np.empty(Q, dtype=float)
            L = base_vals.size
            for q in range(Q):
                arr[q] = base_vals[(q % p) % L]
            return arr

        self._alpha_y = build_alpha(self._A_y, p_y, Q)
        self._alpha_z = build_alpha(self._A_z, p_z, Q)
        self._alpha_p = build_alpha(self._A_p, p_p, Q)

        # Deterministic sign masks (balanced LFSR-like)
        L = (self._B if self._B is not None else 0) * Q
        base_y = self._gen_balanced_signs(L, seed=self._seed_base_y + F * 101 + Q)
        base_z = self._gen_balanced_signs(L, seed=self._seed_base_z + F * 103 + Q)
        base_p = self._gen_balanced_signs(L, seed=self._seed_base_p + F * 107 + Q)
        self._sign_y = base_y.reshape(self._B, Q) if L > 0 else np.zeros((0, Q), dtype=int)
        self._sign_z = base_z.reshape(self._B, Q) if L > 0 else np.zeros((0, Q), dtype=int)
        self._sign_p = base_p.reshape(self._B, Q) if L > 0 else np.zeros((0, Q), dtype=int)

    # Indexing maps per formula
    def _sigma(self, b: int, q: int) -> int:
        F = self._F
        return (self._r * q + self._t + b * self._Delta) % F

    def _tau_local(self, b: int, q: int) -> int:
        F = self._F
        q1 = (q + 1) % self.n_qubits
        sigma_q1 = (self._r * q1 + self._t + b * self._Delta) % F
        d_b = (b * self._delta) % F
        return (sigma_q1 + d_b) % F

    def _tau_parity(self, b: int, q: int) -> int:
        F = self._F
        if b % 2 == 0:
            # even b: neighbor-aligned to current sigma + delta3
            sigma_q = (self._r * q + self._t + b * self._Delta) % F
            d3 = (b * self._delta3) % F
            return (sigma_q + d3) % F
        else:
            # odd b: lookahead by 2 in qubit index + delta5
            q2 = (q + 2) % self.n_qubits
            sigma_q2 = (self._r * q2 + self._t + b * self._Delta) % F
            d5 = (b * self._delta5) % F
            return (sigma_q2 + d5) % F

    def _apply_scrambler(self, b: int) -> None:
        # C_b in {I, H_alt}; use H on alternating subset when b even, identity when b odd
        if b % 2 == 0:
            for q in range(self.n_qubits):
                if q % 2 == 0:
                    qml.Hadamard(wires=q)

    def _apply_scrambler_dagger(self, b: int) -> None:
        # Hadamard is self-inverse
        self._apply_scrambler(b)

    def _apply_parity_palindromic(self, b: int, y: np.ndarray) -> None:
        # Build nearest-neighbor CNOT chain over m_b consecutive wires
        Q = self.n_qubits
        if Q == 0:
            return
        m = 3 if (b % 2 == 0) else 5
        m = min(m, Q)
        start = 0 if (b % 2 == 0) else 1 % Q
        chain = [((start + k) % Q) for k in range(m)]
        # forward ladder
        for i in range(len(chain) - 1):
            qml.CNOT(wires=[chain[i], chain[i + 1]])
        # embedded single-qubit RZ uploads (become multi-Z strings under conjugation)
        for q in range(Q):
            angle = self._alpha_p[q] * self._sign_p[b, q] * y[self._tau_parity(b, q)]
            qml.RZ(phi=angle, wires=q)
        # reverse ladder
        for i in reversed(range(len(chain) - 1)):
            qml.CNOT(wires=[chain[i], chain[i + 1]])

    def _apply_cz_brickwork(self) -> None:
        Q = self.n_qubits
        if Q < 2:
            return
        # even bonds with ring closure
        for i in range(0, Q, 2):
            qml.CZ(wires=[i, (i + 1) % Q])
        # odd bonds with ring closure
        for i in range(1, Q, 2):
            qml.CZ(wires=[i, (i + 1) % Q])

    # -------------------- public API --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the OGP‑Sx‑PS5‑CZ‑ASD feature map.
        The input data is a sample compressed to F features (default F=80) and scaled to [0, 1].

        Args:
            x (np.ndarray): input data shape is (F,).
        """
        # Prepare schedules and constants lazily
        self._ensure_precomputed(x)

        # Linear preprocessing: x̄ = D^{-1} x, then y = S x̄ (orthonormal DCT)
        xbar = x / self._scales
        y = self._S_DCT @ xbar

        Q = self.n_qubits
        B = self._B

        # Iterate blocks
        for b in range(B):
            # Local uploads: RY then RZ using modular coverage indices
            for q in range(Q):
                idx_sigma = self._sigma(b, q)
                idx_tau = self._tau_local(b, q)
                angle_y = self._alpha_y[q] * self._sign_y[b, q] * xbar[idx_sigma]
                angle_z = self._alpha_z[q] * self._sign_z[b, q] * xbar[idx_tau]
                qml.RY(phi=angle_y, wires=q)
                qml.RZ(phi=angle_z, wires=q)

            # Scrambler C_b
            self._apply_scrambler(b)

            # Parity conjugation (palindromic ladder) with DCT features
            self._apply_parity_palindromic(b, y)

            # CZ brickwork entangler
            self._apply_cz_brickwork()

            # Undo scrambler (C_b†)
            self._apply_scrambler_dagger(b)
