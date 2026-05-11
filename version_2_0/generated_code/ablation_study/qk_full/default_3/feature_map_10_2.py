import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Sequence, Tuple
from math import gcd


class HPMT_v10_RoleRot_AXMask_Depth3_v1_2(BaseFeatureMap):
    """HPMT‑v10‑RoleRot‑AXMask‑Depth3‑v1.2 feature map.

    Deterministic coprime-stride scheduling, robust per-feature scaling, and
    depth-3 role rotations with brickwork mixers and CZ diffuser. Qubit-agnostic
    and linear in input features.
    """

    _EPS: float = 1e-8

    def __init__(
        self,
        n_qubits: int,
        coverage_C: float = 3.0,
        kappa: float = float(np.pi / 4.0),
        beta: float = float(np.sqrt(2.0) / 10.0),
        scale_palette: Optional[Sequence[float]] = None,
        mask_palette: Optional[Sequence[float]] = None,
        clip_angles: bool = True,
        wrap_mode: bool = False,
        mixer_type: str = "brickwork",
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits.
            coverage_C (float, optional): coverage multiplier C in B = ceil(C * M / (3 * Q_eff)).
            kappa (float, optional): global scale coefficient.
            beta (float, optional): irrational micro-scale to avoid commensurability.
            scale_palette (Sequence[float] or None, optional): per-block scaling palette (cycled).
            mask_palette (Sequence[float] or None, optional): per-(b,q) mask palette (cycled).
            clip_angles (bool, optional): clip |theta| <= pi/2.
            wrap_mode (bool, optional): if True, use all Q wires with feature cycling; else Q_eff = min(Q, M).
            mixer_type (str, optional): 'brickwork' mixer (default).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.coverage_C: float = float(coverage_C)
        self.kappa: float = float(kappa)
        self.beta: float = float(beta)
        # default palettes
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self.scale_palette: List[float] = (
            list(scale_palette)
            if scale_palette is not None
            else [1.0, float(1.0 / np.sqrt(2.0)), 0.5, float(1.0 / phi), float(1.0 / np.pi), float(1.0 / np.sqrt(3.0))]
        )
        self.mask_palette: List[float] = (
            list(mask_palette)
            if mask_palette is not None
            else [1.0, float(1.0 / np.sqrt(2.0)), float(1.0 / phi)]
        )
        self.clip_angles: bool = bool(clip_angles)
        self.wrap_mode: bool = bool(wrap_mode)
        self.mixer_type: str = str(mixer_type)

        # training-time robust scaler p99 (per-feature). If None, defaults to 1.
        self._p99: Optional[np.ndarray] = None  # shape (M,)

        # schedule cache
        self._cache_key: Optional[Tuple[int, int, int, bool]] = None  # (M, Q_eff, B, wrap)
        self._sigma_idx: Optional[np.ndarray] = None  # (B, Q_eff)
        self._tau_idx: Optional[np.ndarray] = None    # (B, Q_eff)
        self._tau2_idx: Optional[np.ndarray] = None   # (B, Q_eff)

    # --------------------------- Configuration from training ---------------------------
    def configure_from_training(self, p99: Optional[np.ndarray] = None) -> None:
        """Provide robust per-feature scaling statistics from training.

        Args:
            p99 (np.ndarray or None): per-feature 99th percentile of |x_j|, shape (M,).
        """
        if p99 is not None:
            p = np.asarray(p99, dtype=float)
            p = np.maximum(p, self._EPS)
            self._p99 = p
        # invalidate cache because feature count may change
        self._invalidate_cache()

    # -------------------------------- Internal utilities --------------------------------
    def _invalidate_cache(self) -> None:
        self._cache_key = None
        self._sigma_idx = None
        self._tau_idx = None
        self._tau2_idx = None

    @staticmethod
    def _prime_factors(n: int) -> List[int]:
        pf: List[int] = []
        x = n
        d = 2
        while d * d <= x:
            while x % d == 0:
                pf.append(d)
                x //= d
            d += 1
        if x > 1:
            pf.append(x)
        return sorted(list(set(pf)))

    @classmethod
    def _choose_lcg_coeffs(cls, modulus: int) -> Tuple[int, int]:
        # Deterministically choose (a, c) satisfying Hull–Dobell for full-period LCG modulo 'modulus'.
        if modulus <= 1:
            return 0, 0
        primes = cls._prime_factors(modulus)
        # choose c coprime with modulus
        c = 1
        while gcd(c, modulus) != 1:
            c += 1
        # choose smallest a such that a-1 divisible by all prime factors; if modulus % 4 == 0 then (a-1)%4==0
        a_candidate = 2
        while True:
            ok = True
            for p in primes:
                if (a_candidate - 1) % p != 0:
                    ok = False
                    break
            if ok and (modulus % 4 != 0 or (a_candidate - 1) % 4 == 0):
                a = a_candidate
                break
            a_candidate += 1
        return int(a), int(c)

    @staticmethod
    def _coprime_set(M: int) -> List[int]:
        return [r for r in range(1, max(M, 1)) if gcd(r, M) == 1]

    def _build_stride_family(self, M: int) -> Tuple[List[int], Tuple[int, int]]:
        # Create S_det of length L by sub-sampling the coprime set deterministically
        S = self._coprime_set(M) if M > 1 else [1]
        if len(S) == 0:
            return [1], (0, 0)
        L_target = int(min(len(S), max(16, int(np.ceil(0.05 * float(M))))))
        step = max(1, len(S) // L_target)
        S_det = S[::step][:L_target]
        if len(S_det) == 0:
            S_det = [S[0]]
        aL, cL = self._choose_lcg_coeffs(len(S_det)) if len(S_det) > 1 else (0, 0)
        return S_det, (aL, cL)

    def _ensure_schedule(self, M: int, Q_eff: int, B: int, wrap: bool) -> None:
        key = (M, Q_eff, B, wrap)
        if self._cache_key == key and self._sigma_idx is not None:
            return
        # Build deterministic strides per block
        S_det, (aL, cL) = self._build_stride_family(M)
        L = len(S_det)
        # sequence for stride indices i_b via LCG modulo L
        i_b = 0
        strides: List[int] = []
        for _ in range(B):
            strides.append(S_det[i_b])
            if L > 1:
                i_b = (aL * i_b + cL) % L
        # offset step coprime with M
        o_step = S_det[1 % L] if L >= 2 else 1
        if gcd(o_step, M) != 1:
            for r in S_det:
                if gcd(r, M) == 1:
                    o_step = r
                    break
            if gcd(o_step, M) != 1:
                o_step = 1
        o0 = 0
        # LCGs for d1 and d2
        a1, c1 = self._choose_lcg_coeffs(M)
        a2, c2 = self._choose_lcg_coeffs(M - 1 + 1)  # ensure different scan
        d1 = 1 % M if M > 0 else 0
        d2 = 2 % M if M > 0 else 0

        sigma_idx = np.zeros((B, Q_eff), dtype=int)
        tau_idx = np.zeros((B, Q_eff), dtype=int)
        tau2_idx = np.zeros((B, Q_eff), dtype=int)

        for b in range(B):
            # offset per block
            o_b = (o0 + o_step * b) % M if M > 0 else 0
            s_map = strides[b] if M > 0 else 1
            # indices
            for q in range(Q_eff):
                if wrap:
                    # cycle features across wires
                    base = (o_b + s_map * q) % M
                else:
                    # conservative: use first Q_eff wires only
                    base = (o_b + s_map * q) % M
                sigma_idx[b, q] = base
                tau_idx[b, q] = (base + d1) % M if M > 0 else 0
                tau2_idx[b, q] = (base + d2) % M if M > 0 else 0
            # update d1, d2 via LCGs
            if M > 1:
                d1 = (a1 * d1 + c1) % M
                d2 = (a2 * d2 + c2) % M

        self._sigma_idx, self._tau_idx, self._tau2_idx = sigma_idx, tau_idx, tau2_idx
        self._cache_key = key

    def _guard(self, theta: float) -> float:
        if not self.clip_angles:
            return float(theta)
        lim = float(np.pi / 2.0)
        return float(np.clip(theta, -lim, lim))

    def _apply_entangler_Eb(self, Q: int) -> None:
        # Two-layer CZ brickwork with ring closure on even-length chains.
        for q in range(0, max(Q - 1, 0), 2):
            qml.CZ(wires=[q, q + 1])
        if Q > 2:
            for q in range(1, max(Q - 1, 0), 2):
                qml.CZ(wires=[q, q + 1])
            if Q % 2 == 0:
                qml.CZ(wires=[Q - 1, 0])

    def _apply_mixer_UM(self, Q: int, block: int) -> None:
        # Two-layer CNOT brickwork; orientation alternates by block parity.
        if self.mixer_type != "brickwork":
            # default to brickwork
            pass
        if block % 2 == 0:
            for q in range(0, max(Q - 1, 0), 2):
                qml.CNOT(wires=[q, q + 1])
            for q in range(1, max(Q - 1, 0), 2):
                qml.CNOT(wires=[q, q + 1])
        else:
            for q in range(1, max(Q - 1, 0), 2):
                qml.CNOT(wires=[q, q + 1])
            for q in range(0, max(Q - 1, 0), 2):
                qml.CNOT(wires=[q, q + 1])

    # ----------------------------------- Circuit -----------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (M,), e.g., M=80.
        """
        x = np.asarray(x, dtype=float)
        M = int(x.shape[0])
        Q_total = int(self.n_qubits)
        Q_eff = Q_total if self.wrap_mode else min(Q_total, M)
        Q_eff = max(Q_eff, 1)
        B = int(np.ceil(max(self.coverage_C, 0.0) * float(M) / float(max(1, 3 * Q_eff))))
        B = max(B, 1)

        # Ensure robust scaler
        if self._p99 is None or self._p99.shape[0] != M:
            p99 = np.ones((M,), dtype=float)
        else:
            p99 = np.maximum(self._p99, self._EPS)
        x_scaled = x / p99

        # Precompute schedule
        self._ensure_schedule(M=M, Q_eff=Q_eff, B=B, wrap=self.wrap_mode)
        sigma_idx = self._sigma_idx if self._sigma_idx is not None else np.zeros((B, Q_eff), dtype=int)
        tau_idx = self._tau_idx if self._tau_idx is not None else np.zeros((B, Q_eff), dtype=int)
        tau2_idx = self._tau2_idx if self._tau2_idx is not None else np.zeros((B, Q_eff), dtype=int)

        # Palettes
        scale_palette = self.scale_palette if len(self.scale_palette) > 0 else [1.0]
        mask_palette = self.mask_palette if len(self.mask_palette) > 0 else [1.0]

        # Build circuit block-by-block
        for b in range(B):
            # H^{\otimes Q_eff}
            for q in range(Q_eff):
                qml.Hadamard(wires=q)
            # E_b (CZ diffuser)
            self._apply_entangler_Eb(Q=Q_eff)
            # H^{\otimes Q_eff}
            for q in range(Q_eff):
                qml.Hadamard(wires=q)

            # U_M^\dagger
            qml.adjoint(self._apply_mixer_UM)(Q=Q_eff, block=b)

            # tau2 uploads via RZ
            scale_b = float(scale_palette[b % len(scale_palette)])
            for q in range(Q_eff):
                j = int(tau2_idx[b, q])
                mask = float(mask_palette[(31 * b + 17 * q) % len(mask_palette)])
                theta = self.kappa * self.beta * scale_b * mask * float(x_scaled[j])
                theta = self._guard(theta)
                qml.RZ(phi=theta, wires=q)

            # U_M
            self._apply_mixer_UM(Q=Q_eff, block=b)

            # tau uploads (RZ) and sigma role rotations (RX/RY)
            for q in range(Q_eff):
                j_tau = int(tau_idx[b, q])
                j_sig = int(sigma_idx[b, q])
                mask_tau = float(mask_palette[(13 * b + 7 * q) % len(mask_palette)])
                mask_sig = float(mask_palette[(19 * b + 23 * q) % len(mask_palette)])

                theta_tau = self.kappa * self.beta * scale_b * mask_tau * float(x_scaled[j_tau])
                theta_sig = self.kappa * self.beta * scale_b * mask_sig * float(x_scaled[j_sig])
                theta_tau = self._guard(theta_tau)
                theta_sig = self._guard(theta_sig)

                qml.RZ(phi=theta_tau, wires=q)
                if ((b + q) % 2) == 0:
                    qml.RX(phi=theta_sig, wires=q)
                else:
                    qml.RY(phi=theta_sig, wires=q)
