import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Sequence, Tuple


class HPMT_v10_OrderLCG_Depth2_GuardedScale_PermStride_BalancedValidate(BaseFeatureMap):
    """HPMT-v10-OrderLCG-Depth2-GuardedScale-PermStride-BalancedValidate feature map.

    Deterministic, depth-2 per block with balanced feature placement, guarded linear
    angle scaling, and permutation+stride scheduling. Works for any number of qubits.

    Notes:
    - Normalization/statistics can be provided via configure_from_training(...) for
      percentile-based per-feature scaling. If not provided, safe defaults are used.
    - No measurements are performed; this only builds the unitary feature map circuit.
    """

    # Small numeric constant for safety
    _EPS: float = 1e-8

    def __init__(
        self,
        n_qubits: int,
        coverage_C: float = 2.0,
        kappa: float = float(np.pi / 2.0),
        s_palette: Optional[Sequence[float]] = None,
        b_default: float = 0.4,
        percentile_p: float = 99.0,
        clip_angles: bool = True,
        mixer_type: str = "brickwork",
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits.
            coverage_C (float, optional): coverage multiplier C to determine number of blocks B.
                Default is 2.0. B = ceil(C * F / (3Q)), F = number of features.
            kappa (float, optional): global scale coefficient for angles. Default pi/2.
            s_palette (Sequence[float] or None, optional): per-block scale palette S; cycles over blocks.
                Default is [1.0, 1/√2, 0.5].
            b_default (float, optional): default per-feature scale upper bound. Default 0.4.
            percentile_p (float, optional): recommended percentile used when users supply training stats.
                Default 99.0.
            clip_angles (bool, optional): deterministically clip |theta|<=pi/2 at runtime as a guard.
                Default True.
            mixer_type (str, optional): mixer choice ('brickwork' supported). Default 'brickwork'.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.coverage_C: float = float(coverage_C)
        self.kappa: float = float(kappa)
        self.s_palette: List[float] = (
            list(s_palette) if s_palette is not None else [1.0, float(1.0 / np.sqrt(2.0)), 0.5]
        )
        self.b_default: float = float(b_default)
        self.percentile_p: float = float(percentile_p)
        self.clip_angles: bool = bool(clip_angles)
        self.mixer_type: str = str(mixer_type)

        # runtime-configurable statistics (set via configure_from_training). If None, safe defaults are used.
        self._mu: Optional[np.ndarray] = None          # shape (F,)
        self._sigma: Optional[np.ndarray] = None       # shape (F,)
        self._b_per_feature: Optional[np.ndarray] = None  # shape (F,)

        # cached schedule for a given (F, Q, B)
        self._cached_FQB: Optional[Tuple[int, int, int]] = None
        self._sigma_assign: Optional[np.ndarray] = None  # shape (B, Q)
        self._tau_assign: Optional[np.ndarray] = None    # shape (B, Q)
        self._tau2_assign: Optional[np.ndarray] = None   # shape (B, Q)

    # ------------------------------- Public helpers -------------------------------
    def configure_from_training(
        self,
        mu: Optional[np.ndarray] = None,
        sigma: Optional[np.ndarray] = None,
        R_percentile: Optional[np.ndarray] = None,
        kappa: Optional[float] = None,
        s_palette: Optional[Sequence[float]] = None,
        b_default: Optional[float] = None,
    ) -> None:
        """Configure normalization and per-feature scale from training statistics.

        Args:
            mu (np.ndarray or None): per-feature mean, shape (F,).
            sigma (np.ndarray or None): per-feature stddev, shape (F,). Will be clipped to >= EPS.
            R_percentile (np.ndarray or None): per-feature percentile of |z-scored| values, shape (F,).
                If provided, b_j = min(b_default, (pi/2)/(kappa * s_max * max(R_j, EPS))).
            kappa (float or None): override global kappa if provided.
            s_palette (Sequence[float] or None): override block palette if provided.
            b_default (float or None): override default b if provided.
        """
        if kappa is not None:
            self.kappa = float(kappa)
        if s_palette is not None:
            self.s_palette = list(s_palette)
        if b_default is not None:
            self.b_default = float(b_default)

        # store mu/sigma if provided
        if mu is not None:
            self._mu = np.asarray(mu, dtype=float)
        if sigma is not None:
            s = np.asarray(sigma, dtype=float)
            s = np.maximum(s, self._EPS)
            self._sigma = s

        # compute b_per_feature from R_percentile when available
        if R_percentile is not None:
            R = np.asarray(R_percentile, dtype=float)
            s_max = max(abs(float(s)) for s in (self.s_palette if len(self.s_palette) > 0 else [1.0]))
            denom = np.maximum(R, self._EPS) * max(self.kappa, self._EPS) * max(s_max, self._EPS)
            b_from_R = (np.pi / 2.0) / denom
            b = np.minimum(self.b_default, b_from_R)
            self._b_per_feature = b.astype(float)

        # invalidate schedule cache if feature count changed
        self._invalidate_schedule_cache()

    # ------------------------------- Internal utils -------------------------------
    def _invalidate_schedule_cache(self) -> None:
        self._cached_FQB = None
        self._sigma_assign = None
        self._tau_assign = None
        self._tau2_assign = None

    def _ensure_stats_shapes(self, F: int) -> None:
        # If training stats absent, use safe defaults: mu=0, sigma=1, b=b_default
        if self._mu is None or self._mu.shape[0] != F:
            self._mu = np.zeros((F,), dtype=float)
        if self._sigma is None or self._sigma.shape[0] != F:
            self._sigma = np.ones((F,), dtype=float)
        else:
            self._sigma = np.maximum(self._sigma, self._EPS)
        if self._b_per_feature is None or self._b_per_feature.shape[0] != F:
            self._b_per_feature = np.full((F,), float(self.b_default), dtype=float)

    def _compute_blocks(self, F: int, Q: int) -> int:
        B = int(np.ceil(max(self.coverage_C, 0.0) * float(F) / float(max(1, 3 * Q))))
        return max(B, 1)

    @staticmethod
    def _coprime_stride(n: int, start: int = 7) -> int:
        # find a small odd stride coprime with n
        s = max(1, start)
        if s % 2 == 0:
            s += 1
        from math import gcd
        while gcd(s, n) != 1:
            s += 2
        return s

    @staticmethod
    def _lcg_permutation(F: int, a: int = 37, c: int = 17) -> np.ndarray:
        # produce a deterministic permutation using LCG traversal
        from math import gcd
        a = int(a)
        if F <= 0:
            return np.array([], dtype=int)
        if gcd(a, F) != 1:
            # find next odd a coprime with F
            a = a + 1 if a % 2 == 0 else a + 2
            while gcd(a, F) != 1:
                a += 2
        seq = [(a * i + c) % F for i in range(F)]
        # ensure it's a permutation (unique). If not, fallback to range(F)
        if len(set(seq)) != F:
            return np.arange(F, dtype=int)
        return np.array(seq, dtype=int)

    def _build_balanced_assignment(self, F: int, Q: int, B: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Balanced assignment via repeated permutation with stride to fill slots.
        total_slots = 3 * Q * B
        if total_slots <= 0:
            return (
                np.zeros((B, Q), dtype=int),
                np.zeros((B, Q), dtype=int),
                np.zeros((B, Q), dtype=int),
            )
        base_perm = self._lcg_permutation(F, a=37, c=17)
        base_count = total_slots // F
        remainder = total_slots % F
        # Build target list with exact counts: base_count or base_count+1
        T: List[int] = []
        for _ in range(base_count):
            T.extend(base_perm.tolist())
        if remainder > 0:
            T.extend(base_perm[:remainder].tolist())
        T = np.asarray(T, dtype=int)

        # stride-based reindexing into T to spread features
        stride = self._coprime_stride(len(T), start=7)
        # prime-based role/block offsets for determinism
        prime_role = 13
        prime_block = 29

        sigma_assign = np.zeros((B, Q), dtype=int)
        tau_assign = np.zeros((B, Q), dtype=int)
        tau2_assign = np.zeros((B, Q), dtype=int)

        # linear slot index: s = b*3Q + role*Q + q
        for b in range(B):
            for role in range(3):
                offset = (role * prime_role + b * prime_block) % len(T)
                for q in range(Q):
                    s = b * (3 * Q) + role * Q + q
                    idx_in_T = (s * stride + offset) % len(T)
                    feat = int(T[idx_in_T])
                    if role == 0:
                        sigma_assign[b, q] = feat
                    elif role == 1:
                        tau_assign[b, q] = feat
                    else:
                        tau2_assign[b, q] = feat
        return sigma_assign, tau_assign, tau2_assign

    def _ensure_schedule(self, F: int, Q: int) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        B = self._compute_blocks(F, Q)
        if self._cached_FQB != (F, Q, B):
            sig, tau, tau2 = self._build_balanced_assignment(F, Q, B)
            self._sigma_assign, self._tau_assign, self._tau2_assign = sig, tau, tau2
            self._cached_FQB = (F, Q, B)
        assert self._sigma_assign is not None and self._tau_assign is not None and self._tau2_assign is not None
        return B, self._sigma_assign, self._tau_assign, self._tau2_assign

    def _guard_angle(self, theta: float) -> float:
        if not self.clip_angles:
            return float(theta)
        limit = float(np.pi / 2.0)
        return float(np.clip(theta, -limit, limit))

    def _apply_entangler_Eb(self, b: int, Q: int) -> None:
        # Two-layer CZ brickwork ring for entanglement, depth-2
        # layer 0: (0,1), (2,3), ...  | layer 1: (1,2), (3,4), ..., (Q-1,0)
        for q in range(0, Q - 1, 2):
            qml.CZ(wires=[q, q + 1])
        if Q > 2:
            for q in range(1, Q - 1, 2):
                qml.CZ(wires=[q, q + 1])
            # close the ring for odd start
            if Q % 2 == 0:
                qml.CZ(wires=[Q - 1, 0])

    def _apply_mixer_UM(self, b: int, Q: int) -> None:
        # Two-layer CNOT brickwork. Self-inverse, so U_M == U_M^†.
        # Alternate control direction by block parity for diversity.
        if self.mixer_type != "brickwork":
            # fallback to brickwork
            pass
        if b % 2 == 0:
            # layer A: even -> odd
            for q in range(0, Q - 1, 2):
                qml.CNOT(wires=[q, q + 1])
            # layer B: odd -> next
            for q in range(1, Q - 1, 2):
                qml.CNOT(wires=[q, q + 1])
            if Q % 2 == 1 and Q > 1:
                qml.CNOT(wires=[Q - 1, 0])
        else:
            # layer A: odd -> next
            for q in range(1, Q - 1, 2):
                qml.CNOT(wires=[q, q + 1])
            if Q % 2 == 1 and Q > 1:
                qml.CNOT(wires=[Q - 1, 0])
            # layer B: even -> odd
            for q in range(0, Q - 1, 2):
                qml.CNOT(wires=[q, q + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data, PCA-compressed to 80 features in [0,1].

        Args:
            x (np.ndarray): input data shape is (F,), usually F=80.
        """
        # Prepare shapes and schedules
        x = np.asarray(x, dtype=float)
        F = int(x.shape[0])
        Q = int(self.n_qubits)
        B, sigma_assign, tau_assign, tau2_assign = self._ensure_schedule(F, Q)

        # Ensure normalization/scaling vectors exist
        self._ensure_stats_shapes(F)
        mu = self._mu if self._mu is not None else np.zeros((F,), dtype=float)
        sigma = self._sigma if self._sigma is not None else np.ones((F,), dtype=float)
        b_feat = self._b_per_feature if self._b_per_feature is not None else np.full((F,), self.b_default, dtype=float)

        # Normalize
        x_norm = (x - mu) / np.maximum(sigma, self._EPS)

        # Precompute s_b per block
        palette = self.s_palette if len(self.s_palette) > 0 else [1.0]
        s_vals = [float(palette[b % len(palette)]) for b in range(B)]
        s_max = max(abs(sb) for sb in s_vals) if len(s_vals) > 0 else 1.0

        # Build circuit per block as in the formula (Depth-2 style per block)
        for b in range(B):
            # H^{\otimes Q}
            for q in range(Q):
                qml.Hadamard(wires=q)

            # E_b CZ pattern
            self._apply_entangler_Eb(b=b, Q=Q)

            # H^{\otimes Q}
            for q in range(Q):
                qml.Hadamard(wires=q)

            # U_M^† (== U_M for brickwork CNOT)
            self._apply_mixer_UM(b=b, Q=Q)

            # RZ with tau2 assignment
            sb = s_vals[b]
            for q in range(Q):
                j_tau2 = int(tau2_assign[b, q])
                theta_tau2 = self.kappa * sb * float(b_feat[j_tau2]) * float(x_norm[j_tau2])
                theta_tau2 = self._guard_angle(theta_tau2)
                qml.RZ(phi=theta_tau2, wires=q)

            # U_M
            self._apply_mixer_UM(b=b, Q=Q)

            # Per-qubit: RZ(tau) then A_{b,q}(sigma) with checkerboard RX/RY
            for q in range(Q):
                j_tau = int(tau_assign[b, q])
                j_sig = int(sigma_assign[b, q])

                theta_tau = self.kappa * sb * float(b_feat[j_tau]) * float(x_norm[j_tau])
                theta_sig = self.kappa * sb * float(b_feat[j_sig]) * float(x_norm[j_sig])
                theta_tau = self._guard_angle(theta_tau)
                theta_sig = self._guard_angle(theta_sig)

                qml.RZ(phi=theta_tau, wires=q)
                # Checkerboard plane selection
                if ((b + q) % 2) == 0:
                    qml.RX(phi=theta_sig, wires=q)
                else:
                    qml.RY(phi=theta_sig, wires=q)
