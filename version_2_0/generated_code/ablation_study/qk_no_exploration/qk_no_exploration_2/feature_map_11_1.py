import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import pennylane as qml


class TriAxisEPEv12CalPyrGap(BaseFeatureMap):
    """TriAxis‑EPE v12‑CalPyr‑Gap feature map.

    Multi-resolution tri-axis single-qubit encodings with echoed palindromic ZZ
    entanglers scheduled by Cayley-style (round-robin) perfect matchings.

    Design goals:
    - Q-portable: works for any n_qubits.
    - Deterministic time-multiplex schedule covering all 80 PCA features.
    - Echoed palindrome per sublayer to reduce commutator accumulation.
    - Analytic prior for echo strength alpha_t from overlap-based commutator proxy.

    Args:
        n_qubits (int): number of qubits.
        reps (int, optional): number of epochs to repeat the T_epoch schedule. Defaults to 2.
        wrap_shift (int, optional): time-multiplex shift in feature-to-sublayer map. Defaults to 3.
        gap_stride (int, optional): stride for cycling through perfect matchings. Defaults to 3.
        gap_offset (int, optional): offset for matching index cycle. Defaults to 1.
        base_single_scale (float, optional): global scale for single-qubit angles. Defaults to 0.9.
        theta_zz_scale (float, optional): global scale for ZZ angles (Theta_ZZ). Defaults to 0.7.
        axis_scales (Tuple[float, float, float], optional): per-axis multipliers (X,Y,Z). Defaults to (1.1, 0.9, 0.7).
        beta (float, optional): frequency exponent for axis frequencies. Defaults to 1.0.
        lambda_shrink (float, optional): shrinkage weight for sigma_shrunk. Defaults to 0.2.
        c_epsilon (float, optional): lower bound factor for denominators via epsilon = c * RMS_global. Defaults to 0.25.
        pyramid_levels (int, optional): number of pyramid levels. Defaults to 3.
        pyramid_decay (float, optional): geometric decay per level. Defaults to 0.5.
        mask_seed (int, optional): seed for deterministic sign masks. Defaults to 7.
        alpha_gamma0 (float, optional): alpha prior numerator gamma0. Defaults to 0.8.
        alpha_kappa (float, optional): alpha prior kappa. Defaults to 5.0.
        alpha_min (float, optional): minimum alpha per sublayer. Defaults to 0.2.
        alpha_max (float, optional): maximum alpha per sublayer. Defaults to 0.95.
        clip_angle (float, optional): absolute angle clip bound. Defaults to np.pi.
    """

    def __init__(
        self,
        n_qubits: int,
        reps: int = 2,
        wrap_shift: int = 3,
        gap_stride: int = 3,
        gap_offset: int = 1,
        base_single_scale: float = 0.9,
        theta_zz_scale: float = 0.7,
        axis_scales: Tuple[float, float, float] = (1.1, 0.9, 0.7),
        beta: float = 1.0,
        lambda_shrink: float = 0.2,
        c_epsilon: float = 0.25,
        pyramid_levels: int = 3,
        pyramid_decay: float = 0.5,
        mask_seed: int = 7,
        alpha_gamma0: float = 0.8,
        alpha_kappa: float = 5.0,
        alpha_min: float = 0.2,
        alpha_max: float = 0.95,
        clip_angle: float = np.pi,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.reps: int = max(1, int(reps))
        self.wrap_shift: int = int(wrap_shift)
        self.gap_stride: int = max(1, int(gap_stride))
        self.gap_offset: int = int(gap_offset)

        self.base_single_scale: float = float(base_single_scale)
        self.theta_zz_scale: float = float(theta_zz_scale)
        self.axis_scales: Tuple[float, float, float] = tuple(axis_scales)
        self.beta: float = float(beta)

        self.lambda_shrink: float = float(lambda_shrink)
        self.c_epsilon: float = float(c_epsilon)
        self.pyramid_levels: int = max(1, int(pyramid_levels))
        self.pyramid_decay: float = float(pyramid_decay)
        self.mask_seed: int = int(mask_seed)

        self.alpha_gamma0: float = float(alpha_gamma0)
        self.alpha_kappa: float = float(alpha_kappa)
        self.alpha_min: float = float(alpha_min)
        self.alpha_max: float = float(alpha_max)
        self.clip_angle: float = float(clip_angle)

        # Deterministic rational approximations for axis frequencies (irrational surrogates)
        # sqrt(2) ≈ 239/169, phi ≈ 987/610, sqrt(3) ≈ 577/333
        self.freq_axis: Tuple[float, float, float] = (
            239.0 / 169.0,  # X-axis
            987.0 / 610.0,  # Y-axis
            577.0 / 333.0,  # Z-axis
        )

    # ---------------------- Internal utilities ----------------------
    def _round_robin_matchings(self, Q: int) -> List[List[Tuple[int, int]]]:
        """Generate a 1-factorization (round-robin) list of perfect matchings for Q nodes.
        Works for any Q >= 2. For odd Q, a dummy node is added and pairs containing it are dropped.
        """
        if Q < 2:
            return []
        dummy = -1
        odd = (Q % 2 == 1)
        nodes = list(range(Q))
        if odd:
            nodes.append(dummy)
        N = len(nodes)
        rounds = N - 1
        matchings: List[List[Tuple[int, int]]] = []
        arr = nodes[:]
        for _ in range(rounds):
            pairs: List[Tuple[int, int]] = []
            for i in range(N // 2):
                a = arr[i]
                b = arr[N - 1 - i]
                if a != dummy and b != dummy:
                    pairs.append((a, b))
            matchings.append(pairs)
            # rotate everything except the first element
            arr = [arr[0]] + [arr[-1]] + arr[1:-1]
        return matchings

    def _mask_sign(self, axis_id: int, t: int, q: int) -> float:
        """Deterministic ±1 mask from simple integer hashing."""
        # use a large odd constant for mixing
        key = (self.mask_seed * 1315423911) ^ (axis_id * 97531 + (t + 1) * 104729 + (q + 7) * 31337)
        return 1.0 if ((key & 1) == 0) else -1.0

    def _standardize_stats(self, x: np.ndarray) -> Tuple[float, float]:
        """Compute per-sample robust scale denominators.
        Returns (p99_eff, epsilon), where epsilon is the minimum allowed denominator.
        """
        # center is 0.5 because inputs are normalized to [0,1]
        center = 0.5
        dx = x - center
        rms_global = float(np.sqrt(np.mean(dx * dx)) + 1e-12)
        p99 = float(np.percentile(x, 99))
        winsor_p99 = float(np.percentile(x, 99))  # equal for single-sample; placeholder for reproducibility
        gamma = 0.2  # fixed small shrinkage toward the winsorized statistic
        p99_eff = (1.0 - gamma) * p99 + gamma * winsor_p99
        epsilon = max(self.c_epsilon * rms_global, 1e-6)
        return p99_eff, epsilon

    def _build_feature_schedule(self, n_feat: int, Q: int, T_epoch: int) -> List[List[Optional[int]]]:
        """Build mapping of features to (t,q) using deterministic wrap-shift schedule.
        Returns a list of length T_epoch; each entry is a list of length Q with feature indices or None.
        """
        schedule: List[List[Optional[int]]] = [[None for _ in range(Q)] for _ in range(T_epoch)]
        for i in range(n_feat):
            q = i % Q
            c = i // Q
            t = (c + self.wrap_shift * q) % T_epoch
            schedule[t][q] = i
        return schedule

    def _angles_single_block(
        self,
        x: np.ndarray,
        schedule_row: List[Optional[int]],
        p99_eff: float,
        epsilon: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute single-qubit angles for one sublayer and return per-qubit s_sums as well.
        Returns (theta_x, theta_y, theta_z, s_sums).
        """
        Q = self.n_qubits
        center = 0.5
        denom = max(p99_eff, epsilon)
        # pyramid weights
        w_levels = [self.pyramid_decay ** l for l in range(self.pyramid_levels)]
        # frequency-scaled axis multipliers
        freqX, freqY, freqZ = self.freq_axis
        axX, axY, axZ = self.axis_scales
        fX = (freqX ** self.beta) * axX * self.base_single_scale
        fY = (freqY ** self.beta) * axY * self.base_single_scale
        fZ = (freqZ ** self.beta) * axZ * self.base_single_scale

        s_sums = np.zeros(Q, dtype=float)
        theta_x = np.zeros(Q, dtype=float)
        theta_y = np.zeros(Q, dtype=float)
        theta_z = np.zeros(Q, dtype=float)

        for q in range(Q):
            idx = schedule_row[q]
            if idx is None:
                s_val = 0.0
            else:
                # multi-resolution contribution
                base = (x[idx] - center) / denom
                s_val = 0.0
                for l, wl in enumerate(w_levels):
                    s_val += wl * base
            s_sums[q] = s_val
            # signed tri-axis angles
            sx = self._mask_sign(axis_id=0, t=0, q=q) * fX * s_val
            sy = self._mask_sign(axis_id=1, t=0, q=q) * fY * s_val
            sz = self._mask_sign(axis_id=2, t=0, q=q) * fZ * s_val
            # clip
            theta_x[q] = float(np.clip(sx, -self.clip_angle, self.clip_angle))
            theta_y[q] = float(np.clip(sy, -self.clip_angle, self.clip_angle))
            theta_z[q] = float(np.clip(sz, -self.clip_angle, self.clip_angle))

        return theta_x, theta_y, theta_z, s_sums

    def _alpha_prior(self, M_t: List[Tuple[int, int]], M_prev: Optional[List[Tuple[int, int]]], T_eff: int) -> float:
        """Compute analytic prior for echo strength alpha_t using an overlap-based commutator proxy."""
        if not M_prev:
            c_proxy = 0.0
        else:
            used_t = set([a for p in M_t for a in p])
            used_prev = set([a for p in M_prev for a in p])
            overlap = len(used_t.intersection(used_prev))
            c_proxy = overlap / max(1, self.n_qubits)
        alpha_prior = self.alpha_gamma0 / (1.0 + self.alpha_kappa * c_proxy * max(1, T_eff))
        alpha_prior = float(np.clip(alpha_prior, self.alpha_min, self.alpha_max))
        return alpha_prior

    # ---------------------- Quantum feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        n_feat = int(x.shape[0])
        T_epoch = int(np.ceil(n_feat / max(1, Q)))

        # Build deterministic feature schedule and perfect matchings
        schedule = self._build_feature_schedule(n_feat=n_feat, Q=Q, T_epoch=T_epoch)
        matchings = self._round_robin_matchings(Q)
        nM = max(1, len(matchings))
        T_total = T_epoch * self.reps
        T_eff = min(T_epoch, nM)

        # Per-sample standardization stats
        p99_eff, epsilon = self._standardize_stats(x)

        # Iterate through sublayers with deterministic matching selection
        prev_matching: Optional[List[Tuple[int, int]]] = None
        for rep in range(self.reps):
            for t_base in range(T_epoch):
                t = rep * T_epoch + t_base
                # single-qubit angles and s_sums for current schedule row
                theta_x, theta_y, theta_z, s_sums = self._angles_single_block(x=x, schedule_row=schedule[t_base], p99_eff=p99_eff, epsilon=epsilon)

                # Choose matching for this sublayer
                m_idx = (t * self.gap_stride + self.gap_offset) % nM
                M_t = matchings[m_idx]

                # Alpha prior for echo strength
                alpha_t = self._alpha_prior(M_t=M_t, M_prev=prev_matching, T_eff=T_eff)

                # sigma_shrunk for ZZ angles
                rms_s = float(np.sqrt(np.mean(s_sums * s_sums)) + 1e-12)
                sigma_shrunk = (1.0 - self.lambda_shrink) * rms_s + self.lambda_shrink * 0.5  # reference RMS ~ 0.5
                sigma_shrunk = max(sigma_shrunk, 1e-6)

                # 1) Forward single-qubit tri-axis block
                for q in range(Q):
                    qml.RX(phi=theta_x[q], wires=q)
                    qml.RY(phi=theta_y[q], wires=q)
                    qml.RZ(phi=theta_z[q], wires=q)

                # Helper: compute ZZ base angle for a pair from s_sums
                def zz_base(q: int, r: int) -> float:
                    angle = self.theta_zz_scale * (s_sums[q] + s_sums[r]) / sigma_shrunk
                    return float(np.clip(angle, -self.clip_angle, self.clip_angle))

                # 2) First entangler half with echo scaling
                for (q, r) in M_t:
                    phi_half = 0.5 * alpha_t * zz_base(q, r)
                    if abs(phi_half) > 1e-12:
                        qml.IsingZZ(phi=phi_half, wires=[q, r])

                # 3) Adjoint of single-qubit block (explicit inverse)
                for q in range(Q):
                    qml.RZ(phi=-theta_z[q], wires=q)
                    qml.RY(phi=-theta_y[q], wires=q)
                    qml.RX(phi=-theta_x[q], wires=q)

                # 4) Second entangler half with same scaling
                for (q, r) in M_t:
                    phi_half = 0.5 * alpha_t * zz_base(q, r)
                    if abs(phi_half) > 1e-12:
                        qml.IsingZZ(phi=phi_half, wires=[q, r])

                prev_matching = M_t

