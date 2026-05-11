import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class LinBLENDXXYYSDG2Cv3FeatureMap(BaseFeatureMap):
    """Lin-BLEND-XX+YY-SD-G2C-v3 feature map.

    Linear-only encoding with deterministic integer spreads, residue-certified
    one-sided long-range pairings (blended XX+YY in the same layer), local ZZ
    checkerboard, rationalized angles using a prime Q, and tiny deterministic
    dithers. Works for any number of qubits.

    Args:
        n_qubits (int): number of qubits
        P_new (int, optional): number of passes (depth budget). Defaults to 16.
        Q (int, optional): prime denominator for angle rationalization. Defaults to 1031.
        D_mid (int, optional): mid-range offset for YY family (mod n). Defaults to 3.
        D_far (int, optional): far-range offset for XX family (mod n). Defaults to 7.
        spread_family (str, optional): 'hadamard' or 'dct' for integer spreads. Defaults to 'hadamard'.
        S_scale (int, optional): scale for integer spread coefficients. Defaults to 4.
        alpha_single (float, optional): single-qubit encoding strength. Defaults to 1.0.
        alpha_zz (float, optional): local ZZ strength. Defaults to 1.7.
        alpha_xx (float, optional): long-range XX strength. Defaults to 1.3.
        alpha_yy (float, optional): long-range YY strength. Defaults to 1.3.
        delta (float, optional): small deterministic multiplicative dither. Defaults to 0.035.
        Q_phase (int, optional): small prime for parity-mitigation anchor RZ phases. Defaults to 103.
    """

    def __init__(
        self,
        n_qubits: int,
        P_new: int = 16,
        Q: int = 1031,
        D_mid: int = 3,
        D_far: int = 7,
        spread_family: str = "hadamard",
        S_scale: int = 4,
        alpha_single: float = 1.0,
        alpha_zz: float = 1.7,
        alpha_xx: float = 1.3,
        alpha_yy: float = 1.3,
        delta: float = 0.035,
        Q_phase: int = 103,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.P_new: int = int(P_new)
        self.Q: int = int(self._ensure_prime(max(3, int(Q))))
        self.Q_phase: int = int(self._ensure_prime(max(3, int(Q_phase))))
        self.spread_family: str = spread_family.lower() if spread_family.lower() in ("hadamard", "dct") else "hadamard"
        self.S_scale: int = int(S_scale)
        self.alpha_single: float = float(alpha_single)
        self.alpha_zz: float = float(alpha_zz)
        self.alpha_xx: float = float(alpha_xx)
        self.alpha_yy: float = float(alpha_yy)
        self.delta: float = float(delta)

        # constants
        self.M_features: int = 80
        self._roll_p: int = 11  # deterministic feature-roll seed across passes
        self._roll_l: int = 5   # deterministic feature-roll seed across layers

        # base layering: ~2n features consumed per layer
        self._L_base: int = max(1, math.ceil(self.M_features / max(1, 2 * self.n_qubits)))

        # integer spread matrix W (n x 80)
        self._W: np.ndarray = self._build_spreads(self.n_qubits, self.M_features, self.S_scale, self.spread_family)

        # pick residue parameters (r, sources) and possibly adjust D_mid/D_far by ±1 if needed
        self.D_mid: int = int(D_mid) % max(1, self.n_qubits)
        self.D_far: int = int(D_far) % max(1, self.n_qubits)
        self.r_div: int
        self.s_mid: int
        self.s_far: int
        self.D_mid_eff: int
        self.D_far_eff: int
        self.r_div, self.s_mid, self.s_far, self.D_mid_eff, self.D_far_eff = self._select_residue_plan(
            n=self.n_qubits, D_mid=self.D_mid, D_far=self.D_far
        )

    # ------------------------ helpers ------------------------
    @staticmethod
    def _is_prime(p: int) -> bool:
        if p < 2:
            return False
        if p % 2 == 0:
            return p == 2
        r = int(math.sqrt(p))
        for q in range(3, r + 1, 2):
            if p % q == 0:
                return False
        return True

    @classmethod
    def _ensure_prime(cls, p: int) -> int:
        x = max(2, p)
        while not cls._is_prime(x):
            x += 1
        return x

    @staticmethod
    def _hadamard(order: int) -> np.ndarray:
        m = 1
        while m < order:
            m *= 2
        H = np.array([[1]], dtype=int)
        while H.shape[0] < m:
            H = np.block([[H, H], [H, -H]])
        if m != order:
            H = H[:order, :order]
        return H

    @classmethod
    def _build_spreads(cls, n: int, m_feats: int, scale: int, family: str) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, m_feats), dtype=int)
        if family == "dct":
            W = np.zeros((n, m_feats), dtype=int)
            N = float(m_feats)
            for w in range(n):
                k = w + 1
                vals = np.cos(np.pi / N * (np.arange(m_feats) + 0.5) * k)
                W[w, :] = np.rint(scale * vals).astype(int)
        else:
            size = 1
            while size < max(n, m_feats):
                size *= 2
            H = cls._hadamard(size)
            W = H[:n, :m_feats].astype(int) * int(max(1, scale))
        for w in range(n):
            if not np.any(W[w] != 0):
                W[w, (w % m_feats)] = max(1, scale)
        return W

    @staticmethod
    def _divisors(m: int) -> List[int]:
        if m <= 0:
            return []
        small, large = [], []
        r = int(math.sqrt(m))
        for d in range(1, r + 1):
            if m % d == 0:
                small.append(d)
                if d * d != m:
                    large.append(m // d)
        return small + large[::-1]

    def _select_residue_plan(self, n: int, D_mid: int, D_far: int) -> Tuple[int, int, int, int, int]:
        if n <= 1:
            return 1, 0, 0, 0, 0
        # search an r>1 dividing n with D_mid % r != 0 and D_far % r != 0
        divisors = [d for d in self._divisors(n) if d > 1]
        Dm, Df = D_mid % n, D_far % n
        for d_adj_mid in (0, -1, 1):
            for d_adj_far in (0, -1, 1):
                Dm_cand = (Dm + d_adj_mid) % n
                Df_cand = (Df + d_adj_far) % n
                for r in sorted(divisors):
                    if (Dm_cand % r) != 0 and (Df_cand % r) != 0:
                        # choose residues s_mid=0, s_far=1 mod r deterministically
                        s_mid = 0
                        s_far = 1 % r
                        return r, s_mid, s_far, Dm_cand, Df_cand
        # fallback: use r=2 if possible else r=1, keep original D
        r = 2 if (n % 2 == 0) else 1
        s_mid, s_far = 0, (0 if r == 1 else 1)
        return r, s_mid, s_far, Dm, Df

    @staticmethod
    def _sources_from_residue(n: int, r: int, s: int) -> List[int]:
        if n <= 0:
            return []
        if r <= 1:
            return list(range(n))
        s_mod = s % r
        return [q for q in range(n) if (q % r) == s_mod]

    @staticmethod
    def _pairings_local(n: int, offset: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if n < 2:
            return pairs
        start = offset % 2
        last = n - 1 if (n % 2 == 1) else n
        for i in range(start, last, 2):
            j = (i + 1) % n
            pairs.append((i, j))
        return pairs

    # ------------------------ circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n == 0:
            return

        # sanitize input to length 80
        x = np.asarray(x if x is not None else np.zeros((self.M_features,), dtype=float)).reshape(-1)
        if x.size < self.M_features:
            x = np.pad(x, (0, self.M_features - x.size), mode="constant")
        elif x.size > self.M_features:
            x = x[: self.M_features]
        x = x.astype(float)

        wires = list(range(n))
        two_pi_over_Q = 2.0 * np.pi / float(self.Q)

        # blended long-range offsets and residues
        r = self.r_div
        Dm = self.D_mid_eff % n if n > 0 else 0
        Df = self.D_far_eff % n if n > 0 else 0
        S_mid = self._sources_from_residue(n=n, r=r, s=self.s_mid)
        S_far = self._sources_from_residue(n=n, r=r, s=self.s_far)

        for p in range(self.P_new):
            # deterministic anchor phase (parity mitigation, non data-dependent)
            phi_p = 2.0 * np.pi * ((p % self.Q_phase) / float(self.Q_phase))

            for l in range(self._L_base):
                # deterministic feature rolling to diversify projections
                r_shift = int((p * self._roll_p + l * self._roll_l) % self.M_features)
                x_roll = np.roll(x, -r_shift) if r_shift != 0 else x

                # per-wire linear projections s_w from integer spreads
                s_w = np.zeros(n, dtype=float)
                for w in range(n):
                    s_w[w] = float(np.dot(self._W[w], x_roll))

                # helper for rationalized angles: angle = (2π/Q) * round(Q * alpha * val)
                def angle_q(alpha: float, val: float) -> float:
                    return two_pi_over_Q * float(np.rint(self.Q * alpha * val))

                # single-qubit: RX from s_w, RZ from a cyclicly shifted channel
                for w in wires:
                    val_x = s_w[w]
                    val_z = s_w[(w + (n // 2)) % n] if n > 1 else s_w[w]
                    qml.RX(phi=angle_q(self.alpha_single, val_x), wires=w)
                    qml.RZ(phi=angle_q(self.alpha_single, val_z), wires=w)

                # local ZZ on checkerboard (≤1 per node)
                local_pairs = self._pairings_local(n=n, offset=(l % 2))
                for e_idx, (i, j) in enumerate(local_pairs):
                    sgn = 1.0 if ((e_idx + p + 3 * l) % 2 == 0) else -1.0
                    dither = 1.0 + self.delta * sgn
                    val = 0.5 * (s_w[i] + s_w[j])
                    qml.IsingZZ(phi=angle_q(self.alpha_zz * dither, val), wires=[i, j])

                # parity-mitigation anchor phase (constant RZ)
                qml.RZ(phi=phi_p, wires=wires[0])

                # blended long-range YY (mid) then XX (far); each is a matching via residue sourcing
                # YY (mid): sum-based encoder
                for e_idx, q in enumerate(S_mid):
                    i, j = q, (q + Dm) % n
                    if i == j:
                        continue
                    sgn = 1.0 if ((e_idx + p + l) % 2 == 0) else -1.0
                    dither = 1.0 + self.delta * sgn
                    val = 0.5 * (s_w[i] + s_w[j])
                    qml.IsingYY(phi=angle_q(self.alpha_yy * dither, val), wires=[i, j])

                # XX (far): difference-based encoder
                for e_idx, q in enumerate(S_far):
                    i, j = q, (q + Df) % n
                    if i == j:
                        continue
                    sgn = 1.0 if ((e_idx + 2 * p + l) % 2 == 0) else -1.0
                    dither = 1.0 + self.delta * sgn
                    val = 0.5 * (s_w[i] - s_w[j])
                    qml.IsingXX(phi=angle_q(self.alpha_xx * dither, val), wires=[i, j])
