import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class LinALTXXYYSDCovV3FeatureMap(BaseFeatureMap):
    """Lin-ALT-XX|YY-SD-Cov-v3 feature map.

    Deterministic, depth-bounded, linear-only embedding with alternating XX/YY
    long-range entanglers, local ZZ steps, integer spread vectors, and
    parity-mitigation phases. Works for any number of qubits.

    Args:
        n_qubits (int): number of qubits
        P_new (int, optional): number of passes (coverage budget). Defaults to 16.
        spread_family (str, optional): 'hadamard' or 'dct' integer spread family. Defaults to 'hadamard'.
        S_scale (int, optional): integer scale for spread coefficients. Defaults to 4.
        Q_f (float, optional): rationalization denominator used in angle synthesis. Defaults to 1.0e4.
        delta (float, optional): small deterministic dither amplitude. Defaults to 0.03.
        start_parity (str, optional): 'XX' or 'YY' to start alternation. Defaults to 'XX'.
        Q_phase (int, optional): small prime for parity-mitigation RZ phases. Defaults to 103.
        beta_rx (float, optional): encoding strength for RX pre-rotations. Defaults to 1.0.
        beta_zz (float, optional): encoding strength for ZZ local couplings. Defaults to 1.8.
        beta_xy (float, optional): encoding strength for long-range XX/YY couplings. Defaults to 1.35.
    """

    def __init__(
        self,
        n_qubits: int,
        P_new: int = 16,
        spread_family: str = "hadamard",
        S_scale: int = 4,
        Q_f: float = 1.0e4,
        delta: float = 0.03,
        start_parity: str = "XX",
        Q_phase: int = 103,
        beta_rx: float = 1.0,
        beta_zz: float = 1.8,
        beta_xy: float = 1.35,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.P_new: int = int(P_new)
        self.spread_family: str = spread_family.lower()
        if self.spread_family not in ("hadamard", "dct"):
            self.spread_family = "hadamard"
        self.S_scale: int = int(S_scale)
        self.Q_f: float = float(Q_f)
        self.delta: float = float(delta)
        self.start_parity: str = "XX" if str(start_parity).upper() != "YY" else "YY"
        self.Q_phase: int = int(Q_phase)
        # Encoding strengths (dimensionless multipliers applied after 2π/Q_f)
        self.beta_rx: float = float(beta_rx)
        self.beta_zz: float = float(beta_zz)
        self.beta_xy: float = float(beta_xy)

        # constants
        self.M_features: int = 80  # PCA feature dimension
        # stride parameters for rolling spreads across passes/layers (coprime to 80)
        self._roll_p: int = 13
        self._roll_l: int = 7

        # base layering: each layer consumes ~2*n features
        self._L_base: int = max(1, math.ceil(self.M_features / max(1, 2 * self.n_qubits)))

        # precompute integer spread matrix (n_qubits x 80)
        self._W: np.ndarray = self._build_spreads(self.n_qubits, self.M_features, self.S_scale, self.spread_family)

        # precompute deterministic long-range shift schedule
        self._shift_schedule: List[int] = self._build_shift_schedule(self.n_qubits, self.P_new)

    # ------------------------ helpers ------------------------
    @staticmethod
    def _hadamard(order: int) -> np.ndarray:
        """Construct Sylvester-type Hadamard matrix of size power-of-two >= order.
        Returns exactly size 'order' by slicing a larger power-of-two matrix.
        Values are in {-1, +1}.
        """
        m = 1
        while m < order:
            m *= 2
        H = np.array([[1]], dtype=int)
        while H.shape[0] < m:
            H = np.block([[H, H], [H, -H]])
        if m != order:
            # slice to requested order for columns/rows as needed by caller
            H = H[:order, :order]
        return H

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
    def _next_prime(cls, k: int) -> int:
        p = max(3, k + 1)
        while not cls._is_prime(p):
            p += 1
        return p

    @staticmethod
    def _primitive_root(p: int) -> int:
        assert p > 2 and LinALTXXYYSDCovV3FeatureMap._is_prime(p)
        phi = p - 1
        # factorization of phi (p is small here; naive ok)
        factors = set()
        x = phi
        d = 2
        while d * d <= x:
            while x % d == 0:
                factors.add(d)
                x //= d
            d += 1
        if x > 1:
            factors.add(x)
        for g in range(2, p):
            ok = True
            for f in factors:
                if pow(g, phi // f, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2

    @classmethod
    def _build_spreads(cls, n: int, m_feats: int, scale: int, family: str) -> np.ndarray:
        # integer spread matrix W (n x m_feats)
        if family == "dct":
            # DCT-II integer-rounded rows
            W = np.zeros((n, m_feats), dtype=int)
            N = float(m_feats)
            for w in range(n):
                # frequency index k=w+1 to avoid trivial DC row for most rows
                k = w + 1
                vals = np.cos(np.pi / N * (np.arange(m_feats) + 0.5) * k)
                W[w, :] = np.rint(scale * vals).astype(int)
        else:
            # hadamard-derived: build H of size >= max(n, m_feats)
            size = 1
            while size < max(n, m_feats):
                size *= 2
            H = cls._hadamard(size)
            # take first n rows and first m_feats cols
            W = H[:n, :m_feats].astype(int) * int(max(1, scale))
        # ensure at least some non-zero entries per row
        for w in range(n):
            if not np.any(W[w] != 0):
                W[w, (w % m_feats)] = max(1, scale)
        return W

    @classmethod
    def _pairings_local(cls, n: int, offset: int) -> List[Tuple[int, int]]:
        # Checkerboard nearest-neighbor on a ring
        pairs: List[Tuple[int, int]] = []
        if n < 2:
            return pairs
        start = offset % 2
        for i in range(start, n - (n % 2 == 1), 2):
            j = (i + 1) % n
            if i < n:
                pairs.append((i, j))
        # For odd n, we have one leftover; ignore to keep disjointness
        return pairs

    @classmethod
    def _pairings_for_shift(cls, n: int, s: int, color: int) -> List[Tuple[int, int]]:
        # Build a disjoint edge set for chord shift s using 2-coloring along cycles
        pairs: List[Tuple[int, int]] = []
        if n < 2:
            return pairs
        s = s % n
        if s == 0:
            return pairs
        g = math.gcd(n, s)
        L = n // g  # cycle length
        for b in range(g):
            # nodes in this cycle: b, b+s, b+2s, ...
            # choose matching edges with index parity = color
            if L % 2 == 0:
                # include wrap edge safely
                for m in range(color, L, 2):
                    u = (b + (m % L) * s) % n
                    v = (b + ((m + 1) % L) * s) % n
                    pairs.append((u, v))
            else:
                # avoid wrap-around to keep disjointness
                for m in range(color, L - 1, 2):
                    u = (b + m * s) % n
                    v = (b + (m + 1) * s) % n
                    pairs.append((u, v))
        return pairs

    @classmethod
    def _build_shift_schedule(cls, n: int, P_new: int) -> List[int]:
        if n <= 1:
            return [0] * max(1, P_new)
        # multiplicative subgroup sequence modulo a prime > n
        p = cls._next_prime(max(3, n + 1))
        g = cls._primitive_root(p)
        mult_seq = []
        seen = set()
        for t in range(1, p - 1):
            val = pow(g, t, p) % n
            if val == 0 or val in seen:
                continue
            seen.add(val)
            mult_seq.append(val)
        # deterministic fallback covering shifts 1..n-1
        fallback = [s for s in range(1, n) if s not in seen]
        base = mult_seq + fallback
        # repeat to reach P_new
        sched: List[int] = []
        k = 0
        while len(sched) < P_new:
            sched.append(base[k % len(base)])
            k += 1
        return sched

    def _pass_parity_gate(self, p: int) -> str:
        # Alternating XX/YY by pass index with chosen start
        if self.start_parity == "XX":
            return "XX" if (p % 2 == 0) else "YY"
        return "YY" if (p % 2 == 0) else "XX"

    # ------------------------ circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # sanitize input to length 80
        if x is None:
            x = np.zeros((self.M_features,), dtype=float)
        x = np.asarray(x).reshape(-1)
        if x.size < self.M_features:
            x = np.pad(x, (0, self.M_features - x.size), mode="constant")
        elif x.size > self.M_features:
            x = x[: self.M_features]
        x = x.astype(float)

        n = self.n_qubits
        wires = list(range(n))

        if n == 0:
            return

        two_pi_over_Q = 2.0 * np.pi / float(self.Q_f)

        # run scheduled passes
        for p in range(self.P_new):
            # choose long-range entangler family for this pass
            fam = self._pass_parity_gate(p)
            # parity-mitigation phase on anchor (non data-dependent)
            phi_p = 2.0 * np.pi * ((p % self.Q_phase) / float(self.Q_phase))

            # select pass shift
            s = self._shift_schedule[p % len(self._shift_schedule)]

            for l in range(self._L_base):
                # roll spreads deterministically across pass/layer
                r_shift = int((p * self._roll_p + l * self._roll_l) % self.M_features)

                # precompute per-wire scalar projections s_w = <W_w(roll), x>
                s_w = np.zeros(n, dtype=float)
                if r_shift != 0:
                    x_roll = np.roll(x, -r_shift)  # so dot(W, roll(x,-r)) == dot(roll(W,r), x)
                else:
                    x_roll = x
                for w in range(n):
                    s_w[w] = float(np.dot(self._W[w], x_roll))

                # Single-qubit RX pre-rotations (linear-only embedding)
                if n >= 1:
                    for w in wires:
                        phi_rx = two_pi_over_Q * self.beta_rx * s_w[w]
                        qml.RX(phi=phi_rx, wires=w)

                # Local ZZ checkerboard on ring
                local_pairs = self._pairings_local(n=n, offset=(l % 2))
                for e_idx, (i, j) in enumerate(local_pairs):
                    # deterministic sign/dither
                    sgn = 1.0 if ((e_idx + p + l) % 2 == 0) else -1.0
                    dither = 1.0 + self.delta * sgn
                    phi_zz = two_pi_over_Q * self.beta_zz * (s_w[i] - s_w[j]) * dither
                    qml.IsingZZ(phi=phi_zz, wires=[i, j])

                # Insert constant RZ phase on anchor to mitigate parity locking
                qml.RZ(phi=phi_p, wires=wires[0])

                # Long-range XX/YY with deterministic shift schedule and coloring
                lr_pairs = self._pairings_for_shift(n=n, s=s, color=(l % 2))
                for e_idx, (i, j) in enumerate(lr_pairs):
                    sgn = 1.0 if (((e_idx + p) % 2) == 0) else -1.0
                    dither = 1.0 + self.delta * sgn
                    phi_xy = two_pi_over_Q * self.beta_xy * (s_w[i] + s_w[j]) * dither
                    if fam == "XX":
                        qml.IsingXX(phi=phi_xy, wires=[i, j])
                    else:
                        qml.IsingYY(phi=phi_xy, wires=[i, j])
