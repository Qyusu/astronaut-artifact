import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple, Dict, Optional


class DriftPaleyTriMixORFeatureMap(BaseFeatureMap):
    """Drift-Paley Conjugated TriMix-OR feature map (Final Refinement).

    Deterministic, device-agnostic, linear-in-input feature map with single- and two-local gates.
    Default settings target robust performance on Q=10 noiseless simulator.
    """

    def __init__(
        self,
        n_qubits: int,
        theta0: float = math.pi / 11.0,
        gamma0: float = math.pi / 10.0,
        lambda_xy: float = 0.92,
        lambda_zz: float = 0.92,
        chi: float = 0.10,
        epsilon: float = 0.10,
        L_max: float = math.pi,
        q_offset: Optional[int] = None,
    ) -> None:
        """Initialize the feature map class.

        Args:
            n_qubits (int): number of qubits.
            theta0 (float, optional): base XY mixer angle. Defaults to pi/11.
            gamma0 (float, optional): base ZZ mixer angle. Defaults to pi/10.
            lambda_xy (float, optional): XY attenuation factor per layer. Defaults to 0.92.
            lambda_zz (float, optional): ZZ attenuation factor per layer. Defaults to 0.92.
            chi (float, optional): axis-conjugation rotation angle. Defaults to 0.10.
            epsilon (float, optional): micro-dither strength for embedding. Defaults to 0.10.
            L_max (float, optional): clip bound for embedding scales. Defaults to pi.
            q_offset (Optional[int], optional): wire rotation step for layer permutation; if None, chosen coprime to Q. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.lambda_xy: float = float(lambda_xy)
        self.lambda_zz: float = float(lambda_zz)
        self.chi: float = float(chi)
        self.epsilon: float = float(epsilon)
        self.L_max: float = float(L_max)

        # constants
        self._P1: int = 257  # Legendre split prime

        # choose q_offset deterministically if not given (smallest >1 coprime with Q)
        if q_offset is None:
            self.q_offset = self._smallest_coprime_step(self.n_qubits)
        else:
            self.q_offset = int(q_offset)

        # wire list
        self._wires: List[int] = list(range(self.n_qubits))

        # caches
        self._dct_cache: Dict[int, np.ndarray] = {}
        self._axis_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}  # Q -> (axes_u, axes_v) as (theta, phi)
        self._expander_cache: Dict[Tuple[int, int], Dict[str, object]] = {}  # (Q, L_total) -> params
        self._micro_sign_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}  # F -> (sR, sZ)

        # precompute axes for current qubit count
        self._ensure_axes(self.n_qubits)

    # ---------------------------- public API ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        The input data x is a vector of PCA-compressed features in [0,1], typically shape (80,).
        """
        Q = self.n_qubits
        if Q < 1:
            return
        wires = self._wires
        F = int(x.shape[0])

        # layers per upload family (X and Y), strict skip-upload
        L_X = int(math.ceil(F / Q))
        L_Y = int(math.ceil(F / Q))
        L_total = max(L_X, L_Y)

        # deterministic expander params (cached per (Q, L_total))
        exp_params = self._ensure_expander(Q, L_total)

        # orthonormal remix base (DCT-II ortho) and per-(P,ℓ) signed-permuted projections
        C = self._ensure_dct(F)
        dct_x = C @ x  # shared across all blocks

        # micro-dither signs
        sR, sZ = self._ensure_micro_signs(F)

        # construct per-feature scales, clipped and dithered
        alpha_X, beta_X = self._base_scales(F, mode="X")
        alpha_Y, beta_Y = self._base_scales(F, mode="Y")
        # micro-dither and clip
        alpha_X = self._clip(self.L_max, alpha_X * (1.0 + self.epsilon * sR))
        beta_X = self._clip(self.L_max, beta_X * (1.0 + self.epsilon * sZ))
        alpha_Y = self._clip(self.L_max, alpha_Y * (1.0 + self.epsilon * sR))
        beta_Y = self._clip(self.L_max, beta_Y * (1.0 + self.epsilon * sZ))

        # main schedule: blocks for P in {X, Y}
        for P, L_P in (("X", L_X), ("Y", L_Y)):
            for ell in range(L_P):
                # wire permutation π_ℓ as a rotation by r_ell = ell * q_offset
                r_ell = (ell * self.q_offset) % Q
                wires_map = [wires[(j + r_ell) % Q] for j in range(Q)]

                # orthogonal remix O_{P,ℓ} = P_{P,ℓ} · D_{P,ℓ} · DCT
                y = self._remix_features(P=P, ell=ell, F=F, dct_x=dct_x)

                # indices uploaded in this layer (strict skip-upload)
                f_start = ell * Q
                f_end = min((ell + 1) * Q, F)
                k_ell = max(0, f_end - f_start)
                s_scale = math.sqrt(k_ell / Q) if Q > 0 else 0.0

                # adaptive angles for mixers
                theta_ell = self.theta0 * (self.lambda_xy ** ell) * s_scale
                gamma_ell = self.gamma0 * (self.lambda_zz ** ell) * s_scale

                # embedding angles for this P
                if P == "X":
                    alpha = alpha_X
                    beta = beta_X
                    rot_gate = qml.RX
                else:
                    alpha = alpha_Y
                    beta = beta_Y
                    rot_gate = qml.RY

                # U_emb: apply for each uploaded feature f on all qubits
                for f in range(f_start, f_end):
                    a = float(alpha[f]) * float(y[f])
                    b = float(beta[f]) * float(y[f])
                    # all wires receive same per-feature rotations; interleave S/T phases by parity
                    for j in range(Q):
                        w = wires_map[j]
                        qml.RZ(phi=b, wires=w)
                        rot_gate(phi=a, wires=w)
                        if (j % 2) == 0:
                            qml.PhaseShift(phi=math.pi / 2.0, wires=w)  # S gate
                        else:
                            qml.PhaseShift(phi=math.pi / 4.0, wires=w)  # T gate

                # U_A: CZ ring for offsets from S_A(ell)
                if Q >= 2:
                    S_A = self._offsets_for_layer(ell, exp_params, kind="A", Q=Q)
                    for s in S_A:
                        for (wa, wb) in self._pairs_for_offset(Q=Q, s=s, wires_map=wires_map):
                            qml.CZ(wires=[wa, wb])

                # H layer
                for w in wires_map:
                    qml.Hadamard(wires=w)

                # U_B: XY brickwork with IsingXX+IsingYY
                if Q >= 2 and theta_ell != 0.0:
                    # even pairs
                    for j in range(0, Q, 2):
                        a = wires_map[j]
                        b = wires_map[(j + 1) % Q]
                        if a != b:
                            qml.IsingXX(phi=theta_ell, wires=[a, b])
                            qml.IsingYY(phi=theta_ell, wires=[a, b])
                    # odd pairs
                    for j in range(1, Q, 2):
                        a = wires_map[j]
                        b = wires_map[(j + 1) % Q]
                        if a != b:
                            qml.IsingXX(phi=theta_ell, wires=[a, b])
                            qml.IsingYY(phi=theta_ell, wires=[a, b])

                # H layer
                for w in wires_map:
                    qml.Hadamard(wires=w)

                # U_C with axis-alternating conjugation
                if Q >= 2 and gamma_ell != 0.0:
                    use_v = (ell % 2) == 1
                    axes = self._axes(Q)[1] if use_v else self._axes(Q)[0]  # (theta, phi) per wire
                    # apply U_ξ
                    for j in range(Q):
                        w = wires_map[j]
                        th, ph = axes[j]
                        self._rot_about_axis(theta=th, phi=ph, angle=self.chi, wire=w)

                    # ZZ mixers with edge coloring via Legendre symbol
                    S_C = self._offsets_for_layer(ell, exp_params, kind="C", Q=Q)
                    S_plus, S_minus = self._split_legendre_sets(S_C)
                    for s in S_plus:
                        for (wa, wb) in self._pairs_for_offset(Q=Q, s=s, wires_map=wires_map):
                            qml.IsingZZ(phi=gamma_ell, wires=[wa, wb])
                    for s in S_minus:
                        for (wa, wb) in self._pairs_for_offset(Q=Q, s=s, wires_map=wires_map):
                            qml.IsingZZ(phi=(gamma_ell / math.sqrt(2.0)), wires=[wa, wb])

                    # apply U_ξ^†
                    for j in range(Q):
                        w = wires_map[j]
                        th, ph = axes[j]
                        self._rot_about_axis(theta=th, phi=ph, angle=-self.chi, wire=w)

                # H layer
                for w in wires_map:
                    qml.Hadamard(wires=w)

    # ---------------------------- helpers ----------------------------
    @staticmethod
    def _clip(L: float, arr: np.ndarray) -> np.ndarray:
        return np.clip(arr, -float(L), float(L))

    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)

    def _base_scales(self, F: int, mode: str) -> Tuple[np.ndarray, np.ndarray]:
        # build deterministic per-feature scales (before dither)
        f = np.arange(1, F + 1, dtype=float)
        if mode == "X":
            alpha = (math.pi / 2.0) * (0.8 + 0.4 * (np.modf(f * math.sqrt(2.0))[0]))
            beta = math.pi * (0.8 + 0.4 * (np.modf(f * math.sqrt(3.0))[0]))
        else:
            alpha = (math.pi / math.sqrt(2.0)) * (0.8 + 0.4 * (np.modf(f * math.sqrt(5.0))[0]))
            beta = (math.pi / math.sqrt(3.0)) * (0.8 + 0.4 * (np.modf(f * math.sqrt(7.0))[0]))
        return alpha.astype(float), beta.astype(float)

    # ---------- DCT-II (orthonormal) ----------
    def _ensure_dct(self, F: int) -> np.ndarray:
        if F in self._dct_cache:
            return self._dct_cache[F]
        n = np.arange(F)
        k = n.reshape(-1, 1)
        mat = np.cos((math.pi / F) * (n + 0.5) * k)
        mat = mat.astype(float)
        mat[0, :] *= math.sqrt(1.0 / F)
        if F > 1:
            mat[1:, :] *= math.sqrt(2.0 / F)
        self._dct_cache[F] = mat
        return mat

    def _feature_perm(self, F: int, P: str, ell: int) -> np.ndarray:
        # even-odd interleave then rotate by deterministic offset depending on (P, ell)
        base = np.arange(F)
        perm = np.concatenate([base[::2], base[1::2]])
        offset = ((2 * ell + (0 if P == "X" else 1)) * 7) % max(1, F)
        if F > 0:
            perm = np.roll(perm, shift=offset)
        if (ell % 2) == 1:
            perm = perm[::-1]
        return perm

    def _sign_diag(self, F: int, P: str, ell: int) -> np.ndarray:
        # +/-1 via Legendre symbol with prime P1, with family-dependent offset
        off = ell if P == "X" else (ell + (F // 3))
        s = np.empty(F, dtype=float)
        for i in range(F):
            val = self._legendre_symbol((i + 1 + off) % self._P1, self._P1)
            s[i] = 1.0 if val == 1 else -1.0
        return s

    def _remix_features(self, P: str, ell: int, F: int, dct_x: np.ndarray) -> np.ndarray:
        s = self._sign_diag(F=F, P=P, ell=ell)
        vec = s * dct_x
        perm = self._feature_perm(F=F, P=P, ell=ell)
        return vec[perm]

    # ---------- axis frames ----------
    def _ensure_axes(self, Q: int) -> None:
        if Q in self._axis_cache:
            return
        if Q <= 0:
            self._axis_cache[Q] = (np.zeros((0, 2)), np.zeros((0, 2)))
            return
        phi_golden = (1.0 + math.sqrt(5.0)) / 2.0
        delta_phi = 2.0 * math.pi / Q
        thetas = []
        phis_u = []
        phis_v = []
        for j in range(Q):
            t = (j + 0.5) / Q
            theta = math.acos(1.0 - 2.0 * t)
            phi = (2.0 * math.pi * j) / phi_golden
            thetas.append(theta)
            phis_u.append(phi)
            phis_v.append(phi + delta_phi)
        axes_u = np.stack([np.array(thetas), np.array(phis_u)], axis=1)
        axes_v = np.stack([np.array(thetas), np.array(phis_v)], axis=1)
        self._axis_cache[Q] = (axes_u, axes_v)

    def _axes(self, Q: int) -> Tuple[np.ndarray, np.ndarray]:
        self._ensure_axes(Q)
        return self._axis_cache[Q]

    @staticmethod
    def _rot_about_axis(theta: float, phi: float, angle: float, wire: int) -> None:
        # Rotate around axis defined by spherical angles (theta, phi) by angle using Z-Y alignment
        qml.RZ(phi=phi, wires=wire)
        qml.RY(phi=theta, wires=wire)
        qml.RZ(phi=angle, wires=wire)
        qml.RY(phi=-theta, wires=wire)
        qml.RZ(phi=-phi, wires=wire)

    # ---------- wire permutation step ----------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _smallest_coprime_step(self, Q: int) -> int:
        if Q <= 1:
            return 1
        for s in range(2, max(3, Q + 2)):
            if self._gcd(s, Q) == 1:
                return s
        return 1

    # ---------- multiplicative-drift expanders ----------
    def _ensure_expander(self, Q: int, L_total: int) -> Dict[str, object]:
        key = (Q, L_total)
        if key in self._expander_cache:
            return self._expander_cache[key]

        # choose p0 (prime, p0 ≡ 1 mod 4) sufficiently large
        base = max(1031, 5 * max(2, Q), 10 * max(1, L_total))
        p0 = self._next_prime_with_congruence(base, mod=4, rem=1)
        r = self._primitive_root(p0)

        # seeds from residues and non-residues
        k_cap = 3 if Q >= 8 else 2
        residues = self._quadratic_residues(p0)
        nonres = [a for a in range(1, p0) if a not in residues]
        A0 = self._select_spaced(residues, k_cap)
        C0 = self._select_spaced(nonres, k_cap)

        # two-stage affine projection
        A_aff = self._smallest_coprime_gt_one(Q)
        B_aff = 7
        m = 1 if Q >= 8 else 2
        M = m * Q

        params = {
            "p0": p0,
            "r": r,
            "A0": A0,
            "C0": C0,
            "A_aff": A_aff,
            "B_aff": B_aff,
            "M": M,
            "Q": Q,
        }
        self._expander_cache[key] = params
        return params

    @staticmethod
    def _select_spaced(arr: List[int], k: int) -> List[int]:
        if k <= 0:
            return []
        arr_sorted = sorted(arr)
        L = len(arr_sorted)
        if L == 0:
            return []
        idxs = []
        for i in range(1, k + 1):
            idx = int(math.floor(i * (L / (k + 1))))
            idx = min(max(idx, 0), L - 1)
            idxs.append(arr_sorted[idx])
        # ensure uniqueness
        out = []
        seen = set()
        for a in idxs:
            if a not in seen:
                out.append(a)
                seen.add(a)
        return out

    @staticmethod
    def _next_prime_with_congruence(n0: int, mod: int, rem: int) -> int:
        def is_prime(n: int) -> bool:
            if n < 2:
                return False
            if n % 2 == 0:
                return n == 2
            r = int(math.sqrt(n))
            f = 3
            while f <= r:
                if n % f == 0:
                    return False
                f += 2
            return True
        n = max(3, n0)
        while True:
            if n % mod == rem and is_prime(n):
                return n
            n += 1

    @staticmethod
    def _prime_factors(n: int) -> List[int]:
        factors = []
        d = 2
        m = n
        while d * d <= m:
            if m % d == 0:
                factors.append(d)
                while m % d == 0:
                    m //= d
            d += 1 if d == 2 else 2
        if m > 1:
            factors.append(m)
        return factors

    def _primitive_root(self, p: int) -> int:
        phi = p - 1
        factors = self._prime_factors(phi)
        for g in range(2, p - 1):
            ok = True
            for q in factors:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2

    @staticmethod
    def _quadratic_residues(p: int) -> List[int]:
        S = set()
        for a in range(1, p):
            S.add((a * a) % p)
        S.discard(0)
        return sorted(list(S))

    @staticmethod
    def _legendre_symbol(a: int, p: int) -> int:
        a = a % p
        if a == 0:
            return 0
        ls = pow(a, (p - 1) // 2, p)
        return -1 if ls == p - 1 else ls  # returns in {0,1,-1}

    @staticmethod
    def _smallest_coprime_gt_one(Q: int) -> int:
        for a in range(3, 20):
            if math.gcd(a, Q) == 1:
                return a
        return 3

    def _offsets_for_layer(self, ell: int, params: Dict[str, object], kind: str, Q: int) -> List[int]:
        # build S_A(ell) or S_C(ell) via multiplicative-drift + affine projection, drop 0 and duplicates
        p0 = params["p0"]
        r = params["r"]
        A_aff = params["A_aff"]
        B_aff = params["B_aff"]
        M = params["M"]
        seeds = params["A0"] if kind == "A" else params["C0"]

        out = []
        seen = set()
        pow_r_ell = pow(r, ell + 1, p0)  # use (ell+1) to avoid ell=0 triviality in small cases
        for a in seeds:
            s_prime = (pow_r_ell * a) % p0
            s_aff = (A_aff * s_prime + B_aff) % M
            s = int(s_aff % Q)
            if s == 0:
                continue
            if s not in seen:
                out.append(s)
                seen.add(s)
        return out

    # ---------- edge pairing ----------
    @staticmethod
    def _pairs_for_offset(Q: int, s: int, wires_map: List[int]) -> List[Tuple[int, int]]:
        pairs = set()
        for j in range(Q):
            k = (j + s) % Q
            if j == k:
                continue
            a = wires_map[min(j, k)]
            b = wires_map[max(j, k)]
            if a != b:
                pairs.add((a, b))
        return sorted(list(pairs))

    def _split_legendre_sets(self, S: List[int]) -> Tuple[List[int], List[int]]:
        plus, minus = [], []
        for s in S:
            sym = self._legendre_symbol(s % self._P1, self._P1)
            if sym == 1:
                plus.append(s)
            else:
                minus.append(s)
        return plus, minus

    # ---------- micro-dither signs ----------
    def _ensure_micro_signs(self, F: int) -> Tuple[np.ndarray, np.ndarray]:
        if F in self._micro_sign_cache:
            return self._micro_sign_cache[F]
        sR = np.empty(F, dtype=float)
        sZ = np.empty(F, dtype=float)
        for i in range(F):
            aR = self._legendre_symbol((i + 1) % self._P1, self._P1)
            aZ = self._legendre_symbol((i + 73) % self._P1, self._P1)
            sR[i] = 1.0 if aR == 1 else -1.0
            sZ[i] = 1.0 if aZ == 1 else -1.0
        self._micro_sign_cache[F] = (sR, sZ)
        return sR, sZ
