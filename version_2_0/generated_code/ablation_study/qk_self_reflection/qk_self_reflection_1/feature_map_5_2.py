import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple, Dict, Optional


class DriftPaleyTriMixLitePlusFeatureMap(BaseFeatureMap):
    """Drift-Paley TriMix-Lite+ feature map.

    Chunk-orthogonal uploads, CZ expander (A), XY brickwork (B), edge-colored ZZ with RX
    conjugation (C). Deterministic, linear-in-input, non-trainable, qubit-count agnostic.
    Defaults target robust performance on Q=10 noiseless simulators.
    """

    def __init__(
        self,
        n_qubits: int,
        theta0: float = math.pi / 11.0,
        gamma0: float = math.pi / 10.0,
        lambda_xy: float = 0.92,
        lambda_zz: float = 0.92,
        chi0: float = 0.19,
        epsilon: float = 0.08,
        delta: float = 0.01,
        q_offset: Optional[int] = None,
    ) -> None:
        """Initialize the TriMix-Lite+ feature map.

        Args:
            n_qubits (int): number of qubits.
            theta0 (float, optional): base XY mixer angle. Defaults to pi/11.
            gamma0 (float, optional): base ZZ mixer angle. Defaults to pi/10.
            lambda_xy (float, optional): XY attenuation per layer. Defaults to 0.92.
            lambda_zz (float, optional): ZZ attenuation per layer. Defaults to 0.92.
            chi0 (float, optional): RX conjugation scale. Defaults to 0.19.
            epsilon (float, optional): upload micro-dither scale for angles. Defaults to 0.08.
            delta (float, optional): tiny per-feature scale dither factor for alpha/beta. Defaults to 0.01.
            q_offset (Optional[int], optional): layer wire rotation step; if None, chosen coprime to Q.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.lambda_xy: float = float(lambda_xy)
        self.lambda_zz: float = float(lambda_zz)
        self.chi0: float = float(chi0)
        self.epsilon: float = float(epsilon)
        self.delta: float = float(delta)

        # constants
        self._P_legendre: int = 257  # for Legendre-based signs and edge coloring
        self._phi_golden: float = (1.0 + math.sqrt(5.0)) / 2.0
        self._alpha_base: float = math.sqrt(2.0)
        self._beta_base: float = math.sqrt(3.0)
        self._gamma_pass = {"X": 1.0, "Y": 1.0}  # fixed per-pass scale (kept equal for stability)

        # wire rotation step (affine permutation parameter)
        self.q_offset: int = (
            self._smallest_coprime_step(self.n_qubits) if q_offset is None else int(q_offset)
        )

        # caches
        self._dct_cache: Dict[int, np.ndarray] = {}
        self._dst_cache: Dict[int, np.ndarray] = {}
        self._expander_cache: Dict[Tuple[int, int, int], Dict[str, object]] = {}
        self._micro_sign_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is PCA-reduced image features in [0,1], typically shape (80,).

        Args:
            x (np.ndarray): input data, shape (F,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return
        F = int(x.shape[0])
        wires = list(range(Q))

        # passes X and Y with strict skip-upload per slice of size Q
        L_X = int(math.ceil(F / Q))
        L_Y = int(math.ceil(F / Q))
        L_total = max(L_X, L_Y)

        # multiplicative-drift expander parameters (depend on Q and F)
        exp_params = self._ensure_expander(Q=Q, F=F, L_total=L_total)

        # micro-dither signs for features
        sR, sZ = self._ensure_micro_signs(F)

        for P, L_P in (("X", L_X), ("Y", L_Y)):
            for ell in range(L_P):
                # affine wire permutation: rotate by r_ell
                r_ell = (ell * self.q_offset) % Q
                wires_map = [wires[(j + r_ell) % Q] for j in range(Q)]

                # active slice indices
                f_start = ell * Q
                f_end = min((ell + 1) * Q, F)
                Qp = max(0, f_end - f_start)  # active uploads in this layer

                # chunk-orthogonal remix y = R_ell x_slice (deterministic)
                if Qp > 0:
                    x_slice = x[f_start:f_end].astype(float, copy=False)
                    y_slice = self._chunk_orthogonal_remix(x_slice=x_slice, ell=ell)
                else:
                    y_slice = np.zeros((0,), dtype=float)

                # adaptive mixer angles for this layer
                s_k = math.sqrt(Qp / Q) if Q > 0 else 0.0
                theta_ell = self.theta0 * (self.lambda_xy ** ell) * s_k
                gamma_ell = self.gamma0 * (self.lambda_zz ** ell) * s_k

                # Embedding: per-wire (strict one-to-one) using RA in {RX, RY} and RZ
                for j in range(Q):
                    w = wires_map[j]
                    if j < Qp:
                        f_idx = f_start + j
                        yv = float(y_slice[j])
                        # fixed per-feature scales with tiny Legendre dither
                        a_scale = self._alpha_base * self._gamma_pass[P] * (1.0 + self.delta * sR[f_idx])
                        b_scale = self._beta_base * self._gamma_pass[P] * (1.0 + self.delta * sZ[f_idx])
                        # micro-dither epsilon on angles (linear multiplier)
                        a = a_scale * yv * (1.0 + self.epsilon * sR[f_idx])
                        b = b_scale * yv * (1.0 + self.epsilon * sZ[f_idx])
                        qml.RZ(phi=b, wires=w)
                        if P == "X":
                            qml.RX(phi=a, wires=w)
                        else:
                            qml.RY(phi=a, wires=w)
                        # fixed Clifford-like phase shaping
                        phase = (math.pi / 2.0) if (j % 2 == 0) else (math.pi / 4.0)
                        qml.PhaseShift(phi=phase, wires=w)
                    # if j >= Qp, identity (no op)

                # A-mixer: CZ expander from drift offsets S_A(ell)
                if Q >= 2:
                    S_A = self._offsets_for_layer(ell=ell, params=exp_params, kind="A", Q=Q)
                    for s in S_A:
                        for (wa, wb) in self._pairs_for_offset(Q=Q, s=s, wires_map=wires_map):
                            qml.CZ(wires=[wa, wb])

                # H layer
                for w in wires_map:
                    qml.Hadamard(wires=w)

                # B-mixer: XY brickwork with IsingXX/IsingYY
                if Q >= 2 and theta_ell != 0.0:
                    # even bonds
                    for j in range(0, Q, 2):
                        a = wires_map[j]
                        b = wires_map[(j + 1) % Q]
                        if a != b:
                            qml.IsingXX(phi=theta_ell, wires=[a, b])
                            qml.IsingYY(phi=theta_ell, wires=[a, b])
                    # odd bonds
                    for j in range(1, Q, 2):
                        a = wires_map[j]
                        b = wires_map[(j + 1) % Q]
                        if a != b:
                            qml.IsingXX(phi=theta_ell, wires=[a, b])
                            qml.IsingYY(phi=theta_ell, wires=[a, b])

                # H layer
                for w in wires_map:
                    qml.Hadamard(wires=w)

                # C-mixer: edge-colored ZZ with RX conjugation
                if Q >= 2 and gamma_ell != 0.0:
                    # RX conjugation U_chi
                    for j in range(Q):
                        w = wires_map[j]
                        chi_j = self._chi_for_wire(j)
                        qml.RX(phi=chi_j, wires=w)

                    # edge-colored ZZ
                    S_C = self._offsets_for_layer(ell=ell, params=exp_params, kind="C", Q=Q)
                    S_plus, S_minus = self._split_legendre_sets(S_C)
                    for s in S_plus:
                        for (wa, wb) in self._pairs_for_offset(Q=Q, s=s, wires_map=wires_map):
                            qml.IsingZZ(phi=gamma_ell, wires=[wa, wb])
                    for s in S_minus:
                        for (wa, wb) in self._pairs_for_offset(Q=Q, s=s, wires_map=wires_map):
                            qml.IsingZZ(phi=(gamma_ell / math.sqrt(2.0)), wires=[wa, wb])

                    # U_chi^†
                    for j in range(Q):
                        w = wires_map[j]
                        chi_j = self._chi_for_wire(j)
                        qml.RX(phi=-chi_j, wires=w)

                # H layer
                for w in wires_map:
                    qml.Hadamard(wires=w)

    # ---------------------------- helpers ----------------------------
    def _chi_for_wire(self, j: int) -> float:
        # per-wire RX conjugation angle
        return self.chi0 * 2.0 * math.pi * ((j / self._phi_golden) - math.floor(j / self._phi_golden))

    # ---------- Legendre symbol and signs ----------
    @staticmethod
    def _legendre_symbol(a: int, p: int) -> int:
        a = a % p
        if a == 0:
            return 0
        ls = pow(a, (p - 1) // 2, p)
        return -1 if ls == p - 1 else ls  # returns in {0,1,-1}

    def _ensure_micro_signs(self, F: int) -> Tuple[np.ndarray, np.ndarray]:
        if F in self._micro_sign_cache:
            return self._micro_sign_cache[F]
        sR = np.empty(F, dtype=float)
        sZ = np.empty(F, dtype=float)
        for i in range(F):
            vR = self._legendre_symbol((i + 1) % self._P_legendre, self._P_legendre)
            vZ = self._legendre_symbol((i + 73) % self._P_legendre, self._P_legendre)
            sR[i] = 1.0 if vR == 1 else -1.0
            sZ[i] = 1.0 if vZ == 1 else -1.0
        self._micro_sign_cache[F] = (sR, sZ)
        return sR, sZ

    # ---------- DCT/DST constructions ----------
    def _ensure_dct(self, N: int) -> np.ndarray:
        if N in self._dct_cache:
            return self._dct_cache[N]
        n = np.arange(N)
        k = n.reshape(-1, 1)
        C = np.cos((math.pi / N) * (n + 0.5) * k).astype(float)
        C[0, :] *= math.sqrt(1.0 / N)
        if N > 1:
            C[1:, :] *= math.sqrt(2.0 / N)
        self._dct_cache[N] = C
        return C

    def _ensure_dst_i(self, N: int) -> np.ndarray:
        if N in self._dst_cache:
            return self._dst_cache[N]
        # DST-I orthonormal basis: S[n-1,k-1] = sin(pi*n*k/(N+1)) * sqrt(2/(N+1))
        n = np.arange(1, N + 1, dtype=float).reshape(-1, 1)
        k = np.arange(1, N + 1, dtype=float).reshape(1, -1)
        S = np.sin(math.pi * (n @ k) / (N + 1.0)) * math.sqrt(2.0 / (N + 1.0))
        self._dst_cache[N] = S
        return S

    @staticmethod
    def _bit_reversal_perm(N: int) -> np.ndarray:
        if N <= 1:
            return np.arange(N)
        # compute number of bits
        b = int(math.ceil(math.log2(N)))
        def brev(i: int) -> int:
            v = 0
            for _ in range(b):
                v = (v << 1) | (i & 1)
                i >>= 1
            return v % N
        perm = [brev(i) for i in range(N)]
        return np.array(perm, dtype=int)

    def _chunk_orthogonal_remix(self, x_slice: np.ndarray, ell: int) -> np.ndarray:
        N = int(x_slice.shape[0])
        if N == 0:
            return x_slice
        C = self._ensure_dct(N)
        S = self._ensure_dst_i(N)
        M = C + 0.5 * S  # orthogonal blend (full-rank generically)
        # signed bit-reversal on input columns: xp = diag(sign) @ P @ x_slice
        perm = self._bit_reversal_perm(N)
        signs = np.where((np.arange(N) + ell) % 2 == 0, 1.0, -1.0)  # deterministic sign pattern
        xp = signs * x_slice[perm]
        # orthonormalize deterministically via QR
        Qm, _ = np.linalg.qr(M)
        return (Qm @ xp).astype(float)

    # ---------- multiplicative-drift expanders ----------
    def _ensure_expander(self, Q: int, F: int, L_total: int) -> Dict[str, object]:
        key = (Q, F, L_total)
        if key in self._expander_cache:
            return self._expander_cache[key]
        base = max(F + 3, Q + 3, 1031, 10 * max(1, L_total))
        p0 = self._next_prime_with_congruence(base, mod=4, rem=1)
        r = self._primitive_root(p0)
        k_cap = 3 if Q >= 8 else 2
        residues = self._quadratic_residues(p0)
        nonres = [a for a in range(1, p0) if a not in residues]
        A0 = self._select_spaced(residues, k_cap)
        C0 = self._select_spaced(nonres, k_cap)
        params = {"p0": p0, "r": r, "A0": A0, "C0": C0, "Q": Q, "k": k_cap}
        self._expander_cache[key] = params
        return params

    @staticmethod
    def _select_spaced(arr: List[int], k: int) -> List[int]:
        if k <= 0 or len(arr) == 0:
            return []
        arr_sorted = sorted(arr)
        L = len(arr_sorted)
        idxs = []
        for i in range(1, k + 1):
            idx = int(math.floor(i * (L / (k + 1))))
            idx = min(max(idx, 0), L - 1)
            idxs.append(arr_sorted[idx])
        out, seen = [], set()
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
        m = n
        d = 2
        while d * d <= m:
            if m % d == 0:
                factors.append(d)
                while m % d == 0:
                    m //= d
            d = 3 if d == 2 else d + 2
        if m > 1:
            factors.append(m)
        return factors

    def _primitive_root(self, p: int) -> int:
        phi = p - 1
        facs = self._prime_factors(phi)
        for g in range(2, p - 1):
            ok = True
            for q in facs:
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

    def _offsets_for_layer(self, ell: int, params: Dict[str, object], kind: str, Q: int) -> List[int]:
        p0 = int(params["p0"])  # prime
        r = int(params["r"])    # primitive root
        seeds = params["A0"] if kind == "A" else params["C0"]
        out = []
        seen = set()
        # use (ell+1) to avoid trivial zero orbits in small moduli
        pow_r = pow(r, ell + 1, p0)
        for a in seeds:
            s = (pow_r * a) % p0
            s_mod = int(s % Q)
            if s_mod == 0:
                continue
            if s_mod not in seen:
                out.append(s_mod)
                seen.add(s_mod)
        return out

    # ---------- edge pairing and coloring ----------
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
            val = self._legendre_symbol(s % self._P_legendre, self._P_legendre)
            if val == 1:
                plus.append(s)
            else:
                minus.append(s)
        return plus, minus

    # ---------- arithmetic utils ----------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _smallest_coprime_step(self, Q: int) -> int:
        if Q <= 1:
            return 1
        for s in range(2, Q + 2):
            if self._gcd(s, Q) == 1:
                return s
        return 1
