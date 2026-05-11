import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Tuple, Dict


class AxisColoredTriMixLitePP(BaseFeatureMap):
    """Axis‑Colored TriMix‑Lite++ feature map.

    Device-independent logical-block design with direct XX/YY/ZZ mixers,
    strict linear per-feature embedding, and deterministic offset generation.

    Args:
        n_qubits (int): number of physical qubits.
        block_size (int, optional): logical block size B, independent of device size. Default 8.
        depth_att (float, optional): depth attenuation factor lambda in (0,1). Default 0.94.
        theta0 (float, optional): base XY-brick angle theta_0. Default pi/9.
        gamma0 (float, optional): base Ising angle gamma_0. Default pi/8.
        epsilon (float, optional): micro-dither strength in [0.08,0.12]. Default 0.10.
        delta_c (float, optional): C-layer chirp amplitude in [0.05,0.10]. Default 0.08.
        chi0 (float, optional): pre/post RX wrapper base scale. Default 0.19.
        k_block (Optional[int], optional): degree cap per block; if None uses 3 for B>=8 else 2. Default None.
        apply_ST (bool, optional): include fixed S/T phase gates in embedding. Default True.
        offset_seed (int, optional): seed for deterministic offset subset selection. Default 2027.
        o0 (int, optional): base sliding window start for each block. Default 1.
        nu (int, optional): sliding step; will be adjusted to be coprime with block size. Default 2.
        sigma (int, optional): replica phase offset added to o0 per block replica. Default 3.
    """

    # Fixed numeric constants (non-essential; not exposed)
    _P1_class: int = 97  # prime for axis color partition
    _phi_golden: float = (1.0 + np.sqrt(5.0)) / 2.0

    def __init__(
        self,
        n_qubits: int,
        block_size: int = 8,
        depth_att: float = 0.94,
        theta0: float = float(np.pi / 9.0),
        gamma0: float = float(np.pi / 8.0),
        epsilon: float = 0.10,
        delta_c: float = 0.08,
        chi0: float = 0.19,
        k_block: Optional[int] = None,
        apply_ST: bool = True,
        offset_seed: int = 2027,
        o0: int = 1,
        nu: int = 2,
        sigma: int = 3,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.B: int = int(max(1, block_size))
        self.depth_att: float = float(depth_att)
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.epsilon: float = float(epsilon)
        self.delta_c: float = float(delta_c)
        self.chi0: float = float(chi0)
        self.k_block_cfg: Optional[int] = int(k_block) if k_block is not None else None
        self.apply_ST: bool = bool(apply_ST)
        self.offset_seed: int = int(offset_seed)
        self.o0: int = int(o0)
        self.nu: int = int(nu)
        self.sigma: int = int(sigma)

        # Caches per block size
        self._prime_cache: Dict[int, int] = {}
        self._primroot_cache: Dict[int, int] = {}
        self._A0_cache: Dict[int, List[int]] = {}
        self._C0_cache: Dict[int, List[int]] = {}

    # ---------------------------- Math utils ----------------------------
    @staticmethod
    def _frac(x: float) -> float:
        return float(x - np.floor(x))

    @staticmethod
    def _next_prime(n: int) -> int:
        def is_prime(k: int) -> bool:
            if k < 2:
                return False
            if k % 2 == 0:
                return k == 2
            d = 3
            while d * d <= k:
                if k % d == 0:
                    return False
                d += 2
            return True
        p = max(3, n + 1)
        if p % 2 == 0:
            p += 1
        while not is_prime(p):
            p += 2
        return p

    def _legendre(self, a: int, p: int) -> int:
        a = a % p
        if a == 0:
            return 0
        v = pow(a, (p - 1) // 2, p)
        return -1 if v == p - 1 else 1

    def _primitive_root(self, p: int) -> int:
        if p in self._primroot_cache:
            return self._primroot_cache[p]
        phi = p - 1
        # factorize phi (small)
        factors = set()
        m = phi
        d = 2
        while d * d <= m:
            while m % d == 0:
                factors.add(d)
                m //= d
            d += 1
        if m > 1:
            factors.add(m)
        for g in range(2, p):
            ok = True
            for q in factors:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                self._primroot_cache[p] = g
                return g
        self._primroot_cache[p] = 2
        return 2

    # ------------------------ Deterministic sets ------------------------
    def _block_prime(self, B: int) -> int:
        if B in self._prime_cache:
            return self._prime_cache[B]
        p0 = self._next_prime(B + 5)
        self._prime_cache[B] = p0
        return p0

    def _build_A0_C0(self, B: int) -> Tuple[List[int], List[int]]:
        if B in self._A0_cache and B in self._C0_cache:
            return self._A0_cache[B], self._C0_cache[B]
        p0 = self._block_prime(B)
        # Collect residues and nonresidues
        residues = [a for a in range(1, p0) if self._legendre(a, p0) == 1]
        nonres = [a for a in range(1, p0) if self._legendre(a, p0) == -1]
        rng = np.random.default_rng(self.offset_seed + p0)
        rng.shuffle(residues)
        rng.shuffle(nonres)
        take = 8 if B >= 8 else min(4, max(1, B - 1))
        A0 = residues[:take]
        C0 = nonres[:take]
        self._A0_cache[B] = A0
        self._C0_cache[B] = C0
        return A0, C0

    def _ensure_coprime(self, a: int, m: int) -> int:
        v = int(a)
        while np.gcd(v, m) != 1:
            v += 1
        return v

    def _k_block(self, B: int) -> int:
        if self.k_block_cfg is not None:
            return int(max(1, min(self.k_block_cfg, B - 1)))
        return 3 if B >= 8 else min(2, max(1, B - 1))

    def _gen_offsets(self, B: int, ell: int, kind: str) -> List[int]:
        p0 = self._block_prime(B)
        r = self._primitive_root(p0)
        A0, C0 = self._build_A0_C0(B)
        base = A0 if kind == "A" else C0
        r_pos = pow(r, ell, p0)
        r_neg = pow(r, (p0 - 1 - (ell % (p0 - 1))) % (p0 - 1), p0)
        Delta = self._ensure_coprime(3, B)
        cand: List[int] = []
        for a in base:
            v1 = (r_pos * a + ell * Delta) % p0
            v2 = (r_pos * a - ell * Delta) % p0
            v3 = (r_neg * a + ell * Delta) % p0
            v4 = (r_neg * a - ell * Delta) % p0
            for v in (v1, v2, v3, v4):
                s = int(v % B)
                if s != 0:
                    cand.append(s)
        # distinct up to k
        seen = set()
        offs: List[int] = []
        for s in cand:
            if s not in seen:
                seen.add(s)
                offs.append(s)
            if len(offs) >= self._k_block(B):
                break
        if not offs and B > 1:
            offs = [1]
        return offs

    # ------------------------- Angle schedules -------------------------
    def _alpha_beta(self, f: int, axis: str) -> Tuple[float, float]:
        if axis == "X":
            alpha = (np.pi / 2.0) * (0.82 + 0.36 * self._frac(f * np.sqrt(2.0)))
            beta = (np.pi / 2.0) * (0.66 + 0.30 * self._frac(f * np.sqrt(5.0)))
        else:  # 'Y'
            alpha = (np.pi / 2.0) * (0.86 + 0.30 * self._frac(f * np.sqrt(3.0)))
            beta = (np.pi / 2.0) * (0.62 + 0.34 * self._frac(f * np.sqrt(7.0)))
        return float(alpha), float(beta)

    def _s_sign(self, f: int, prime: int) -> int:
        s = self._legendre((f + 1) % prime, prime)
        return 1 if s >= 0 else -1

    def _b_class(self, s: int) -> float:
        # Class scaling based on Legendre symbol mod P1
        l = self._legendre(s % self._P1_class, self._P1_class)
        return 1.0 if l == 1 else (1.0 / np.sqrt(2.0))

    def _chirp(self, s: int, ell: int) -> float:
        return 2.0 * self._frac(s * np.sqrt(2.0) + ell * np.sqrt(3.0)) - 1.0

    # ------------------------ Block-level mixers ------------------------
    def _apply_U_A(self, window_wires: List[int], offsets: List[int]) -> None:
        B = len(window_wires)
        if B <= 1:
            return
        for s in offsets:
            for j in range(B):
                t = (j + s) % B
                qml.CZ(wires=[window_wires[j], window_wires[t]])

    def _apply_U_B(self, window_wires: List[int], theta_l: float) -> None:
        B = len(window_wires)
        if B <= 1:
            return
        phi_xy = -2.0 * float(theta_l)
        # even bricks
        for j in range(0, B - 1, 2):
            qml.IsingXY(phi=phi_xy, wires=[window_wires[j], window_wires[j + 1]])
        # odd bricks
        for j in range(1, B - 1, 2):
            qml.IsingXY(phi=phi_xy, wires=[window_wires[j], window_wires[j + 1]])

    def _rx_wrap(self, wire: int, sign: int) -> None:
        chi = self.chi0 * 2.0 * np.pi * self._frac(wire / self._phi_golden)
        qml.RX(phi=float(sign) * float(chi), wires=wire)

    def _apply_U_C(self, window_wires: List[int], offsets: List[int], gamma_l: float, ell: int) -> None:
        B = len(window_wires)
        if B <= 1:
            return
        for idx, s in enumerate(offsets):
            bcls = self._b_class(s)
            phi_base = 2.0 * float(gamma_l) * bcls * (1.0 + self.delta_c * self._chirp(s, ell))
            # Axis coloring via Legendre: residues -> ZZ, nonresidues -> XY (XX/YY alternating)
            l = self._legendre(s % self._P1_class, self._P1_class)
            if l == 1:
                # ZZ class
                for j in range(B):
                    t = (j + s) % B
                    w0, w1 = window_wires[j], window_wires[t]
                    self._rx_wrap(w0, +1)
                    self._rx_wrap(w1, +1)
                    qml.IsingZZ(phi=float(phi_base), wires=[w0, w1])
                    self._rx_wrap(w0, -1)
                    self._rx_wrap(w1, -1)
            else:
                # XY class -> use direct XX with reduced amplitude and alternate YY
                phi_x = float(phi_base / self._phi_golden)
                use_yy = (idx % 2 == 1)
                for j in range(B):
                    t = (j + s) % B
                    w0, w1 = window_wires[j], window_wires[t]
                    self._rx_wrap(w0, +1)
                    self._rx_wrap(w1, +1)
                    if use_yy:
                        qml.IsingYY(phi=phi_x, wires=[w0, w1])
                    else:
                        qml.IsingXX(phi=phi_x, wires=[w0, w1])
                    self._rx_wrap(w0, -1)
                    self._rx_wrap(w1, -1)

    # ----------------------------- Main map -----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = int(self.n_qubits)
        B = int(max(1, self.B))
        # Replica tiling across device
        R = Q // B
        rem = Q - R * B
        block_starts: List[int] = [r * B for r in range(R)]
        if rem > 0:
            block_starts.append(R * B)
        block_sizes: List[int] = [B] * R + ([rem] if rem > 0 else [])

        # Input preparation: strict linear embedding, no preprocessing
        x = np.asarray(x, dtype=float).reshape(-1)
        F = int(x.size)

        # Number of logical layers per pass is based only on B
        L = int(np.ceil(F / B))

        # Passes P in {X,Y}
        for axis in ("X", "Y"):
            for ell in range(1, L + 1):
                # depth schedules (k_l counts active features in this layer)
                start_f = (ell - 1) * B
                k_l = int(max(0, min(B, F - start_f)))
                if k_l <= 0:
                    continue
                s_k = float(np.clip(np.sqrt(k_l / B), np.sqrt(1.0 / B), 1.0))
                theta_l = float(self.theta0 * (self.depth_att ** (ell - 1)) * s_k)
                gamma_l = float(self.gamma0 * (self.depth_att ** (ell - 1)) * s_k)

                # For each block replica (including partial)
                for bi, (b_start, b_size) in enumerate(zip(block_starts, block_sizes)):
                    if b_size <= 0:
                        continue
                    # Sliding window start per replica
                    nu_eff = self._ensure_coprime(self.nu, max(1, b_size))
                    o_l = (self.o0 + nu_eff * ell + bi * self.sigma) % max(1, b_size)
                    # Windowed ordering within this block
                    block_wires = [b_start + j for j in range(b_size)]
                    window_wires = [block_wires[(o_l + t) % b_size] for t in range(b_size)]

                    # Embedding on this replica: j indexes logical slot within base block size B
                    for j in range(min(b_size, B)):
                        f = start_f + j
                        if f >= F:
                            continue
                        alpha_f, beta_f = self._alpha_beta(f=f, axis=axis)
                        s1 = self._s_sign(f=f, prime=103)
                        s2 = self._s_sign(f=f + 7, prime=109)
                        rz = float(beta_f * (1.0 + self.epsilon * s1) * x[f])
                        rn = float(alpha_f * (1.0 + self.epsilon * s2) * x[f])
                        w = block_wires[j % b_size]
                        qml.RZ(phi=rz, wires=w)
                        if axis == "X":
                            qml.RX(phi=rn, wires=w)
                        else:
                            qml.RY(phi=rn, wires=w)
                        if self.apply_ST:
                            if ((j + ell + bi) % 2) == 0:
                                qml.S(wires=w)
                            else:
                                qml.T(wires=w)

                    # Offsets per block size
                    S_A = self._gen_offsets(B=b_size, ell=ell, kind="A")
                    S_C = self._gen_offsets(B=b_size, ell=ell, kind="C")

                    # TriMix with interleaved H layers
                    for w in window_wires:
                        qml.Hadamard(wires=w)
                    self._apply_U_A(window_wires=window_wires, offsets=S_A)

                    for w in window_wires:
                        qml.Hadamard(wires=w)
                    self._apply_U_B(window_wires=window_wires, theta_l=theta_l)

                    for w in window_wires:
                        qml.Hadamard(wires=w)
                    self._apply_U_C(window_wires=window_wires, offsets=S_C, gamma_l=gamma_l, ell=ell)
