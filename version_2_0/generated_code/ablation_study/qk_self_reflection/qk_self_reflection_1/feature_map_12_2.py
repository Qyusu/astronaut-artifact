import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional, Dict
import pennylane as qml
import math


class DualPrimeTriMixEarly2CHFeatureMap(BaseFeatureMap):
    """Dual-Prime TriMix-Early2CH feature map.

    - Two-pass TriMix with interleaved scheduling (default) and sequential option.
    - Linear, non-trainable single-qubit embeddings with early extra channel (tapered).
    - Deterministic dual-prime offset engine (QR/NQR seeds + Δ-cycle) with bounded degree.
    - Spectral prefilter (fixed basis or offline PCA) with selectable envelope.
    - Two-local mixers: A (CZ), B (IsingXY), C (ZZ/XX alternating) with phase budget and clamps.
    - Qubit-count independent (logical window packed and mapped modulo n_qubits).
    """

    def __init__(
        self,
        n_qubits: int,
        Q: Optional[int] = None,
        k_offsets_A: int = 3,
        k_offsets_C: int = 3,
        prefilter_mode: str = "DCT",  # options: "DCT", "HAD", "OFFLINE"
        envelope: str = "raisedcos",  # options: "flat", "raisedcos", "exp"
        eta_env: float = 0.10,
        lambda_att: float = 0.93,
        theta0: float = float(np.pi / 9.0),
        gamma0: float = float(np.pi / 8.0),
        early_frac: float = 0.25,
        eps_dither: float = 0.10,
        eps_dither_early: float = 0.06,
        delta_c: float = 0.10,
        chi0: float = 0.19,
        interleave_passes: bool = True,
        offline_U: Optional[np.ndarray] = None,
    ) -> None:
        """Initialize the Dual-Prime TriMix-Early2CH feature map class.

        Args:
            n_qubits (int): number of qubits
            Q (Optional[int], optional): logical upload capacity per layer/pass. Defaults to n_qubits.
            k_offsets_A (int, optional): number of CZ offset classes in A-mixer. Defaults to 3.
            k_offsets_C (int, optional): number of Ising offset classes in C-layer. Defaults to 3.
            prefilter_mode (str, optional): "DCT" (default), "HAD" (Walsh-Hadamard if W is power of 2), or "OFFLINE" (use offline_U). Defaults to "DCT".
            envelope (str, optional): spectral envelope family: "flat", "raisedcos", or "exp". Defaults to "raisedcos".
            eta_env (float, optional): envelope strength. Defaults to 0.10.
            lambda_att (float, optional): depth attenuation factor per layer. Defaults to 0.93.
            theta0 (float, optional): base XY mixer strength. Defaults to pi/9.
            gamma0 (float, optional): base Ising mixer strength. Defaults to pi/8.
            early_frac (float, optional): fraction of early layers for extra channel. Defaults to 0.25.
            eps_dither (float, optional): main micro-dither magnitude. Defaults to 0.10.
            eps_dither_early (float, optional): early-channel micro-dither magnitude. Defaults to 0.06.
            delta_c (float, optional): C-layer chirp scale. Defaults to 0.10.
            chi0 (float, optional): RX wrapper base amplitude for C-blocks. Defaults to 0.19.
            interleave_passes (bool, optional): interleave X/Y blocks layerwise if True; else sequential. Defaults to True.
            offline_U (Optional[np.ndarray], optional): fixed offline linear transform (Mode B) applied when prefilter_mode=="OFFLINE"; must be square W×W per active window. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.Q: int = int(Q) if Q is not None else int(n_qubits)
        self.k_offsets_A: int = int(max(0, k_offsets_A))
        self.k_offsets_C: int = int(max(0, k_offsets_C))
        self.prefilter_mode: str = str(prefilter_mode).upper()
        self.envelope: str = str(envelope).lower()
        self.eta_env: float = float(eta_env)
        self.lambda_att: float = float(lambda_att)
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.early_frac: float = float(early_frac)
        self.eps_dither: float = float(eps_dither)
        self.eps_dither_early: float = float(eps_dither_early)
        self.delta_c: float = float(delta_c)
        self.chi0: float = float(chi0)
        self.interleave_passes: bool = bool(interleave_passes)
        self.offline_U: Optional[np.ndarray] = None if offline_U is None else np.array(offline_U, dtype=float)

        # Fixed constants
        self._phi_g: float = (1.0 + math.sqrt(5.0)) / 2.0
        self._phi_max_Z: float = 0.9
        self._phi_max_X: float = 0.9 / self._phi_g
        self._sign_prime_main: int = 97
        self._sign_prime_early: int = 131
        self._m_seed_default: int = 6  # seeds for dual-prime engine (reduced to 4 for very small W)

        # precomputed prime table (p ≡ 1 mod 4)
        self._prime_table: List[int] = [
            13, 17, 29, 37, 41, 53, 61, 73, 89, 97, 101, 109, 113, 149, 157, 173,
            181, 193, 197, 229, 233, 241, 257, 269, 277, 281, 293, 313, 337, 349,
            353, 373, 389, 401, 409, 421, 433, 449, 461, 509, 521, 557, 569, 577,
        ]

        # sliding steps ν_X, ν_Y (coprime with Q and distinct if possible)
        self._nu_X, self._nu_Y = self._pick_coprime_steps(self.Q)

        # cache for dual-prime components per (pass_char, W)
        self._prime_cache: Dict[Tuple[str, int], Tuple[int, int, List[int], List[int]]] = {}

    # ----------------------- Number-theoretic helpers -----------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _coprime(self, a: int, b: int) -> bool:
        return self._gcd(a, b) == 1

    def _pick_coprime_steps(self, Q: int) -> Tuple[int, int]:
        candidates = [1, 2, 3, 5, 7, 9, 11]
        steps = [c for c in candidates if self._coprime(c, Q)]
        if not steps:
            return 1, 1
        if len(steps) == 1:
            return steps[0], steps[0]
        return steps[0], steps[1]

    @staticmethod
    def _frac(v: float) -> float:
        return v - math.floor(v)

    @staticmethod
    def _legendre_symbol(a: int, p: int) -> int:
        a %= p
        if a == 0:
            return 0
        val = pow(a, (p - 1) // 2, p)
        return 1 if val == 1 else -1

    def _factorize(self, n: int) -> List[int]:
        fac = []
        x = n
        d = 2
        while d * d <= x:
            if x % d == 0:
                fac.append(d)
                while x % d == 0:
                    x //= d
            d += 1 if d == 2 else 2
        if x > 1:
            fac.append(x)
        return fac

    def _primitive_root(self, p: int) -> int:
        # Find generator of Z_p^*
        phi = p - 1
        factors = self._factorize(phi)
        for g in range(2, p - 1):
            ok = True
            for q in factors:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2

    def _choose_prime_and_seeds(self, W: int, pass_char: str) -> Tuple[int, int, List[int], List[int]]:
        key = (pass_char, W)
        if key in self._prime_cache:
            return self._prime_cache[key]
        # pick smallest p ≡ 1 mod 4 with p > 8W
        bound = max(17, 8 * max(1, W) + 1)
        p = None
        for cand in self._prime_table:
            if cand > bound and cand % 4 == 1:
                p = cand
                break
        if p is None:
            # fallback: pick a simple large-ish prime
            p = 577
        r = self._primitive_root(p)
        # seeds evenly spaced
        m_seed = self._m_seed_default if W >= 8 else max(4, min(self._m_seed_default, W - 1))
        seeds = []
        for j in range(1, m_seed + 1):
            s = int(math.floor(j * p / m_seed)) % p
            if s != 0:
                seeds.append(s)
        # partition by QR/NQR
        A0, C0 = [], []
        for s in seeds:
            ls = self._legendre_symbol(s, p)
            if ls == 1:
                A0.append(s)
            elif ls == -1:
                C0.append(s)
        if not A0:
            A0 = seeds[: max(1, len(seeds) // 2)]
        if not C0:
            C0 = seeds[max(1, len(seeds) // 2) :]
        self._prime_cache[key] = (p, r, A0, C0)
        return p, r, A0, C0

    def _delta_set_for_W(self, W: int) -> List[int]:
        base = [1, 2, 3, 5, 7, 9, 11]
        ds = [d for d in base if 0 < d < W and self._coprime(d, W)]
        if not ds:
            ds = [1]
        return ds

    def _dual_prime_offsets(self, W: int, ell: int, k: int, pass_char: str, which: str) -> List[int]:
        # which in {"A", "C"}
        if W <= 1 or k <= 0:
            return []
        p, r, A0, C0 = self._choose_prime_and_seeds(W, pass_char)
        deltas = self._delta_set_for_W(W)
        delta = deltas[ell % len(deltas)]
        base = pow(r, ell, p)
        seeds = A0 if which == "A" else C0
        out: List[int] = []
        seen = set()
        for a in seeds:
            # four combinations ±base*a ± ell*delta
            for s1 in (1, -1):
                for s2 in (1, -1):
                    val = (s1 * base * a + s2 * ell * delta) % p
                    off = int(val % W)
                    if off == 0:
                        continue
                    if off not in seen:
                        seen.add(off)
                        out.append(off)
                        if len(out) >= k:
                            return out
        # pad deterministically with arithmetic offsets if needed
        return self._arith_offsets(W=W, ell=ell, k=k - len(out), base_step=1) + out

    def _arith_offsets(self, W: int, ell: int, k: int, base_step: int) -> List[int]:
        if W <= 1 or k <= 0:
            return []
        s = base_step if self._coprime(base_step, W) else 1
        deltas = self._delta_set_for_W(W)
        delta = deltas[ell % len(deltas)]
        out: List[int] = []
        seen = set()
        for a in range(1, W):
            cand1 = (a + ell * s + ell * delta) % W
            cand2 = (a - ell * s - ell * delta) % W
            for o in (cand1, cand2):
                if o != 0 and o not in seen:
                    seen.add(o)
                    out.append(int(o))
                    if len(out) >= k:
                        return out
        return out

    # ----------------------- Prefilter and envelope -----------------------
    def _envelope(self, W: int) -> np.ndarray:
        if W <= 0:
            return np.array([], dtype=float)
        if self.envelope == "flat" or W == 1:
            return np.ones(W, dtype=float)
        g = np.linspace(0.0, 1.0, W, dtype=float)
        if self.envelope == "raisedcos":
            # 1 + eta * 0.5 * (1 - cos(2π k/(W-1)))
            if W > 1:
                t = np.linspace(0.0, 1.0, W)
                rc = 0.5 * (1.0 - np.cos(2.0 * np.pi * t))
                return 1.0 + self.eta_env * rc
            return np.ones(W, dtype=float)
        # exponential roll-off (monotone, positive)
        # scale so envelope in [1, 1 + eta]
        if W > 1:
            k = np.arange(W, dtype=float)
            base = 1.0 - np.exp(-3.0 * (k / (W - 1 + 1e-9)))
            base = base / (base.max() + 1e-12)
            return 1.0 + self.eta_env * base
        return np.ones(W, dtype=float)

    def _hadamard_matrix(self, W: int) -> Optional[np.ndarray]:
        if W <= 0:
            return None
        if (W & (W - 1)) != 0:
            return None
        H = np.array([[1.0]])
        m = 1
        while m < W:
            H = np.block([[H, H], [H, -H]])
            m *= 2
        return H / math.sqrt(W)

    def _dct2_matrix(self, W: int) -> np.ndarray:
        k = np.arange(W)[:, None]
        n = np.arange(W)[None, :]
        M = np.sqrt(2.0 / W) * np.cos(np.pi / W * (n + 0.5) * k)
        M[0, :] = 1.0 / math.sqrt(W)
        return M

    def _apply_prefilter(self, x_slice: np.ndarray, pass_char: str) -> np.ndarray:
        W = int(x_slice.shape[0])
        if W == 0:
            return x_slice
        env = self._envelope(W)
        z = x_slice.astype(float) * env
        mode = self.prefilter_mode
        if mode == "OFFLINE" and self.offline_U is not None and self.offline_U.shape == (W, W):
            return self.offline_U @ z
        if mode == "HAD":
            H = self._hadamard_matrix(W)
            if H is not None:
                return H @ z
            # fallback to identity if not power of 2
            return z
        # default DCT-II
        M = self._dct2_matrix(W)
        return M @ z

    # ----------------------- Mixers and permutations -----------------------
    def _b_class(self, s: int) -> float:
        p = 97
        if s % p == 0:
            return 1.0
        val = pow(s % p, (p - 1) // 2, p)
        return 1.0 if val == 1 else (1.0 / math.sqrt(2.0))

    def _chirp(self, s: int, ell: int) -> float:
        return 2.0 * self._frac(s * math.sqrt(2.0) + ell * math.sqrt(3.0)) - 1.0

    def _apply_H(self, wires_map: List[int]) -> None:
        for w in wires_map:
            qml.H(wires=w)

    def _apply_A_mixer(self, wires_map: List[int], offsets: List[int]) -> None:
        W = len(wires_map)
        if W < 2:
            return
        for s in offsets:
            for j in range(W):
                a = wires_map[j]
                b = wires_map[(j + s) % W]
                if a == b:
                    continue
                qml.CZ(wires=(a, b))

    def _apply_B_mixer(self, wires_map: List[int], theta: float, ell: int) -> None:
        W = len(wires_map)
        if W < 2 or abs(theta) < 1e-12:
            return
        step = 1 if (ell % 2 == 0) else 2
        if not self._coprime(step, W) and W > 2:
            step = 1
        for start in [0, 1]:
            for j in range(start, W, 2):
                a = wires_map[j]
                b = wires_map[(j + step) % W]
                if a == b:
                    continue
                qml.IsingXY(phi=theta, wires=(a, b))

    def _apply_C_layer_budgeted(self, wires_map: List[int], offsets: List[int], gamma0_scaled: float, ell: int) -> None:
        W = len(wires_map)
        if W < 2 or (len(offsets) == 0):
            return
        # wrappers
        for j_local, w in enumerate(wires_map):
            chi = self.chi0 * 2.0 * np.pi * self._frac(j_local / self._phi_g)
            if abs(chi) > 1e-12:
                qml.RX(phi=chi, wires=w)
        # phase budget
        phi_budget = 2.0 * gamma0_scaled
        weights = []
        for s in offsets:
            w_s = self._b_class(s) * (1.0 + self.delta_c * self._chirp(s, ell))
            weights.append(w_s)
        sum_abs = sum(abs(wi) for wi in weights) + 1e-12
        is_even = (ell % 2 == 0)
        for s, w_s in zip(offsets, weights):
            base_phi = phi_budget * (w_s / sum_abs)
            if is_even:
                phi = math.copysign(min(abs(base_phi), self._phi_max_Z), base_phi)
                for j in range(W):
                    a = wires_map[j]
                    b = wires_map[(j + s) % W]
                    if a == b:
                        continue
                    qml.IsingZZ(phi=phi, wires=(a, b))
            else:
                phi = math.copysign(min(abs(base_phi), self._phi_max_X), base_phi)
                for j in range(W):
                    a = wires_map[j]
                    b = wires_map[(j + s) % W]
                    if a == b:
                        continue
                    qml.IsingXX(phi=phi, wires=(a, b))

    def _units_mod(self, W: int) -> List[int]:
        return [u for u in range(1, max(2, W)) if self._coprime(u, W)]

    def _pack_permutation(self, W: int, ell: int, pass_char: str) -> Tuple[List[int], int]:
        # sliding pack offset in physical register of size n_qubits
        Q_pack = self.n_qubits
        nu = self._nu_X if pass_char == 'X' else self._nu_Y
        o_pack = (nu * ell) % Q_pack
        # intra-window affine permutation σ(t) = a t + b mod W
        units = self._units_mod(W)
        if not units:
            perm = list(range(W))
        else:
            idx = (ell + (0 if pass_char == 'X' else 1)) % len(units)
            a = units[idx]
            b = (ell * (1 if pass_char == 'X' else 2)) % W
            perm = [int((a * t + b) % W) for t in range(W)]
        return perm, o_pack

    # ----------------------- Embedding scales -----------------------
    def _embedding_scales(self, f: int, pass_char: str) -> Tuple[float, float, float]:
        if pass_char == 'X':
            alpha = (np.pi / 2.0) * (0.8 + 0.4 * self._frac(f * math.sqrt(2.0)))
            beta = (np.pi) * (0.8 + 0.4 * self._frac(f * math.sqrt(3.0)))
            alpha_early = 0.25 * np.pi / math.sqrt(6.0)
        else:
            alpha = (np.pi / math.sqrt(2.0)) * (0.8 + 0.4 * self._frac(f * math.sqrt(5.0)))
            beta = (np.pi / math.sqrt(3.0)) * (0.8 + 0.4 * self._frac(f * math.sqrt(7.0)))
            alpha_early = 0.25 * np.pi / math.sqrt(5.0)
        return float(alpha), float(beta), float(alpha_early)

    # ----------------------- Main feature map -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).ravel()
        F = int(x.shape[0])
        if F == 0:
            return
        W_base = max(1, min(self.Q, self.n_qubits))
        L_X = int(math.ceil(F / W_base))
        L_Y = int(math.ceil(F / W_base))

        def run_block(pass_char: str, ell: int, Lp: int) -> None:
            # ell: 0-based layer index
            base_idx = ell * W_base
            if base_idx >= F:
                return
            W_active = min(W_base, F - base_idx)
            idxs = np.arange(base_idx, base_idx + W_active, dtype=int)
            x_slice = x[idxs]
            # prefilter
            y = self._apply_prefilter(x_slice=x_slice, pass_char=pass_char)
            # pack and permute
            perm, o_pack = self._pack_permutation(W=W_active, ell=ell, pass_char=pass_char)
            wires_map = [int((o_pack + perm[t]) % self.n_qubits) for t in range(W_active)]
            # embeddings
            E = int(math.ceil(self.early_frac * Lp)) if Lp > 0 else 0
            early_scale = (1.0 - (ell / float(E))) if (E > 0 and ell < E) else 0.0
            for t_local, f_global in enumerate(idxs.tolist()):
                w = wires_map[t_local]
                y_f = float(y[perm[t_local]])
                alpha, beta, alpha_early = self._embedding_scales(f=f_global, pass_char=pass_char)
                # Legendre-based micro-dither (deterministic)
                s_main_z = 1 if self._legendre_symbol(f_global + 1, self._sign_prime_main) >= 0 else -1
                s_main_r = 1 if self._legendre_symbol(f_global + 17, self._sign_prime_main) >= 0 else -1
                s_early = 1 if self._legendre_symbol(f_global + 7, self._sign_prime_early) >= 0 else -1
                dz = 1.0 + self.eps_dither * s_main_z
                dr = 1.0 + self.eps_dither * s_main_r
                de = 1.0 + self.eps_dither_early * s_early
                # Upload order: RZ then main axis; early extra channel tapered
                qml.RZ(phi=beta * y_f * dz, wires=w)
                if pass_char == 'X':
                    qml.RX(phi=alpha * y_f * dr, wires=w)
                    if early_scale > 0.0:
                        qml.RY(phi=(alpha_early * early_scale) * y_f * de, wires=w)
                else:
                    qml.RY(phi=alpha * y_f * dr, wires=w)
                    if early_scale > 0.0:
                        qml.RX(phi=(alpha_early * early_scale) * y_f * de, wires=w)
            # Mixers (TriMix): U_A -> H -> U_B -> H -> U_C -> H
            offs_A = self._dual_prime_offsets(W=W_active, ell=ell + 1, k=self.k_offsets_A, pass_char=pass_char, which="A")
            offs_C = self._dual_prime_offsets(W=W_active, ell=ell + 1, k=self.k_offsets_C, pass_char=pass_char, which="C")
            # attenuation and adaptivity
            s_adapt = 1.0  # with strict upload, k_ell == W_active => sqrt(W_active/W_active) = 1
            theta_ell = self.theta0 * (self.lambda_att ** (ell)) * s_adapt
            gamma_scaled = self.gamma0 * (self.lambda_att ** (ell)) * s_adapt
            # U_A
            self._apply_A_mixer(wires_map=wires_map, offsets=offs_A)
            # H
            self._apply_H(wires_map)
            # U_B
            self._apply_B_mixer(wires_map=wires_map, theta=theta_ell, ell=ell)
            # H
            self._apply_H(wires_map)
            # U_C (budgeted, axis alternation)
            self._apply_C_layer_budgeted(wires_map=wires_map, offsets=offs_C, gamma0_scaled=gamma_scaled, ell=ell)
            # H
            self._apply_H(wires_map)

        if self.interleave_passes:
            L_max = max(L_X, L_Y)
            for ell in range(L_max):
                if ell < L_X:
                    run_block('X', ell, L_X)
                if ell < L_Y:
                    run_block('Y', ell, L_Y)
        else:
            for ell in range(L_X):
                run_block('X', ell, L_X)
            for ell in range(L_Y):
                run_block('Y', ell, L_Y)
