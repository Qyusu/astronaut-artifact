import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple


class QRNQRSeededTriMix2CHRefined(BaseFeatureMap):
    """QR/NQR-Seeded Dual-Axis TriMix-2CH (SlidingPack + Δ-Cycle + φ-Clamp) — Refined.

    Device-agnostic feature map with deterministic prefiltering, dual-axis uploads, and
    QR/NQR drifted expander offsets. All angles are linear in the (prefiltered) input.

    Args:
        n_qubits (int): number of qubits on the device
        W (int | None): logical window width (device-agnostic). If None, a robust default is used.
        L_X (int): number of TriMix blocks for X-pass
        L_Y (int): number of TriMix blocks for Y-pass
        k_max (int): cap for the number of distinct two-local offsets per A/C mixer
        prefilter (str): 'dct' (default) or 'hadamard' for orthonormal spectral prefilter
        eta (float): envelope strength for D_env (linear, invertible prefilter)
        lambda_att (float): layer depth attenuation factor
        chi0 (float): RX-wrapper base amplitude coefficient
    """

    def __init__(
        self,
        n_qubits: int,
        W: int | None = None,
        L_X: int = 2,
        L_Y: int = 2,
        k_max: int = 3,
        prefilter: str = "dct",
        eta: float = 0.1,
        lambda_att: float = 0.93,
        chi0: float = 0.19,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        # logical window independent of physical qubits; default chosen to be expressive yet stable
        self.W: int = 32 if W is None else int(W)
        self.L_X: int = int(L_X)
        self.L_Y: int = int(L_Y)
        self.k_max: int = int(k_max)
        self.prefilter: str = prefilter.lower()
        self.eta: float = float(eta)
        self.lambda_att: float = float(lambda_att)
        self.chi0: float = float(chi0)

        # non-essential design constants (fixed)
        self._phi_max_Z: float = 0.9
        self._phi_max_X: float = 0.9 / ((1 + math.sqrt(5.0)) / 2.0)
        self._gamma0: float = math.pi / 8.0
        self._theta0: float = math.pi / 9.0
        self._eps: float = 0.10  # micro-dither (primary)
        self._eps_p: float = 0.06  # micro-dither (secondary)
        self._delta_c: float = 0.10  # parity chirp strength
        # sliding-pack base increments (made coprime to Q_log at runtime)
        self._nu_X_base: int = 7
        self._nu_Y_base: int = 11
        # Jacobi/Legendre primes for deterministic signs and edge classes
        self._P_Z: int = 29
        self._P_R: int = 31
        self._P_A: int = 37
        self._P_edge: int = 41
        # seed set downsample factor
        self._M_seed: int = 11
        # Δ_set: choose small integers coprime with W; pick first three
        self._Delta_set: List[int] = self._make_delta_set(self.W, target_len=3)

    # ------------------------ helpers (math/number theory) ------------------------
    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)

    @staticmethod
    def _is_prime(p: int) -> bool:
        if p < 2:
            return False
        if p % 2 == 0:
            return p == 2
        r = int(p ** 0.5)
        for q in range(3, r + 1, 2):
            if p % q == 0:
                return False
        return True

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _next_prime_cond(self, lb: int, W: int) -> int:
        p = max(3, lb + 1)
        if p % 2 == 0:
            p += 1
        while True:
            if self._is_prime(p) and p % 4 == 1 and self._gcd(p, W) == 1:
                return p
            p += 2

    @staticmethod
    def _prime_factors(n: int) -> List[int]:
        tmp = n
        fac = []
        d = 2
        while d * d <= tmp:
            if tmp % d == 0:
                fac.append(d)
                while tmp % d == 0:
                    tmp //= d
            d += 1 if d == 2 else 2  # 2 then odds
        if tmp > 1:
            fac.append(tmp)
        return fac

    def _primitive_root(self, p: int) -> int:
        phi = p - 1
        fac = self._prime_factors(phi)
        for g in range(2, p):
            ok = True
            for q in fac:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2

    @staticmethod
    def _legendre_symbol(a: int, p: int) -> int:
        a_mod = a % p
        if a_mod == 0:
            return 0
        val = pow(a_mod, (p - 1) // 2, p)
        # returns 1 or p-1
        return 1 if val == 1 else -1

    def _make_delta_set(self, W: int, target_len: int = 3) -> List[int]:
        candidates = [1, 2, 3, 5, 7, 9, 11, 13]
        out = []
        for d in candidates:
            if self._gcd(d, W) == 1:
                out.append(d)
            if len(out) >= target_len:
                break
        if not out:
            out = [1]
        return out

    # ------------------------ helpers (prefilter) ------------------------
    def _hadamard_ortho(self, n: int) -> np.ndarray:
        # fall back to DCT if n not power of 2
        if n and (n & (n - 1)) == 0:
            # Sylvester Hadamard construction
            H = np.array([[1.0]])
            while H.shape[0] < n:
                H = np.block([[H, H], [H, -H]])
            return H / math.sqrt(n)
        return self._dct2_ortho(n)

    def _dct2_ortho(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, 0))
        k = np.arange(n).reshape(1, -1)
        t = (np.arange(n) + 0.5).reshape(-1, 1)
        M = np.cos((math.pi / n) * t @ k)
        M *= math.sqrt(2.0 / n)
        M[:, 0] *= 1.0 / math.sqrt(2.0)
        return M

    def _prefilter_block(self, x_block: np.ndarray) -> np.ndarray:
        n = x_block.shape[0]
        # linear, invertible prefilter: y = U * D * x
        if self.prefilter == "hadamard":
            U = self._hadamard_ortho(n)
        else:
            U = self._dct2_ortho(n)
        if n > 1:
            g = np.cos(np.linspace(0.0, math.pi, n))
        else:
            g = np.array([1.0])
        D = 1.0 + self.eta * g
        return U @ (D * x_block)

    # ------------------------ helpers (angles and seeds) ------------------------
    def _alpha_beta_scales(self, f: int) -> Tuple[float, float, float, float]:
        frac = self._frac
        aX = (math.pi / 2.0) * (0.8 + 0.4 * frac(f * math.sqrt(2.0)))
        bX = (math.pi) * (0.8 + 0.4 * frac(f * math.sqrt(3.0)))
        aY = (math.pi / math.sqrt(2.0)) * (0.8 + 0.4 * frac(f * math.sqrt(5.0)))
        bY = (math.pi / math.sqrt(3.0)) * (0.8 + 0.4 * frac(f * math.sqrt(7.0)))
        return aX, bX, aY, bY

    def _extra_channel_scales(self) -> Tuple[float, float]:
        return (math.pi / math.sqrt(5.0), math.pi / math.sqrt(6.0))

    def _select_p0_and_seeds(self, F: int, W: int) -> Tuple[int, int, List[int], List[int]]:
        p0 = self._next_prime_cond(max(F, 4 * W), W)
        r = self._primitive_root(p0)
        # QR and NQR sets
        residues = set()
        for a in range(1, p0):
            residues.add((a * a) % p0)
        nonres = set(range(1, p0)) - residues
        QR = sorted(residues)
        NQR = sorted(nonres)
        stride = max(1, len(QR) // self._M_seed)
        A0 = QR[::stride]
        C0 = NQR[::stride]
        if len(A0) < self.k_max:
            A0 = QR[: max(self.k_max, len(QR))]
        if len(C0) < self.k_max:
            C0 = NQR[: max(self.k_max, len(NQR))]
        return p0, r, A0, C0

    def _offset_set(self, seeds: List[int], p0: int, r: int, W: int, m: int, ell: int, Delta: int, k_max: int) -> List[int]:
        # bidirectional multiplicative drift with Δ-cycle
        r_pow = pow(r, ell, p0)
        r_inv = pow(r_pow, -1, p0)
        cand = []
        for a in seeds:
            c1 = (r_pow * a + ell * Delta) % p0
            c2 = (r_inv * a - ell * Delta) % p0
            cand.extend([c1, c2])
        # project mod-W, drop zero, dedup order-preserving
        seen = set()
        S = []
        for c in cand:
            sW = int(c % W)
            if sW == 0:
                continue
            sM = sW % m
            if sM == 0 or sM in seen:
                continue
            seen.add(sM)
            S.append(sM)
            if len(S) >= k_max:
                break
        return S

    def _b_class(self, s: int) -> float:
        # deterministic edge class scaling 1 or 1/sqrt(2)
        sym = self._legendre_symbol(s, self._P_edge)
        return 1.0 if sym >= 0 else (1.0 / math.sqrt(2.0))

    def _chirp(self, s: int, ell: int) -> float:
        val = self._frac(s * math.sqrt(2.0) + ell * math.sqrt(3.0))
        return 2.0 * val - 1.0

    def _pick_coprime(self, base: int, mod: int) -> int:
        v = max(1, int(base))
        while self._gcd(v, mod) != 1:
            v += 1
        return v

    def _sigma_perm(self, m: int, ell: int, pass_idx: int) -> List[int]:
        # affine permutation t -> (a t + b) mod m with gcd(a,m)=1
        # choose a from small coprime set cyclically
        coprimes = [a for a in range(1, max(2, m)) if self._gcd(a, m) == 1]
        if not coprimes:
            return list(range(m))
        a = coprimes[(ell + pass_idx) % len(coprimes)]
        b = (2 * ell + 3 * pass_idx) % max(1, m)
        return [int((a * t + b) % m) for t in range(m)]

    # ------------------------ mixers ------------------------
    def _apply_A_expander(self, block_wires: List[int], offsets: List[int]) -> None:
        m = len(block_wires)
        if m < 2:
            return
        for s in offsets:
            for j in range(m):
                t = (j + s) % m
                if j < t:  # avoid duplicates
                    qml.CZ(wires=[block_wires[j], block_wires[t]])

    def _apply_B_xy_brickwork(self, block_wires: List[int], theta: float) -> None:
        m = len(block_wires)
        if m < 2:
            return
        # even-odd pairs
        for j in range(0, m - 1, 2):
            qml.IsingXX(phi=theta, wires=[block_wires[j], block_wires[j + 1]])
        # odd-even pairs
        for j in range(1, m - 1, 2):
            qml.IsingXX(phi=theta, wires=[block_wires[j], block_wires[j + 1]])

    def _apply_C_mixer(self, block_wires: List[int], offsets: List[int], gamma_eff: float, ell: int, is_xx: bool) -> None:
        m = len(block_wires)
        if m < 2 or len(offsets) == 0:
            return
        # RX wrappers
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        chis = [self.chi0 * 2.0 * math.pi * self._frac(j / phi) for j in range(m)]
        for j, w in enumerate(block_wires):
            qml.RX(phi=chis[j], wires=w)
        if is_xx:
            for w in block_wires:
                qml.Hadamard(wires=w)
        # ZZ basis interactions with φ clamp
        for s in offsets:
            b = self._b_class(s)
            phi_s = (2.0 * gamma_eff / (phi if is_xx else 1.0)) * b
            phi_s *= (1.0 + self._delta_c * self._chirp(s, ell))
            phi_s = min(phi_s, self._phi_max_X if is_xx else self._phi_max_Z)
            for j in range(m):
                t = (j + s) % m
                if j < t:
                    qml.IsingZZ(phi=phi_s, wires=[block_wires[j], block_wires[t]])
        if is_xx:
            for w in block_wires:
                qml.Hadamard(wires=w)
        # inverse wrappers
        for j, w in enumerate(block_wires):
            qml.RX(phi=-chis[j], wires=w)

    # ------------------------ main circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample (80 dims after PCA), values in [0,1].

        Args:
            x (np.ndarray): input data shape is (F,).
        """
        F = int(x.shape[0])
        m = int(min(self.n_qubits, self.W))
        if m <= 0:
            return

        # precompute QR/NQR seeds for current logical settings
        p0, r, A0, C0 = self._select_p0_and_seeds(F, self.W)
        Delta_list = self._Delta_set if len(self._Delta_set) > 0 else [1]

        # per-pass settings
        passes = [("X", self.L_X, 0), ("Y", self.L_Y, 1)]  # (name, depth, pass_idx)

        # scales for extra channels
        aX_p, aY_p = self._extra_channel_scales()

        # block wires we operate on (contiguous subset)
        block_wires = list(range(m))

        for P_name, Lp, pidx in passes:
            if Lp <= 0:
                continue
            # Q_log = F; choose coprime increments
            Q_log = F
            nu_base = self._nu_X_base if P_name == "X" else self._nu_Y_base
            nu_P = self._pick_coprime(nu_base, Q_log)
            # starting offset differs per pass to diversify slices
            o0 = 0 if P_name == "X" else (Q_log // 2)

            for ell in range(1, Lp + 1):
                # select logical slice indices and prefilter
                o = (o0 + nu_P * ell) % Q_log
                idxs = [(o + t) % Q_log for t in range(m)]
                x_slice = x[idxs]
                y = self._prefilter_block(x_slice)

                # skip-upload embedding on logical wires (no duplication inside slice)
                for j in range(m):
                    w = block_wires[j]
                    f_global = idxs[j]
                    yj = float(y[j])
                    # deterministic micro-dither signs using Legendre symbols
                    sZ = self._legendre_symbol(f_global + 1, self._P_Z)
                    sR = self._legendre_symbol(f_global + 1, self._P_R)
                    sA = self._legendre_symbol(f_global + 1, self._P_A)
                    aX, bX, aY, bY = self._alpha_beta_scales(f_global)
                    if P_name == "X":
                        qml.RZ(phi=bX * (1.0 + self._eps * sZ) * yj, wires=w)
                        qml.RX(phi=aX * (1.0 + self._eps * sR) * yj, wires=w)
                        qml.RY(phi=aX_p * (1.0 + self._eps_p * sA) * yj, wires=w)
                    else:
                        qml.RZ(phi=bY * (1.0 + self._eps * sZ) * yj, wires=w)
                        qml.RY(phi=aY * (1.0 + self._eps * sR) * yj, wires=w)
                        qml.RX(phi=aY_p * (1.0 + self._eps_p * sA) * yj, wires=w)
                    # fixed Clifford scrambler
                    if j % 2 == 0:
                        qml.S(wires=w)
                    else:
                        qml.PhaseShift(phi=math.pi / 4.0, wires=w)

                # in-block affine permutation σ_P(ℓ)
                sigma = self._sigma_perm(m, ell, pidx)
                permuted = [block_wires[sigma[t]] for t in range(m)]
                qml.Permute(permutation=permuted, wires=block_wires)

                # depth attenuation and adaptivity normalized by W
                s_factor = math.sqrt(m / max(1, self.W))
                gamma_ell = self._gamma0 * (self.lambda_att ** (ell - 1)) * s_factor
                theta_ell = self._theta0 * (self.lambda_att ** (ell - 1)) * s_factor

                # build offset sets via QR/NQR drift + Δ-cycle
                Delta = Delta_list[ell % len(Delta_list)]
                S_A = self._offset_set(A0, p0, r, self.W, m, ell, Delta, self.k_max)
                S_C = self._offset_set(C0, p0, r, self.W, m, ell, Delta, self.k_max)

                # TriMix block: A -> H -> B -> H -> C -> H
                self._apply_A_expander(block_wires, S_A)
                for w in block_wires:
                    qml.Hadamard(wires=w)
                self._apply_B_xy_brickwork(block_wires, theta_ell)
                for w in block_wires:
                    qml.Hadamard(wires=w)
                # alternate C mixer types by layer parity: even->ZZ, odd->XX
                is_xx = (ell % 2 == 1)
                self._apply_C_mixer(block_wires, S_C, gamma_ell, ell, is_xx=is_xx)
                for w in block_wires:
                    qml.Hadamard(wires=w)

                # inverse permutation (bring wires back)
                inv = [0] * m
                for t, s in enumerate(sigma):
                    inv[s] = t
                inv_perm = [block_wires[inv[t]] for t in range(m)]
                qml.Permute(permutation=inv_perm, wires=block_wires)
