import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple


class AxisTripletTriMix2CHRefinedV2(BaseFeatureMap):
    """Axis-Triplet TriMix-2CH (ZZ / XX / YY by Layer, Pass-Specific SlidingPack, QR-Seeds Δ-Cycle) — Refined v2.

    Deterministic, device-agnostic feature map with linear prefiltering, per-block
    spectral scaling to bound angles, dual-channel single-qubit uploads, and axis-triplet
    two-local mixers. Offsets use QR/NQR seeds with linear modular stepping and a short
    repeat-avoid horizon. All angles are linear functions of the (prefiltered, scaled) input.

    Args:
        n_qubits (int): number of qubits
        W (int | None): logical window width (<= F). If None, defaults to 32.
        L_X (int): number of TriMix blocks for X-pass
        L_Y (int): number of TriMix blocks for Y-pass
        k_max (int): max number of distinct offsets per A/C mixer
        prefilter (str): 'auto' (alternate DCT/Hadamard), 'dct', or 'hadamard'
        eta (float): envelope strength for D_env (linear, invertible)
        lambda_att (float): depth attenuation factor
        chi0 (float): RX-wrapper base amplitude
    """

    def __init__(
        self,
        n_qubits: int,
        W: int | None = None,
        L_X: int = 2,
        L_Y: int = 2,
        k_max: int = 3,
        prefilter: str = "auto",
        eta: float = 0.1,
        lambda_att: float = 0.93,
        chi0: float = 0.19,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.W: int = 32 if W is None else int(W)
        self.L_X: int = int(L_X)
        self.L_Y: int = int(L_Y)
        self.k_max: int = int(k_max)
        self.prefilter: str = prefilter.lower()
        self.eta: float = float(eta)
        self.lambda_att: float = float(lambda_att)
        self.chi0: float = float(chi0)

        # fixed design constants (non-essential, not exposed)
        self._gamma0: float = math.pi / 8.0
        self._theta0: float = math.pi / 9.0
        self._delta_c: float = 0.10  # chirp strength
        self._P_Z: int = 29  # Legendre primes for deterministic signs
        self._P_R: int = 31
        self._P_A: int = 37
        self._P_edge: int = 41
        self._M_seed: int = 11  # QR/NQR downsample factor
        self._nu_X_base: int = 7  # pass-specific sliding increments (coprime to F chosen at runtime)
        self._nu_Y_base: int = 11
        self._Delta_set_base: List[int] = [1, 2, 3]  # small coprime-with-m set filtered at runtime
        self._repeat_horizon: int = 2  # layers to avoid immediate repeats in offsets
        # upload multipliers (incommensurate, fixed) and small per-feature arithmetic offsets
        self._alpha0: float = math.pi / 3.5
        self._beta0: float = math.pi / 6.0
        self._alphaX_p: float = math.pi / math.sqrt(5.0)
        self._alphaY_p: float = math.pi / math.sqrt(6.0)
        self._offset_amp: float = 0.03  # small feature-dependent multiplier offset

    # ------------------------ number theory helpers ------------------------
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
            if self._is_prime(p) and (p % 4 == 1) and self._gcd(p, W) == 1:
                return p
            p += 2

    @staticmethod
    def _legendre_symbol(a: int, p: int) -> int:
        a_mod = a % p
        if a_mod == 0:
            return 0
        val = pow(a_mod, (p - 1) // 2, p)
        return 1 if val == 1 else -1

    # ------------------------ prefilter + scaling ------------------------
    def _dct2_ortho(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, 0))
        k = np.arange(n).reshape(1, -1)
        t = (np.arange(n) + 0.5).reshape(-1, 1)
        M = np.cos((math.pi / n) * t @ k)
        M *= math.sqrt(2.0 / n)
        M[:, 0] *= 1.0 / math.sqrt(2.0)
        return M

    def _hadamard_ortho(self, n: int) -> np.ndarray:
        # Use Sylvester when power of 2; otherwise fall back to DCT
        if n and (n & (n - 1)) == 0:
            H = np.array([[1.0]])
            while H.shape[0] < n:
                H = np.block([[H, H], [H, -H]])
            return H / math.sqrt(n)
        return self._dct2_ortho(n)

    def _select_U(self, n: int, mode: str) -> np.ndarray:
        if mode == "hadamard":
            return self._hadamard_ortho(n)
        if mode == "dct":
            return self._dct2_ortho(n)
        # default
        return self._dct2_ortho(n)

    def _prefilter_and_scale(self, x_block: np.ndarray, mode: str) -> Tuple[np.ndarray, float]:
        n = x_block.shape[0]
        U = self._select_U(n, mode)
        if n > 1:
            g = np.cos(np.linspace(0.0, math.pi, n))
        else:
            g = np.array([1.0])
        D = 1.0 + self.eta * g  # positive envelope
        y_raw = U @ (D * x_block)
        # per-block diagonal scaling S_block = s_scale * I to bound |y| <= 1
        abs_U = np.abs(U)
        row_sums = abs_U @ (np.abs(D) * np.ones(n))
        max_row_sum = float(np.max(row_sums)) if n > 0 else 1.0
        s_scale = 1.0 / max(1.0, max_row_sum)
        y = s_scale * y_raw
        return y, s_scale

    # ------------------------ offset selection (QR/NQR + linear stepping) ------------------------
    def _qr_nqr_candidates(self, F: int, m: int) -> Tuple[List[int], List[int]]:
        p0 = self._next_prime_cond(max(F, 4 * max(1, m)), max(1, m))
        # quadratic residues modulo p0
        residues = set((a * a) % p0 for a in range(1, p0))
        nonres = set(range(1, p0)) - residues
        QR = sorted(residues)
        NQR = sorted(nonres)
        stride = max(1, len(QR) // self._M_seed)
        A0 = QR[::stride]
        C0 = NQR[::stride]
        # reduce mod m, drop 0, dedup
        def red_mod(seeds: List[int]) -> List[int]:
            out = []
            seen = set()
            for a in seeds:
                v = a % max(1, m)
                if v == 0 or v in seen:
                    continue
                seen.add(v)
                out.append(int(v))
            return out
        cand_A = red_mod(A0)
        cand_C = red_mod(C0)
        # fallbacks if empty
        if len(cand_A) == 0:
            cand_A = [s for s in range(1, max(1, m))]
        if len(cand_C) == 0:
            cand_C = [s for s in range(1, max(1, m))]
        return cand_A, cand_C

    def _pick_coprime(self, base: int, mod: int) -> int:
        v = max(1, int(base))
        if mod <= 1:
            return 1
        while self._gcd(v, mod) != 1:
            v += 1
        return v

    def _delta_set_for_m(self, m: int) -> List[int]:
        D = []
        for d in self._Delta_set_base:
            if self._gcd(d, max(1, m)) == 1:
                D.append(d)
        if not D:
            D = [1]
        return D

    def _select_offsets(self, candidates: List[int], k_max: int, start_idx: int, stride: int, recent: List[int]) -> Tuple[List[int], int]:
        n = len(candidates)
        if n == 0 or k_max <= 0:
            return [], start_idx
        out = []
        idx = start_idx % n
        tried = 0
        while len(out) < k_max and tried < n:
            s = candidates[idx]
            if (s not in out) and (s not in recent) and s != 0:
                out.append(s)
            idx = (idx + stride) % n
            tried += 1
        return out, idx

    # ------------------------ permutations and mixers ------------------------
    @staticmethod
    def _affine_perm(m: int, a: int, b: int) -> List[int]:
        return [int((a * t + b) % m) for t in range(m)]

    def _sigma_perm(self, m: int, ell: int, pass_idx: int) -> List[int]:
        if m <= 1:
            return list(range(m))
        coprimes = [a for a in range(1, m) if self._gcd(a, m) == 1]
        a = coprimes[(ell + pass_idx) % len(coprimes)]
        b = (2 * ell + 3 * pass_idx) % m
        return self._affine_perm(m, a=a, b=b)

    def _apply_A_expander(self, block_wires: List[int], offsets: List[int]) -> None:
        m = len(block_wires)
        if m < 2:
            return
        for s in offsets:
            for j in range(m):
                t = (j + s) % m
                if j < t:
                    qml.CZ(wires=[block_wires[j], block_wires[t]])

    def _apply_B_brickwork(self, block_wires: List[int], theta: float) -> None:
        m = len(block_wires)
        if m < 2:
            return
        # even-odd
        for j in range(0, m - 1, 2):
            qml.IsingXX(phi=theta, wires=[block_wires[j], block_wires[j + 1]])
        # odd-even
        for j in range(1, m - 1, 2):
            qml.IsingXX(phi=theta, wires=[block_wires[j], block_wires[j + 1]])

    def _b_class(self, s: int) -> float:
        sym = self._legendre_symbol(s, self._P_edge)
        return 1.0 if sym >= 0 else (1.0 / math.sqrt(2.0))

    @staticmethod
    def _chirp(s: int, ell: int) -> float:
        # bounded in [-1,1]
        frac = (s * math.sqrt(2.0) + ell * math.sqrt(3.0)) % 1.0
        return 2.0 * frac - 1.0

    def _apply_C_axis_triplet(self, block_wires: List[int], offsets: List[int], gamma_eff: float, ell: int, phi_max_Z: float, phi_max_XY: float) -> None:
        m = len(block_wires)
        if m < 2 or len(offsets) == 0:
            return
        # RX wrappers to inject mild cross-axis mixing
        phi_g = (1.0 + math.sqrt(5.0)) / 2.0
        chis = [self.chi0 * 2.0 * math.pi * ((j / phi_g) % 1.0) for j in range(m)]
        for j, w in enumerate(block_wires):
            qml.RX(phi=chis[j], wires=w)
        axis_sel = ell % 3  # 0->ZZ, 1->XX, 2->YY
        for s in offsets:
            b = self._b_class(s)
            base = 2.0 * gamma_eff * b * (1.0 + self._delta_c * self._chirp(s, ell))
            if axis_sel == 0:
                phi_s = min(abs(base), phi_max_Z)
                for j in range(m):
                    t = (j + s) % m
                    if j < t:
                        qml.IsingZZ(phi=phi_s, wires=[block_wires[j], block_wires[t]])
            elif axis_sel == 1:
                phi_s = min(abs(base), phi_max_XY)
                for j in range(m):
                    t = (j + s) % m
                    if j < t:
                        qml.IsingXX(phi=phi_s, wires=[block_wires[j], block_wires[t]])
            else:
                phi_s = min(abs(base), phi_max_XY)
                for j in range(m):
                    t = (j + s) % m
                    if j < t:
                        qml.IsingYY(phi=phi_s, wires=[block_wires[j], block_wires[t]])
        # inverse wrappers
        for j, w in enumerate(block_wires):
            qml.RX(phi=-chis[j], wires=w)

    # ------------------------ single-qubit channels ------------------------
    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)

    def _alpha_beta_scales(self, f: int) -> Tuple[float, float, float, float]:
        # incommensurate, with small deterministic offsets per feature
        off = 1.0 + self._offset_amp * self._frac(f / ((1.0 + math.sqrt(5.0)) / 2.0))
        aX = self._alpha0 * off
        bX = self._beta0 * off
        aY = (self._alpha0 / math.sqrt(2.0)) * off
        bY = (self._beta0 / math.sqrt(3.0)) * off
        return aX, bX, aY, bY

    # ------------------------ main circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        F = int(x.shape[0])
        m = int(min(self.n_qubits, self.W))
        if m <= 0:
            return

        # candidates for offsets (QR/NQR reduced mod m)
        cand_A, cand_C = self._qr_nqr_candidates(F=F, m=m)
        stride_A = self._pick_coprime(5, len(cand_A))
        stride_C = self._pick_coprime(7, len(cand_C))
        idxA_X = 0
        idxC_X = 0
        idxA_Y = len(cand_A) // 3  # stagger starts across passes
        idxC_Y = len(cand_C) // 5
        recentA_X: List[int] = []
        recentC_X: List[int] = []
        recentA_Y: List[int] = []
        recentC_Y: List[int] = []
        Delta_list = self._delta_set_for_m(m)

        # block wires to operate on (first m physical wires)
        block_wires = list(range(m))

        # two passes: X then Y
        passes = [("X", self.L_X, 0), ("Y", self.L_Y, 1)]

        for P_name, Lp, pidx in passes:
            if Lp <= 0:
                continue
            # logical packing period set to F; choose coprime step
            Q_log = F
            nu_base = self._nu_X_base if P_name == "X" else self._nu_Y_base
            nu_P = self._pick_coprime(nu_base, Q_log)
            o0 = 0 if P_name == "X" else (Q_log // 2)

            # per-pass offset indices and recent windows
            if P_name == "X":
                idxA, idxC = idxA_X, idxC_X
                recentA, recentC = recentA_X, recentC_X
            else:
                idxA, idxC = idxA_Y, idxC_Y
                recentA, recentC = recentA_Y, recentC_Y

            for ell in range(1, Lp + 1):
                # choose prefilter mode
                if self.prefilter == "auto":
                    pf_mode = "hadamard" if ((ell + pidx) % 2 == 0) else "dct"
                else:
                    pf_mode = self.prefilter

                # sliding window indices
                o = (o0 + nu_P * ell) % Q_log
                idxs = [(o + t) % Q_log for t in range(m)]
                x_slice = x[idxs]
                # prefilter + deterministic block scaling to bound |y| <= 1
                y, s_scale = self._prefilter_and_scale(x_block=x_slice, mode=pf_mode)

                # deterministic φ_max via worst-case bound (uses s_scale)
                s_factor = math.sqrt(m / max(1, self.W))
                gamma_ell = self._gamma0 * (self.lambda_att ** (ell - 1)) * s_factor
                theta_ell = self._theta0 * (self.lambda_att ** (ell - 1)) * s_factor
                max_b = 1.0
                h_max = 1.0  # since chirp in [-1,1]
                phi_upper = 2.0 * gamma_ell * max_b * (1.0 + self._delta_c * h_max) * 1.0  # |y|<=1
                phi_max_Z = min(0.95, 0.9 * phi_upper)
                phi_max_XY = phi_max_Z / 1.3

                # select offsets using linear stepping with Δ-cycle and repeat avoidance
                Delta = Delta_list[ell % len(Delta_list)] if len(Delta_list) > 0 else 1
                kmax = self.k_max
                # A offsets
                idxA = (idxA + Delta) % max(1, len(cand_A))
                S_A, idxA = self._select_offsets(candidates=cand_A, k_max=kmax, start_idx=idxA, stride=stride_A, recent=recentA)
                # C offsets
                idxC = (idxC + 2 * Delta) % max(1, len(cand_C))
                S_C, idxC = self._select_offsets(candidates=cand_C, k_max=kmax, start_idx=idxC, stride=stride_C, recent=recentC)
                # update recent windows
                recentA[:] = (recentA + S_A)[-self._repeat_horizon :]
                recentC[:] = (recentC + S_C)[-self._repeat_horizon :]

                # dual-channel upload per wire (angles linear in y)
                for j in range(m):
                    w = block_wires[j]
                    f_global = idxs[j]
                    yj = float(y[j])
                    aX, bX, aY, bY = self._alpha_beta_scales(f_global)
                    sZ = self._legendre_symbol(f_global + 1, self._P_Z)
                    sR = self._legendre_symbol(f_global + 1, self._P_R)
                    sA = self._legendre_symbol(f_global + 1, self._P_A)
                    if P_name == "X":
                        qml.RZ(phi=bX * sZ * yj, wires=w)
                        qml.RX(phi=aX * sR * yj, wires=w)
                        qml.RY(phi=self._alphaX_p * sA * yj, wires=w)
                    else:
                        qml.RZ(phi=bY * sZ * yj, wires=w)
                        qml.RY(phi=aY * sR * yj, wires=w)
                        qml.RX(phi=self._alphaY_p * sA * yj, wires=w)
                    # fixed scrambler
                    if j % 2 == 0:
                        qml.S(wires=w)
                    else:
                        qml.PhaseShift(phi=math.pi / 4.0, wires=w)

                # in-block affine wire permutation
                sigma = self._sigma_perm(m=m, ell=ell, pass_idx=pidx)
                permuted = [block_wires[sigma[t]] for t in range(m)]
                qml.Permute(permutation=permuted, wires=block_wires)

                # TriMix: A -> H -> B -> H -> C -> H
                self._apply_A_expander(block_wires=block_wires, offsets=S_A)
                for w in block_wires:
                    qml.Hadamard(wires=w)
                self._apply_B_brickwork(block_wires=block_wires, theta=theta_ell)
                for w in block_wires:
                    qml.Hadamard(wires=w)
                self._apply_C_axis_triplet(
                    block_wires=block_wires,
                    offsets=S_C,
                    gamma_eff=gamma_ell,
                    ell=ell,
                    phi_max_Z=phi_max_Z,
                    phi_max_XY=phi_max_XY,
                )
                for w in block_wires:
                    qml.Hadamard(wires=w)

                # inverse permutation to restore original order
                inv = [0] * m
                for t, s in enumerate(sigma):
                    inv[s] = t
                inv_perm = [block_wires[inv[t]] for t in range(m)]
                qml.Permute(permutation=inv_perm, wires=block_wires)

            # persist indices back to pass-specific state
            if P_name == "X":
                idxA_X, idxC_X = idxA, idxC
                recentA_X, recentC_X = recentA, recentC
            else:
                idxA_Y, idxC_Y = idxA, idxC
                recentA_Y, recentC_Y = recentA, recentC
