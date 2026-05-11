import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Tuple, Optional


class TriadCPHMixGFCheckerDyadicDitherFeatureMap(BaseFeatureMap):
    """Triad‑CP HMix (Final) + GF‑Checker Dyadic‑Dither — Explicit Normalization,
    Canonical H_block, and Tiling/Boundary Rules.

    Key design:
    - Linear angles only: theta_{ell,q,A} = c_A(ell) * <c_{r_A}, y_ell>
    - Deterministic preprocessing and mixing via normalized Walsh–Hadamard blocks
    - Canonical codebook (R=128) with coherence safeguard and seeded-QR fallback
    - Dyadic ZZ entanglers with open-boundary policy and optional sparse XY ties

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of layers L. Defaults to 10.
        lambda_scale (float, optional): global encoding strength lambda. Defaults to 0.48.
        epsilon (float, optional): linear dither floor in [0, 0.5). Defaults to 0.06.
        theta0 (float, optional): base two-qubit angle in radians. Defaults to np.pi/12.
        n_block (Optional[int], optional): logical block size for tiling. If None, uses all qubits.
            Defaults to None (single block).
        enable_xy (bool, optional): enable sparse XX+YY ties on layers ell % 8 == 0. Defaults to True.
    """

    # Fixed canonical constants
    _R: int = 128  # codebook rows
    _G1: int = 32  # triad XOR offset for X
    _G2: int = 64  # triad XOR offset for Y
    _TILE_OFS: int = 17  # co-prime with 128
    _LAYER_STRIDE: int = 53
    _BASE_STRIDE: int = 13
    _S_ROW_STRIDE: int = 5  # row-selection stride for codebook
    _MU_THRESH: float = 0.25
    _KAPPA_THRESH: float = 10.0
    _SEED_QR: int = 202507
    _TAU_MIN: float = 1e-8

    def __init__(
        self,
        n_qubits: int,
        depth: int = 10,
        lambda_scale: float = 0.48,
        epsilon: float = 0.06,
        theta0: float = float(np.pi / 12.0),
        n_block: Optional[int] = None,
        enable_xy: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.depth: int = int(max(1, depth))
        self.lambda_scale: float = float(lambda_scale)
        self.epsilon: float = float(np.clip(epsilon, 0.0, 0.499999))
        self.theta0: float = float(theta0)
        self.enable_xy: bool = bool(enable_xy)

        # logical tiling
        self.n_block: int = int(n_block) if n_block is not None else self.n_qubits
        self.n_block = max(1, min(self.n_block, self.n_qubits))

        # dither frequencies (irrational/independent)
        self._alpha_Z: float = float(np.sqrt(2.0))
        self._alpha_X: float = float((1.0 + np.sqrt(5.0)) / 2.0)
        self._alpha_Y: float = float(np.e - 1.0)

        # caches
        self._H_cache: Dict[int, np.ndarray] = {}
        self._codebook_cache: Dict[int, np.ndarray] = {}
        self._perm_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        # preprocessing stats (if not set externally, fallback to per-sample normalization behavior)
        self._mu_train: Optional[np.ndarray] = None  # to be lazily shaped to (D,)
        self._tau_median: Optional[float] = None

    # ======================== math helpers ========================
    def _next_pow2(self, n: int) -> int:
        return 1 if n <= 1 else 1 << int(np.ceil(np.log2(n)))

    def _hadamard_norm(self, m: int) -> np.ndarray:
        if m & (m - 1) != 0:
            raise ValueError("Hadamard size must be a power of two.")
        if m in self._H_cache:
            return self._H_cache[m]
        H = np.array([[1.0]], dtype=float)
        s = 1
        while s < m:
            H = np.block([[H, H], [H, -H]])
            s *= 2
        H = H / np.sqrt(m)
        self._H_cache[m] = H
        return H

    def _bit_reversal_perm(self, N: int) -> np.ndarray:
        if N <= 1:
            return np.array([0], dtype=int)
        bits = int(np.log2(N))
        rev = np.zeros(N, dtype=int)
        for i in range(N):
            b = format(i, f"0{bits}b")[::-1]
            rev[i] = int(b, 2)
        return rev

    def _gray_parity(self, j: int) -> int:
        g = j ^ (j >> 1)
        # parity of g
        return bin(g).count("1") & 1

    def _frac(self, t: float) -> float:
        return float(t - np.floor(t))

    # ======================== preprocessing ========================
    def _preprocess(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        x = np.nan_to_num(x, copy=False)  # guard against NaN/Inf in inputs
        D = x.shape[0]
        if self._mu_train is None:
            self._mu_train = np.zeros(D, dtype=float)
        if self._tau_median is None:
            # fallback: use current-sample norm (hybrid reduces to per-sample unit norm if n > tau)
            n0 = float(np.linalg.norm(x - self._mu_train))
            self._tau_median = float(max(n0, 1.0))
        x_c = x - self._mu_train
        n = float(np.linalg.norm(x_c))
        tau_th = float(max(self._tau_median, self._TAU_MIN))
        denom = float(max(n, tau_th))
        return x_c / (denom if denom > 0.0 else 1.0)

    # ======================== codebook ========================
    def _build_codebook(self, D: int) -> np.ndarray:
        if D in self._codebook_cache:
            return self._codebook_cache[D]
        R = self._R
        P = self._next_pow2(D)
        H = self._hadamard_norm(P)  # (P x P), entries ±1/sqrt(P)
        # deterministic row set with stride s_R modulo P
        rows = [(j * self._S_ROW_STRIDE) % P for j in range(R)]
        # construct C in R^D; normalize rows to unit 2-norm
        C = H[rows, :D] * np.sqrt(P / float(D))  # each row now has norm ~1
        # coherence and condition checks
        G = C @ C.T
        np.fill_diagonal(G, 0.0)
        mu = float(np.max(np.abs(G))) if G.size > 0 else 0.0
        # condition number via SVD on C (rows x cols)
        try:
            svals = np.linalg.svd(C, compute_uv=False)
            smax = float(np.max(svals)) if svals.size > 0 else 1.0
            smin = float(np.min(svals)) if svals.size > 0 else 1.0
            kappa = float(smax / max(smin, 1e-12))
        except np.linalg.LinAlgError:
            kappa = float("inf")
        if (mu <= self._MU_THRESH) and (kappa <= self._KAPPA_THRESH):
            self._codebook_cache[D] = C
            return C
        # seeded QR fallback (deterministic), ensure shape (R x D)
        rng = np.random.RandomState(self._SEED_QR + D)
        A = rng.randn(R, D).astype(float)
        if R <= D:
            # obtain R orthonormal rows via QR on A^T
            Q, _ = np.linalg.qr(A.T, mode='reduced')  # Q: (D x R)
            C_fb = Q.T  # (R x D)
        else:
            # R > D: cannot have more than D orthonormal rows; use column-orthonormal Q and row-normalize
            Q, _ = np.linalg.qr(A, mode='reduced')  # Q: (R x D)
            C_fb = Q
        # row-normalize to avoid degenerate rows
        row_norms = np.linalg.norm(C_fb, axis=1, keepdims=True)
        row_norms[row_norms < 1e-12] = 1.0
        C_fb = C_fb / row_norms
        self._codebook_cache[D] = C_fb.astype(float)
        return C_fb

    # ======================== layer mixing (Q_ell) ========================
    def _perm_out_stride(self, D: int) -> int:
        # choose co-prime stride with D deterministically from base 5
        s = 5
        while np.gcd(s, D) != 1:
            s += 2
        return s

    def _mix_FWHT(self, x: np.ndarray, ell: int) -> np.ndarray:
        # Implements Q_ell x using F' -> P' -> H_P -> P -> F and selecting first D entries
        D = x.shape[0]
        P = self._next_pow2(D)
        xp = np.zeros(P, dtype=float)
        xp[:D] = x
        # F'_ell (checkerboard via Gray parity + layer-dependent flip)
        for j in range(P):
            p = self._gray_parity(j)
            sgn = -1.0 if ((p ^ (ell & 1)) == 1) else 1.0
            xp[j] *= sgn
        # P'_ell (input permutation): bit-reversal on odd layers
        if ell % 2 == 1:
            xp = xp[self._bit_reversal_perm(P)]
        # H_P
        HP = self._hadamard_norm(P)
        w = HP @ xp
        # P_ell (output permutation): stride permutation on D
        y = w[:D].copy()
        s = self._perm_out_stride(D)
        idx = (np.arange(D, dtype=int) * s) % D
        y = y[idx]
        # F_ell (layer checker on output indices)
        s_out = 1.0 - 2.0 * ((np.arange(D, dtype=int) + ell) % 2)
        y *= s_out
        return y

    # ======================== entanglers and pairing ========================
    def _dyadic_offset(self, layer: int, n_block: int) -> int:
        if n_block <= 1:
            return 0
        max_pow = max(1, int(np.floor(np.log2(n_block))))
        d = 1 << (((layer - 1) % max_pow))
        if d >= n_block:
            d = 1
        return d

    def _block_pairs(self, layer: int, block_start: int, n_block: int) -> Tuple[np.ndarray, np.ndarray]:
        # open boundary (no wrap across block)
        d = self._dyadic_offset(layer, n_block)
        if d <= 0:
            return np.array([], dtype=int), np.array([], dtype=int)
        a_list = []
        b_list = []
        for q_local in range(n_block):
            q = block_start + q_local
            j_local = q_local + d
            if j_local >= n_block:
                continue
            j = block_start + j_local
            if q < j:
                a_list.append(q)
                b_list.append(j)
        if not a_list:
            return np.array([], dtype=int), np.array([], dtype=int)
        return np.array(a_list, dtype=int), np.array(b_list, dtype=int)

    # ======================== axis scales ========================
    def _axis_scale(self, axis: str, ell: int) -> float:
        if axis == 'Z':
            a = self._alpha_Z
        elif axis == 'X':
            a = self._alpha_X
        else:
            a = self._alpha_Y
        frac = self._frac(a * float(ell))
        return self.lambda_scale * np.pi * (self.epsilon + (1.0 - 2.0 * self.epsilon) * frac)

    # ======================== main circuit ========================
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the Triad‑CP HMix (Final) + GF‑Checker Dyadic‑Dither feature map.
        The input data is a sample compressed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # preprocess
        x_p = self._preprocess(np.asarray(x, dtype=float).reshape(-1))  # (D,)
        D = x_p.shape[0]

        # codebook (R x D)
        C = self._build_codebook(D)
        R = self._R

        # layer loop
        wires = list(range(self.n_qubits))
        n = self.n_qubits
        nb = self.n_block
        n_blocks = max(1, n // nb)
        r0 = 0  # base row index

        for ell in range(1, self.depth + 1):
            # classical mixing y_ell = Q_ell x_p
            y_ell = self._mix_FWHT(x=x_p, ell=ell)

            # optional global H-mixing pre-rotations (HMix)
            for q in wires:
                qml.Hadamard(wires=q)

            # axis scales
            cZ = self._axis_scale('Z', ell)
            cX = self._axis_scale('X', ell)
            cY = self._axis_scale('Y', ell)

            # single-qubit encodings (linear in y_ell)
            for q in wires:
                b = q // nb
                q_local = q - b * nb
                r0_b = (r0 + b * self._TILE_OFS) % R
                r_base = (r0_b + ell * self._LAYER_STRIDE + q_local * self._BASE_STRIDE) % R
                rZ = r_base
                rX = r_base ^ self._G1
                rY = r_base ^ self._G2
                # dot products against codebook rows
                theta_z = float(cZ * np.dot(C[rZ, :], y_ell))
                theta_x = float(cX * np.dot(C[rX, :], y_ell))
                theta_y = float(cY * np.dot(C[rY, :], y_ell))
                # RY -> RX -> RZ ordering per site
                qml.RY(phi=theta_y, wires=q)
                qml.RX(phi=theta_x, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # entangler basis-change: F_cb then G_ell
            # F_cb: RY(pi/2) on even-indexed qubits
            for q in wires:
                if (q % 2) == 0:
                    qml.RY(phi=float(np.pi / 2.0), wires=q)
            # G_ell in {I, H^n, S^n H^n}
            g_mode = ell % 3
            if g_mode == 2:
                for q in wires:
                    qml.Hadamard(wires=q)
            elif g_mode == 0:
                for q in wires:
                    qml.S(wires=q)
                for q in wires:
                    qml.Hadamard(wires=q)

            # dyadic ZZ entanglers within each block (open boundary)
            d = self._dyadic_offset(layer=ell, n_block=nb)
            if d > 0:
                th = self.theta0 / np.sqrt(1.0 + float(d))
                if (ell % 4) == 0:
                    th = 2.0 * th
                th = float(th)
                for b in range(n_blocks):
                    start = b * nb
                    a_idx, b_idx = self._block_pairs(layer=ell, block_start=start, n_block=nb)
                    for u, v in zip(a_idx.tolist(), b_idx.tolist()):
                        qml.IsingZZ(phi=th, wires=[u, v])
                    # Optional sparse XY ties on layers ell % 8 == 0
                    if self.enable_xy and (ell % 8 == 0):
                        phi = float(self.theta0 / np.sqrt(1.0 + float(d)))
                        for u, v in zip(a_idx.tolist(), b_idx.tolist()):
                            qml.IsingXX(phi=phi, wires=[u, v])
                            qml.IsingYY(phi=phi, wires=[u, v])

            # inverse basis-change: G_ell^dagger then F_cb^dagger
            if g_mode == 2:
                for q in wires:
                    qml.Hadamard(wires=q)  # self-inverse
            elif g_mode == 0:
                for q in wires:
                    qml.Hadamard(wires=q)
                for q in wires:
                    qml.adjoint(qml.S)(wires=q)
            for q in wires:
                if (q % 2) == 0:
                    qml.RY(phi=float(-np.pi / 2.0), wires=q)
