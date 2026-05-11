import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Dict
import hashlib


class LFSRTriadHDCGFCheckerDyadicsV3FeatureMap(BaseFeatureMap):
    """LFSR‑Triad H/DCT + GF‑Checker Dyadics (Prime‑Augmented) — V3.

    Scalable, device‑agnostic feature map implementing:
    - Robust triads from Walsh codebook restricted to |S|=80
    - Alternating orthonormal mixers (H_64 ⊕ H_16) and orthonormal DCT‑80
    - High‑entropy per‑layer pool permutations via SHA256‑keyed Fisher–Yates
    - Booster cadence with phase‑smeared dyadic entanglers and prime‑augmented Δ patterns
    - Supplemental deterministic reupload rotations

    Args:
        n_qubits (int): Number of qubits.
        layers (Optional[int]): Depth L; if None, computed as ceil(max(rho*80/(3n), gamma_cov*m_pool/n)).
        rho (float): Depth multiplier for base rule. Default 1.3.
        gamma_cov (float): Coverage factor for permutation coverage term. Default 0.6.
        lambda_base (float): Base single‑qubit angle scale. Default 0.38.
        lambda_boost (float): Booster single‑qubit angle scale. Default 1.0.
        boost_period (int): Booster cadence B (every B‑th layer boosted). Default 4.
        epsilon (float): Dithering guard band in [0,0.5). Default 0.08.
        theta0 (float): Base two‑qubit angle scale. Default pi/40.
        kappa (float): Phase smear for dyadics (deterministic). Default 0.02.
        supp_period (int): Period for supplemental reupload layers. Default 3.
        gamma_supp (float): Scale for supplemental reupload rotations. Default 0.25.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        rho: float = 1.3,
        gamma_cov: float = 0.6,
        lambda_base: float = 0.38,
        lambda_boost: float = 1.0,
        boost_period: int = 4,
        epsilon: float = 0.08,
        theta0: float = np.pi / 40.0,
        kappa: float = 0.02,
        supp_period: int = 3,
        gamma_supp: float = 0.25,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.rho: float = float(rho)
        self.gamma_cov: float = float(gamma_cov)
        self.lambda_base: float = float(lambda_base)
        self.lambda_boost: float = float(lambda_boost)
        self.boost_period: int = int(boost_period)
        self.epsilon: float = float(epsilon)
        self.theta0: float = float(theta0)
        self.kappa: float = float(kappa)
        self.supp_period: int = int(supp_period)
        self.gamma_supp: float = float(gamma_supp)

        # pool size and Walsh index space (fixed for robustness and coverage)
        self.m_pool: int = 512  # N = 2^9
        self.N: int = self.m_pool
        self._g_quarter: int = self.N // 4
        self._g_half: int = self.N // 2

        # KEY for permutation PRP
        self._KEY: bytes = b"LFSR-TRIAD-V3-KEY"

        # coverage‑aware default depth
        if layers is None:
            base_L = int(np.ceil(self.rho * 80.0 / max(1.0, 3.0 * self.n_qubits)))
            cov_L = int(np.ceil(self.gamma_cov * self.m_pool / max(1, self.n_qubits)))
            self.layers: int = max(1, max(base_L, cov_L))
        else:
            self.layers: int = max(1, int(layers))

        # mixers: precompute transforms
        self._H64: np.ndarray = self._hadamard_sylvester(64)
        self._H16: np.ndarray = self._hadamard_sylvester(16)
        self._Hblock80: np.ndarray = self._block_diag(self._H64, self._H16)
        self._DCT80: np.ndarray = self._orthonormal_dct2(80)

        # S selection: choose 80 balanced indices within first 128 columns for stability
        self.S: List[int] = self._build_balanced_S_first128(total=80)
        self._inv_sqrt_S: float = 1.0 / np.sqrt(len(self.S))

        # precompute base Walsh-restricted vectors v_r on S
        self._v_rows: np.ndarray = self._build_v_rows()

        # robust triads via SVD; supplemental direction via orthogonal residual
        self._triad: Dict[int, np.ndarray] = {}
        self._supp_vec: Dict[int, np.ndarray] = {}
        self._build_triads_and_supp()

        # incommensurate dithering frequencies
        self._alpha_Z: float = np.sqrt(2.0)
        self._alpha_X: float = (1.0 + np.sqrt(5.0)) / 2.0
        self._alpha_Y: float = np.sqrt(3.0)

        # LFSR9 sequence for permutation seeding
        self._lfsr_seq: List[int] = self._lfsr9_sequence(self.layers)

        # per-layer PRP permutations over pool indices 0..m_pool-1
        self._perms: List[np.ndarray] = [self._fisher_yates_perm(seed=self._digest_seed(l, self._lfsr_seq[l])) for l in range(self.layers)]

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        vec = np.asarray(x, dtype=float).reshape(-1)
        if vec.size != 80:
            raise ValueError("Input x must have shape (80,)")

        n = self.n_qubits
        for ell in range(1, self.layers + 1):
            # Q_ell mixer
            y = self._apply_Q(ell=ell, v=vec)

            # per-layer lambda (booster cadence)
            lam = self.lambda_boost if (ell % self.boost_period == 0) else self.lambda_base
            cZ = self._layer_coeff(lam=lam, ell=ell, alpha=self._alpha_Z)
            cX = self._layer_coeff(lam=lam, ell=ell, alpha=self._alpha_X)
            cY = self._layer_coeff(lam=lam, ell=ell, alpha=self._alpha_Y)

            # base rows from PRP permutation (without replacement when n <= m_pool)
            perm = self._perms[ell - 1]

            # single‑qubit rotations from robust triads
            for q in range(n):
                r = perm[q % self.m_pool]
                Qtri = self._triad[r]  # shape (3, 80) orthonormal
                vz = float(Qtri[0] @ y)
                vx = float(Qtri[1] @ y)
                vy = float(Qtri[2] @ y)

                qml.RY(phi=cY * vy, wires=q)
                qml.RX(phi=cX * vx, wires=q)
                qml.RZ(phi=cZ * vz, wires=q)

            # supplemental deterministic reupload (sparse)
            if (self.supp_period > 0) and (ell % self.supp_period == 0):
                for q in range(n):
                    r = perm[q % self.m_pool]
                    vs = float(self._supp_vec[r] @ y)
                    qml.RZ(phi=self.gamma_supp * vs, wires=q)

            # dyadic entanglers with global frame + checkerboard
            lam_ent = lam
            deltas = self._delta_pattern(is_booster=(ell % self.boost_period == 0), n=n)
            if deltas:
                # pre-frame: checkerboard and global frame choice
                g_mode = ell % 3  # 0: I, 1: H, 2: S+H
                for i in range(n):
                    if (i % 2) == 0:
                        qml.RY(phi=np.pi / 2.0, wires=i)
                if g_mode == 1:
                    for i in range(n):
                        qml.H(wires=i)
                elif g_mode == 2:
                    for i in range(n):
                        qml.S(wires=i)
                        qml.H(wires=i)

                # apply ZZ entanglers for each Δ sequentially
                for Delta in deltas:
                    phi_base = 2.0 * (self.theta0 * lam_ent / np.sqrt(1.0 + float(Delta)))
                    for i in range(0, max(0, n - Delta)):
                        j = i + Delta
                        # deterministic small phase smear per edge
                        phi_off = 2.0 * self._phase_smear(ell=ell, i=i, j=j)
                        qml.IsingZZ(phi=phi_base + phi_off, wires=[i, j])

                # post-frame (inverse)
                if g_mode == 2:
                    for i in range(n):
                        qml.H(wires=i)
                        qml.adjoint(qml.S)(wires=i)
                elif g_mode == 1:
                    for i in range(n):
                        qml.H(wires=i)
                for i in range(n):
                    qml.RY(phi=-np.pi / 2.0, wires=i)

    # ------------------------ mixers (Q_ell) ------------------------
    def _apply_Q(self, ell: int, v: np.ndarray) -> np.ndarray:
        # Q_ell = D P T P' D'
        y = self._diag_signs(ell=ell, which='post') * v
        y = y[self._perm80(ell=ell, which='post')]
        if (ell % 2) == 0:
            y = self._Hblock80 @ y
        else:
            y = self._DCT80 @ y
        y = y[self._perm80(ell=ell, which='pre')]
        y = self._diag_signs(ell=ell, which='pre') * y
        return y

    def _diag_signs(self, ell: int, which: str) -> np.ndarray:
        base = 0x9E3779B1 if which == 'pre' else 0x85EBCA77
        # use unsigned arithmetic to avoid negative shifts and ensure defined popcount
        idx = np.arange(80, dtype=np.uint64)
        val = (idx + np.uint64(13 * ell) + np.uint64(base & 63)) * np.uint64(5 * ell + 7)
        bits = self._popcount64(val) & np.uint64(1)
        return 1.0 - 2.0 * bits.astype(float)

    def _perm80(self, ell: int, which: str) -> np.ndarray:
        a = 33 if which == 'pre' else 49  # coprime with 80
        b = (17 * ell + (3 if which == 'pre' else 11)) % 80
        base = np.arange(80, dtype=np.int64)
        return (a * base + b) % 80

    # ------------------------ S, Walsh rows, triads ------------------------
    def _build_balanced_S_first128(self, total: int = 80) -> List[int]:
        # Use first 128 columns (7-bit space), balanced over top-two bits (6,5)
        s_per = total // 4
        res: List[int] = []
        for a in (0, 1):
            for b in (0, 1):
                cls = [j for j in range(128) if (((j >> 6) & 1) == a) and (((j >> 5) & 1) == b)]
                m_ab = len(cls)
                step = 1 + (m_ab // max(1, s_per))
                if (step % 2) == 0:
                    step += 1
                offset = (5 * (a + 2 * b) + 17) % m_ab
                for k in range(s_per):
                    idx = (offset + k * step) % m_ab
                    res.append(cls[idx])
        return res  # length 80

    def _walsh_entry(self, r: int, j: int) -> int:
        return 1 if (((r & j).bit_count() % 2) == 0) else -1

    def _build_v_rows(self) -> np.ndarray:
        # matrix of shape (m_pool, 80)
        V = np.empty((self.m_pool, len(self.S)), dtype=float)
        for r in range(self.m_pool):
            for k, j in enumerate(self.S):
                V[r, k] = float(self._walsh_entry(r, j))
        V *= self._inv_sqrt_S
        return V

    def _build_triads_and_supp(self) -> None:
        for r in range(self.m_pool):
            v0 = self._v_rows[r]
            v1 = self._v_rows[r ^ self._g_quarter]
            v2 = self._v_rows[r ^ self._g_half]
            M = np.stack([v0, v1, v2], axis=1)  # (80,3)
            U, _, _ = np.linalg.svd(M, full_matrices=False)
            Qtri = U[:, :3].T  # (3,80)
            self._triad[r] = Qtri
            # supplemental: orthogonal residual of a neighbor
            vN = self._v_rows[r ^ (self.N // 8)]
            proj = Qtri.T @ (Qtri @ vN)
            w = vN - proj
            wn = np.linalg.norm(w)
            if wn < 1e-8:
                vN2 = self._v_rows[r ^ (self.N // 16)]
                proj2 = Qtri.T @ (Qtri @ vN2)
                w = vN2 - proj2
                wn = np.linalg.norm(w)
            self._supp_vec[r] = (w / wn) if wn > 0 else Qtri[0]

    # ------------------------ layer coeffs ------------------------
    def _layer_coeff(self, lam: float, ell: int, alpha: float) -> float:
        frac = alpha * float(ell)
        frac -= np.floor(frac)
        return lam * np.pi * (self.epsilon + (1.0 - 2.0 * self.epsilon) * frac)

    # ------------------------ dyadic helpers ------------------------
    def _delta_pattern(self, is_booster: bool, n: int) -> List[int]:
        if n <= 1:
            return []
        if is_booster:
            # prime‑augmented small set; clip by n
            cand = [1, 2, 3]
            return [d for d in cand if d < n]
        else:
            return [1] if n > 1 else []

    def _phase_smear(self, ell: int, i: int, j: int) -> float:
        # deterministic small offset to smear resonances
        beta = np.sqrt(5.0)
        nu = np.pi
        val = beta * float(ell) + nu * (float(i) + 0.5 * float(j))
        frac = val - np.floor(val)
        return self.kappa * frac

    # ------------------------ permutations (PRP) ------------------------
    def _lfsr9_sequence(self, L: int) -> List[int]:
        # 9-bit LFSR (maximal) with taps [9,5] -> poly x^9 + x^5 + 1
        seq = []
        s = 1
        for _ in range(L):
            seq.append(s)
            b = ((s >> 0) ^ (s >> 4)) & 1
            s = ((s >> 1) | (b << 8)) & 0x1FF
            if s == 0:
                s = 1
        return seq

    def _digest_seed(self, ell_idx: int, s_val: int) -> bytes:
        m = hashlib.sha256()
        m.update(self._KEY)
        m.update(b"|")
        m.update(str(s_val).encode('utf-8'))
        m.update(b":")
        m.update(str(ell_idx + 1).encode('utf-8'))
        return m.digest()

    def _rng_words(self, seed_bytes: bytes):
        # generator yielding 32-bit unsigned words by hashing repeatedly
        counter = 0
        buf = seed_bytes
        while True:
            if counter > 0:
                buf = hashlib.sha256(buf + counter.to_bytes(4, 'little')).digest()
            for i in range(0, len(buf), 4):
                word = int.from_bytes(buf[i:i+4], 'little', signed=False)
                yield word
            counter += 1

    def _fisher_yates_perm(self, seed: bytes) -> np.ndarray:
        n = self.m_pool
        arr = list(range(n))
        rng = self._rng_words(seed)
        for k in range(n - 1, 0, -1):
            # draw unbiased j in [0,k]
            j = next(rng) % (k + 1)
            arr[k], arr[j] = arr[j], arr[k]
        return np.asarray(arr, dtype=np.int64)

    # ------------------------ transforms ------------------------
    def _hadamard_sylvester(self, n: int) -> np.ndarray:
        H = np.array([[1.0]], dtype=float)
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H / np.sqrt(n)

    def _block_diag(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        nA, nB = A.shape[0], B.shape[0]
        M = np.zeros((nA + nB, nA + nB), dtype=float)
        M[:nA, :nA] = A
        M[nA:, nA:] = B
        return M

    def _orthonormal_dct2(self, n: int) -> np.ndarray:
        k = np.arange(n, dtype=float)[:, None]
        m = np.arange(n, dtype=float)[None, :]
        M = np.cos(np.pi / n * (m + 0.5) * k)
        M[0, :] *= np.sqrt(1.0 / n)
        M[1:, :] *= np.sqrt(2.0 / n)
        return M

    # ------------------------ helpers ------------------------
    def _popcount64(self, arr: np.ndarray) -> np.ndarray:
        # Vectorized population count for unsigned 64-bit integers
        x = arr.astype(np.uint64, copy=False)
        x = x - ((x >> 1) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> 2) & np.uint64(0x3333333333333333))
        x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
        x = x + (x >> 8)
        x = x + (x >> 16)
        x = x + (x >> 32)
        return (x & np.uint64(0x7F)).astype(np.uint64)
