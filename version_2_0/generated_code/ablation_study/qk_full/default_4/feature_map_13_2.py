import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class IDAX2AxisPermSignLatinAnalyticV2FeatureMap(BaseFeatureMap):
    """IDAX-2Axis-PermSign-Latin-Analytic-v2 feature map.

    Deterministic, qubit-agnostic data-reuploading feature map implementing:
      - Separated-axis Z/Y encodings from orthonormal banks (W from restricted Walsh + QR, V = DCT-II)
      - Variance-balanced scheduler (deterministic search over multiplicative scrambles a in Z_80^×)
      - Latin affine permutations per layer (slopes a_ell, shifts b_ell)
      - Coherence-optimized sign bank (deterministic subset of Walsh rows; shifted per layer)
      - Per-projection analytic scaling with symmetric clipping against PCA variances
      - WHIP-like global Hadamard sandwich and ZZ ring entanglers

    Works for any number of physical qubits n_qubits, with K=80 logical features.

    Args:
        n_qubits (int): number of device qubits (Q).
        layers (Optional[int], optional): number of sliding-window layers. If None, computed to cover K with
            step = Q - overlap. Default None.
        overlap (Optional[int], optional): window overlap s (0 <= s < Q). If None, uses Q//2 when Q>=2 else 0.
        zeta (float, optional): IsingZZ entangler angle. Default pi/4.
        target_sd (float, optional): target angular std per projection before clipping. Default 0.6.
        clip_low (float, optional): lower clip bound for angular std. Default 0.4.
        clip_high (float, optional): upper clip bound for angular std. Default 1.2.
        sign_rows (int, optional): number of sign rows M in the bank. Default 8.
        sign_shift_stride (int, optional): stride for cyclic sign shifts across layers. Default 11.
        col_shift_stride (int, optional): stride for column permutation across layers. Default 17.
        use_latin (bool, optional): enable Latin slope/shift per layer. Default True.
        pca_eigs (Optional[np.ndarray], optional): length-80 PCA eigenvalues for variance-balanced scheduler
            and per-projection sigma computation. If None, uses ones(80). Default None.
        scheduler (str, optional): scheduler selector: "auto" (search a in Z_80^×), "roundrobin", or "block".
            Default "auto".
    """

    # logical dimension (fixed)
    K: int = 80

    # Latin slopes and shift-step (coprime to 80)
    LATIN_SLOPES: Tuple[int, ...] = (
        1, 3, 7, 9, 11, 13, 17, 19, 21, 23,
        27, 29, 31, 33, 37, 39, 41, 43, 47, 49,
        51, 53, 57, 59, 61, 63, 67, 69, 71, 73,
        77, 79
    )
    LATIN_SHIFT_STEP: int = 7

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        overlap: Optional[int] = None,
        zeta: float = float(np.pi / 4.0),
        target_sd: float = 0.6,
        clip_low: float = 0.4,
        clip_high: float = 1.2,
        sign_rows: int = 8,
        sign_shift_stride: int = 11,
        col_shift_stride: int = 17,
        use_latin: bool = True,
        pca_eigs: Optional[np.ndarray] = None,
        scheduler: str = "auto",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.layers: Optional[int] = None if layers is None else int(layers)
        # pick default overlap ~ Q/2 for Q>=2 else 0
        if overlap is None:
            self.overlap: int = int(self.n_qubits // 2) if self.n_qubits >= 2 else 0
        else:
            self.overlap: int = int(max(0, min(overlap, max(0, self.n_qubits - 1))))
        self.zeta: float = float(zeta)
        self.target_sd: float = float(target_sd)
        self.clip_low: float = float(clip_low)
        self.clip_high: float = float(clip_high)
        self.sign_rows: int = int(max(0, sign_rows))
        self.sign_shift_stride: int = int(sign_shift_stride)
        self.col_shift_stride: int = int(col_shift_stride)
        self.use_latin: bool = bool(use_latin)
        self.scheduler: str = str(scheduler)

        # numerical ridge for sigma computation
        self._ridge: float = 1e-10

        # PCA eigenvalues (variance per principal coordinate). Default: ones.
        if pca_eigs is None:
            self._lambda: np.ndarray = np.ones((self.K,), dtype=float)
        else:
            lam = np.asarray(pca_eigs, dtype=float).reshape(-1)
            if lam.shape[0] != self.K:
                # pad/trim deterministically to length K
                if lam.shape[0] < self.K:
                    lam = np.pad(lam, (0, self.K - lam.shape[0]), mode="edge")
                else:
                    lam = lam[: self.K]
            self._lambda = lam

        # Precompute transforms
        self._W: np.ndarray = self._build_W()
        self._V: np.ndarray = self._build_V()

        # Deterministic sign bank from Walsh rows restricted to K columns
        self._sign_bank: np.ndarray = self._build_sign_bank(M=self.sign_rows)

        # Determine multiplicative scramble 'a' for scheduler
        self._a_scramble: int = self._select_scramble_a()

    # -------------------- helpers: linear algebra --------------------
    @staticmethod
    def _sylvester_hadamard(n: int) -> np.ndarray:
        """Sylvester construction of Hadamard matrix (entries ±1), size n=2^m."""
        if n == 1:
            return np.array([[1.0]], dtype=float)
        H2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float)
        H = H2
        m = int(np.round(np.log2(n)))
        for _ in range(1, m):
            H = np.block([[H, H], [H, -H]])
        return H

    def _build_W(self) -> np.ndarray:
        """Build W: restricted Walsh 128->80 with row-orthonormalization (QR on transpose)."""
        H = self._sylvester_hadamard(128)
        # restrict to first K rows and columns
        Wb = H[: self.K, : self.K].astype(float)
        # orthonormalize rows via QR of transpose
        Q, _ = np.linalg.qr(Wb.T)
        W = Q.T  # rows orthonormal
        return W

    def _build_V(self) -> np.ndarray:
        """Build V: orthonormal DCT-II matrix of size KxK."""
        N = self.K
        n = np.arange(N, dtype=float)
        k = n[:, None]
        c0 = np.ones((N, 1), dtype=float)
        c0[0, 0] = 1.0 / np.sqrt(2.0)
        scale = np.sqrt(2.0 / N)
        # DCT-II kernel: cos(pi/N * (n+0.5) * k)
        V = scale * c0 * np.cos((np.pi / N) * (n + 0.5)[None, :] * k)
        return V

    def _build_sign_bank(self, M: int) -> np.ndarray:
        """Deterministic ±1 sign bank from Walsh rows restricted to K columns.
        Picks M rows by fixed indices chosen for low coherence in practice.
        """
        if M <= 0:
            return np.zeros((0, self.K), dtype=float)
        H = self._sylvester_hadamard(128)
        # deterministic row indices (skip the all-ones row=0 by starting at 1 and a small coprime spread)
        cand_idx = [1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39]
        rows = []
        for t in range(M):
            idx = cand_idx[t % len(cand_idx)]
            rows.append(H[idx, : self.K].astype(float))
        S = np.stack(rows, axis=0)
        # normalize to ±1
        S = np.sign(S)
        S[S == 0.0] = 1.0
        return S

    @staticmethod
    def _units_mod_80() -> List[int]:
        """Units modulo 80 (Z_80^×)."""
        units = []
        for a in range(1, 80):
            if np.gcd(a, 80) == 1:
                units.append(a)
        return units

    def _compute_schedule(self) -> Tuple[int, int]:
        """Compute (L, step) from current Q and overlap/layers."""
        Q = self.n_qubits
        s = self.overlap
        if Q <= 0:
            raise ValueError("n_qubits must be positive")
        step = max(1, Q - s)
        if self.layers is None:
            if self.K <= Q:
                L = 1
            else:
                L = int(np.ceil(max(0, self.K - Q) / step)) + 1
        else:
            L = int(self.layers)
        return L, step

    def _select_scramble_a(self) -> int:
        """Deterministically select multiplicative scramble a in Z_80^× minimizing per-qubit variance exposure std.
        If scheduler != 'auto' or PCA eigs are unavailable, return a default (3).
        """
        units = self._units_mod_80()
        default_a = 3
        if self.scheduler != "auto" or self._lambda is None:
            return default_a
        lam = self._lambda
        Q = self.n_qubits
        L, step = self._compute_schedule()
        # guard small Q
        if Q <= 0 or L <= 0:
            return default_a

        def exposure_std(a_val: int) -> float:
            E = np.zeros((Q,), dtype=float)
            for ell in range(L):
                base = (ell * step) % self.K
                # Latin mapping parameters
                if self.use_latin:
                    a_l = self.LATIN_SLOPES[ell % len(self.LATIN_SLOPES)]
                    b_l = (ell * self.LATIN_SHIFT_STEP) % self.K
                else:
                    a_l, b_l = 1, 0
                for w in range(Q):
                    idx = (base + w) % self.K
                    idx = (a_val * idx) % self.K
                    idx = (a_l * idx + b_l) % self.K
                    E[w] += lam[idx]
            return float(np.std(E))

        if self.scheduler == "auto":
            best_a = default_a
            best_std = float("inf")
            # search a subset (all units; 32 elements)
            for a in units:
                std_val = exposure_std(a)
                if std_val < best_std or (np.isclose(std_val, best_std) and a < best_a):
                    best_a, best_std = a, std_val
            return int(best_a)
        return default_a

    # -------------------- circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            raise ValueError("Input x must not be None")
        xv = np.asarray(x, dtype=float).reshape(-1)
        if xv.shape[0] != self.K:
            raise ValueError(f"Expected input of length {self.K}, got {xv.shape[0]}.")
        x_c = xv - 0.5

        Q = self.n_qubits
        L, step = self._compute_schedule()
        lam = self._lambda

        # Precompute multiplicative scramble permutation
        a_scr = self._a_scramble

        # Global Hadamard sandwich (pre)
        for w in range(Q):
            qml.Hadamard(wires=w)

        # layer loop
        for ell in range(L):
            # column permutation across layer (simulates P^{(ell)} on columns)
            col_shift = (ell * self.col_shift_stride) % self.K
            x_eff = np.roll(x_c, shift=col_shift)
            lam_eff = np.roll(lam, shift=col_shift)

            # sign masks (shifted per layer)
            if self._sign_bank.shape[0] > 0:
                s_row_z = self._sign_bank[ell % self._sign_bank.shape[0]]
                s_row_y = self._sign_bank[(ell + 1) % self._sign_bank.shape[0]]
                s_mask_z = np.roll(s_row_z, shift=(ell * self.sign_shift_stride) % self.K)
                s_mask_y = np.roll(s_row_y, shift=(ell * self.sign_shift_stride) % self.K)
            else:
                s_mask_z = np.ones((self.K,), dtype=float)
                s_mask_y = np.ones((self.K,), dtype=float)

            # masked inputs for Z and Y
            x_mask_z = s_mask_z * x_eff
            x_mask_y = s_mask_y * x_eff

            # Latin affine parameters
            if self.use_latin:
                a_l = self.LATIN_SLOPES[ell % len(self.LATIN_SLOPES)]
                b_l = (ell * self.LATIN_SHIFT_STEP) % self.K
            else:
                a_l, b_l = 1, 0

            base = (ell * step) % self.K

            # Z-axis embedding on each wire
            for w in range(Q):
                idx = (base + w) % self.K
                # multiplicative scramble and Latin affine perm
                idx = (a_scr * idx) % self.K
                idx = (a_l * idx + b_l) % self.K

                # select projection rows
                wz = self._W[idx, :]
                wy = self._V[idx, :]

                # per-projection sigmas with PCA variances (note: sign mask cancels in variance)
                sigma_z = float(np.sqrt(np.sum((wz * wz) * lam_eff) + self._ridge))
                sigma_y = float(np.sqrt(np.sum((wy * wy) * lam_eff) + self._ridge))

                # target and clipping
                ang_sd_z = float(np.clip(self.target_sd, self.clip_low, self.clip_high))
                ang_sd_y = float(np.clip(self.target_sd, self.clip_low, self.clip_high))

                alpha_z = ang_sd_z / sigma_z
                alpha_y = ang_sd_y / sigma_y

                # angles (linear in x)
                theta_z = float(2.0 * np.pi * alpha_z * np.dot(wz, x_mask_z))
                theta_y = float(np.pi * alpha_y * np.dot(wy, x_mask_y))

                qml.RZ(phi=theta_z, wires=w)

            # ZZ ring entanglers
            for k in range(Q):
                qml.IsingZZ(phi=self.zeta, wires=[k, (k + 1) % Q])

            # Y-axis embedding
            for w in range(Q):
                idx = (base + w) % self.K
                idx = (a_scr * idx) % self.K
                idx = (a_l * idx + b_l) % self.K

                wy = self._V[idx, :]
                sigma_y = float(np.sqrt(np.sum((wy * wy) * lam_eff) + self._ridge))
                ang_sd_y = float(np.clip(self.target_sd, self.clip_low, self.clip_high))
                alpha_y = ang_sd_y / sigma_y
                theta_y = float(np.pi * alpha_y * np.dot(wy, x_mask_y))

                qml.RY(phi=theta_y, wires=w)

            # second ZZ ring entanglers
            for k in range(Q):
                qml.IsingZZ(phi=self.zeta, wires=[k, (k + 1) % Q])

        # Global Hadamard sandwich (post)
        for w in range(Q):
            qml.Hadamard(wires=w)
