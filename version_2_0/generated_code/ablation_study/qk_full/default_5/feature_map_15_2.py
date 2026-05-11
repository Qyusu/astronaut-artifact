import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional


class RIGODEMinDepth4V3FeatureMap(BaseFeatureMap):
    """RI-GO-DE-MinDepth-4 (v3): symmetry-preserving, n-independent feature map.

    Implements Option A (DFT/circulant whitening) preprocessing and a 4-layer
    dual-echo graph-operator encoder with balanced feature-to-wire indexing.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of layers (default 4).
        theta_safe (float, optional): analytic per-row safety bound (radians). Default 0.6*pi.
        s_global (float, optional): global scale multiplier. Default 1.0.
        epsilon_qr (float, optional): QR truncation threshold. Default 1e-6.
        insert_half_swaps (bool, optional): insert explicit SWAP half-rotation per layer (hardware-style). Default False.
        spectral_variances (Optional[np.ndarray], optional): length-80 spectral variances for DFT whitening; if None, uses ones.
            Provide this from a deterministic pilot set to enable data-dependent whitening without breaking rotation symmetry.
    """

    # fixed input dimension after PCA
    d: int = 80

    # deterministic seeds for offsets (integer arithmetic)
    _alpha_s = {1: 7, 2: 11, 4: 13}
    _beta_list = [0, 5, 11, 17]

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        theta_safe: float = 0.6 * np.pi,
        s_global: float = 1.0,
        epsilon_qr: float = 1e-6,
        insert_half_swaps: bool = False,
        spectral_variances: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)
        self.theta_safe: float = float(theta_safe)
        self.s_global: float = float(s_global)
        self.epsilon_qr: float = float(epsilon_qr)
        self.insert_half_swaps: bool = bool(insert_half_swaps)

        # preprocessing: Option A (DFT whitening). Build T = D * F_d.
        self._F = self._build_unitary_dft(self.d)  # complex (d,d)
        if spectral_variances is None:
            self._D = np.ones(self.d, dtype=float)
        else:
            sv = np.asarray(spectral_variances, dtype=float).reshape(-1)
            if sv.shape[0] != self.d:
                raise ValueError("spectral_variances must have length 80")
            self._D = 1.0 / np.sqrt(sv + 1e-12)
        # precompute linear transform for speed (store as complex, apply real part later)
        self._T = (self._D[:, None] * self._F)

        # construct operator row groups (deterministic), then per-group QR
        G_dct = self._build_dct_group(self.d)
        G_circ = self._build_circulant_group(self.d)
        G_wal = self._build_walsh_group(self.d)

        self.rows_dct = self._qr_rows(G_dct, self.epsilon_qr)
        self.rows_circ = self._qr_rows(G_circ, self.epsilon_qr)
        self.rows_wal = self._qr_rows(G_wal, self.epsilon_qr)

        # per-row analytic scales s_u from theta_safe
        self.s_dct = self._row_scales(self.rows_dct, self.theta_safe)
        self.s_circ = self._row_scales(self.rows_circ, self.theta_safe)
        self.s_wal = self._row_scales(self.rows_wal, self.theta_safe)

        # fixed per-stage coefficients
        self._theta_y = 1.0
        self._theta_z1 = 1.0
        self._theta_z2 = 1.0
        self._theta_z4 = 0.8
        self._theta_echo = 0.9

        # per-layer multipliers m_l (1-index in formula; 0-index in code)
        self._m_l = np.array([min(1.0 + 0.22 * (l + 1), 1.66) for l in range(self.n_layers)], dtype=float)

    # -------------------------- preprocessing (Option A) -------------------------
    def _build_unitary_dft(self, N: int) -> np.ndarray:
        k = np.arange(N).reshape((-1, 1))
        n = np.arange(N).reshape((1, -1))
        omega = np.exp(-2j * np.pi * k * n / N)
        return omega / np.sqrt(N)

    def _preprocess(self, x: np.ndarray) -> np.ndarray:
        # x' = Re(T x) keeps linearity and symmetry; T is D*F_d
        xp = self._T @ x.astype(float)
        return np.real(xp)

    # ----------------------------- row group builders ----------------------------
    def _build_dct_group(self, N: int) -> np.ndarray:
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        M = np.cos(np.pi / N * (n + 0.5) * k)
        M[0, :] *= 1.0 / np.sqrt(N)
        M[1:, :] *= np.sqrt(2.0 / N)
        return M

    def _build_circulant_group(self, N: int) -> np.ndarray:
        # base filters: forward difference and 3-tap Laplacian; include both directions by shifts
        f_D = np.zeros(N, dtype=float)
        f_D[0] = 1.0
        f_D[(0 + 1) % N] = -1.0

        f_L = np.zeros(N, dtype=float)
        f_L[0] = 1.0
        f_L[(0 + 1) % N] = -2.0
        f_L[(0 + 2) % N] = 1.0

        rows = []
        for base in (f_D, f_L):
            for r in range(N):
                rows.append(np.roll(base, r))
        G = np.stack(rows, axis=0)  # (2N, N)
        # normalize rows
        norms = np.linalg.norm(G, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return G / norms

    def _build_walsh_group(self, N: int) -> np.ndarray:
        # build 64x64 Sylvester Hadamard, pad/mirror to 80 columns, then mirror rows to reach 80 rows
        def hadamard(m: int) -> np.ndarray:
            H = np.array([[1.0]])
            while H.shape[0] < m:
                H = np.block([[H, H], [H, -H]])
            return H / np.sqrt(m)

        H64 = hadamard(64)
        rows = []
        for i in range(64):
            v = np.zeros(N, dtype=float)
            v[:64] = H64[i]
            v[64:80] = H64[i, 48:64]
            rows.append(v)
        for i in range(16):
            src = 63 - i
            v = np.zeros(N, dtype=float)
            v[:64] = H64[src]
            v[64:80] = H64[src, 48:64]
            rows.append(v)
        return np.stack(rows, axis=0)  # (80,80)

    def _qr_rows(self, G: np.ndarray, eps: float) -> np.ndarray:
        # economy QR on transpose so output rows are orthonormal
        Q, R = np.linalg.qr(G.T, mode="reduced")  # Q:(d,k)
        diag = np.abs(np.diag(R)) if R.size else np.array([])
        if diag.size == 0:
            return np.zeros((0, G.shape[1]))
        keep = int(np.sum(diag >= eps))
        if keep <= 0:
            keep = min(Q.shape[1], G.shape[1])
        return Q[:, :keep].T  # (keep,d)

    def _row_scales(self, rows: np.ndarray, theta_safe: float) -> np.ndarray:
        if rows.size == 0:
            return np.zeros((0,), dtype=float)
        l1 = np.linalg.norm(rows, ord=1, axis=1)
        l2 = np.linalg.norm(rows, ord=2, axis=1)
        l1[l1 == 0.0] = 1.0
        l2[l2 == 0.0] = 1.0
        s1 = theta_safe / l1
        s2 = theta_safe * np.sqrt(12.0) / l2
        return np.minimum(s1, s2)

    # ------------------------------ index scheduling ----------------------------
    def _balanced_delta(self, l: int, q: int) -> int:
        # δ_q^l distributes remainder r across wires in a rotating window
        n = self.n_qubits
        t = self.d // n
        r = self.d - n * t
        if r == 0:
            return 0
        start = (l % n)
        idx = (q - start) % n
        return 1 if idx < r else 0

    def _o_offset(self, l: int, s_bank: int, tau: int) -> int:
        a = int(self._alpha_s[s_bank])
        b = int(self._beta_list[tau % len(self._beta_list)])
        return int((a * (l + 1) + b) % self.d)

    def _r_index(self, l: int, q: int, s_bank: int, tau: int) -> int:
        n = self.n_qubits
        t = self.d // n
        base = (q * t + self._balanced_delta(l, q)) % self.d
        return int((base + self._o_offset(l, s_bank, tau)) % self.d)

    # -------------------------------- entanglers --------------------------------
    def _cz_ring(self, hop: int) -> None:
        n = self.n_qubits
        if n <= 1:
            return
        for i in range(n):
            j = (i + hop) % n
            if j != i:
                qml.CZ(wires=[i, j])

    def _half_swaps(self) -> None:
        # swap i with i + n//2 (mod n) for i in 0..n//2-1
        n = self.n_qubits
        if n < 2:
            return
        h = n // 2
        for i in range(h):
            j = (i + h) % n
            if i != j:
                qml.SWAP(wires=[i, j])

    # --------------------------------- angles ----------------------------------
    def _angle(self, x_p: np.ndarray, rows: np.ndarray, s_rows: np.ndarray, l: int, q: int, s_bank: int, tau: int, coeff: float, kappa: bool = True) -> float:
        if rows.size == 0:
            return 0.0
        idx = self._r_index(l=l, q=q, s_bank=s_bank, tau=tau) % rows.shape[0]
        u = rows[idx]
        su = s_rows[idx]
        t = self.d // self.n_qubits
        scale_k = 1.0 / float(t + self._balanced_delta(l, q)) if kappa else 1.0
        return float(self.s_global * self._m_l[l] * coeff * su * scale_k * np.dot(u, x_p))

    # --------------------------------- circuit ---------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the RI-GO-DE-MinDepth-4 (v3) feature map.

        Args:
            x (np.ndarray): input data shape is (80,). Values are expected in [0,1].
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.d:
            raise ValueError("Input x must have shape (80,)")

        n = self.n_qubits
        L = self.n_layers
        h2 = max(2, n // 2) if n >= 4 else 1

        # preprocessing
        x_p = self._preprocess(x)  # real (80,)

        for l in range(L):
            # optional hardware-style permutation before the layer
            if self.insert_half_swaps and (l % 2 == 1):
                self._half_swaps()

            # 1) Local Y upload from DCT rows
            for q in range(n):
                phi = self._angle(x_p, self.rows_dct, self.s_dct, l=l, q=q, s_bank=1, tau=0, coeff=self._theta_y, kappa=False)
                qml.RY(phi=phi, wires=q)

            # 2) Z bank s=1 (circulant)
            for q in range(n):
                phi = self._angle(x_p, self.rows_circ, self.s_circ, l=l, q=q, s_bank=1, tau=1, coeff=self._theta_z1, kappa=True)
                qml.RZ(phi=phi, wires=q)

            # 3) U_A = E2 · RX(echo) · E1
            self._cz_ring(hop=h2)
            for q in range(n):
                phi = self._angle(x_p, self.rows_wal, self.s_wal, l=l, q=q, s_bank=2, tau=2, coeff=self._theta_echo, kappa=False)
                qml.RX(phi=phi, wires=q)
            self._cz_ring(hop=1)

            # 4) Z bank s=2 (circulant)
            for q in range(n):
                phi = self._angle(x_p, self.rows_circ, self.s_circ, l=l, q=q, s_bank=2, tau=3, coeff=self._theta_z2, kappa=True)
                qml.RZ(phi=phi, wires=q)

            # 5) U_B = E1 · RY(echo) · E2
            self._cz_ring(hop=1)
            for q in range(n):
                phi = self._angle(x_p, self.rows_wal, self.s_wal, l=l, q=q, s_bank=1, tau=0, coeff=self._theta_echo, kappa=False)
                qml.RY(phi=phi, wires=q)
            self._cz_ring(hop=h2)

            # 6) Optional Z bank s=4 on even layers
            if (l % 2) == 0:
                for q in range(n):
                    phi = self._angle(x_p, self.rows_circ, self.s_circ, l=l, q=q, s_bank=4, tau=1, coeff=self._theta_z4, kappa=True)
                    qml.RZ(phi=phi, wires=q)

            # optional hardware-style permutation after the layer
            if self.insert_half_swaps and (l % 2 == 0):
                self._half_swaps()
