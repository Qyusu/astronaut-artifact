import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class IDAXHybDCTAltMix80V12(BaseFeatureMap):
    """IDAX‑HybDCT‑AltMix80 v1.2 feature map.

    Canonical, qubit-count–agnostic hybrid Walsh/DCT embedding with alternating
    Z/Y axes, fixed mixers, and ring-only ZZ entanglement. Uses a deterministic
    128->80 Walsh row selection followed by a (lightweight) weighted Procrustes
    polish to build an orthogonal W, and a closed-form DCT-II matrix V.

    Notes:
    - Works for any n_qubits. By default, L_fixed is chosen so that Q0 * L_fixed >= 80
      with Q0 <= n_qubits. If a user provides too small L_fixed, it is increased
      deterministically to satisfy coverage under the device constraint.
    - No measurements are included.
    - Linear, non-trainable feature embedding; parameters set to robust defaults
      for n_qubits=10 noiseless simulation.
    """

    def __init__(self, n_qubits: int, L_fixed: int | None = None) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            L_fixed (int | None): number of layers per axis (canonical layer count).
                If None, set to ceil(80 / n_qubits). If provided but too small to
                satisfy coverage (i.e., ceil(80 / L_fixed) > n_qubits), it is
                increased to the minimal valid value. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # ---- canonical layer selection ----
        # minimal L such that Q0 := ceil(80/L) <= n_qubits and Q0*L >= 80
        if L_fixed is None:
            L_fixed = int(np.ceil(80 / max(1, min(n_qubits, 80))))
        min_L_needed = int(np.ceil(80 / max(1, min(n_qubits, 80))))
        if L_fixed < min_L_needed:
            L_fixed = min_L_needed
        self.L_fixed: int = int(L_fixed)
        self.Q0: int = int(np.ceil(80 / self.L_fixed))  # logical wires used
        # assert hardware feasibility
        if self.Q0 > self.n_qubits:
            # bump layers to meet device constraint deterministically
            self.L_fixed = int(np.ceil(80 / self.n_qubits))
            self.Q0 = int(np.ceil(80 / self.L_fixed))

        # ---- constants (non-essential hyperparameters) ----
        self.zz_angle: float = np.pi / 4.0                     # ring ZZ angle
        self.mixer_x_angle: float = np.pi / 2.0                # RX mixer
        self.mixer_y_angle: float = np.pi / 2.0                # RY mixer
        self.two_pi: float = 2.0 * np.pi
        self.pi: float = np.pi
        self.tau_phi: float = (np.sqrt(5.0) - 1.0) / 2.0       # golden ratio fraction
        # stride cycling (top-3 coprime with 80): deterministic universal set
        self.top3_strides: Tuple[int, int, int] = (1, 3, 7)

        # SWOP weights (fixed robust defaults)
        self._swop_alpha: float = 6.0
        self._swop_beta: float = 0.5
        self._swop_eta: float = 0.5
        self._swop_max_iter: int = 60
        self._swop_tol: float = 1e-8

        # ---- precompute transforms ----
        self.N_feat: int = 80
        self.V: np.ndarray = self._dct2_matrix(self.N_feat)     # DCT-II orthonormal
        self.W: np.ndarray = self._build_W_matrix(self.N_feat)  # Walsh-derived orthonormal

        # ---- canonical assignment of 80 indices to (axis, layer, q) ----
        self.z_slots, self.y_slots = self._build_assignment(self.L_fixed, self.Q0)
        # z_slots and y_slots are L_fixed x Q0 arrays with indices in [0..39] or [40..79], or -1 if unused

        # ---- masks (families) ----
        # F_z: RS_80 (Rudin–Shapiro), F_y: PR_80 (seeded pseudo-random)
        self.F_z: np.ndarray = self._rudin_shapiro(self.N_feat)
        self.F_y: np.ndarray = self._pseudorandom_pm1(self.N_feat, seed=1337)

    # ---------------- utility builders ----------------
    def _hadamard(self, n: int) -> np.ndarray:
        """Normalized Sylvester-Hadamard matrix (n must be power of two)."""
        if n == 1:
            return np.array([[1.0]])
        H = self._hadamard(n // 2)
        top = np.concatenate((H, H), axis=1)
        bottom = np.concatenate((H, -H), axis=1)
        Hn = np.concatenate((top, bottom), axis=0)
        return Hn / np.sqrt(n)

    def _dct2_matrix(self, n: int) -> np.ndarray:
        """Orthonormal DCT-II matrix of size n x n."""
        V = np.zeros((n, n), dtype=float)
        factor = np.sqrt(2.0 / n)
        for k in range(n):
            ck = np.sqrt(1.0 / n) if k == 0 else factor
            for m in range(n):
                V[k, m] = ck * np.cos(np.pi * (m + 0.5) * k / n)
        return V

    def _build_W_matrix(self, n: int) -> np.ndarray:
        """Build an 80x80 orthonormal matrix W from 128x128 Hadamard via 128->80 selection
        followed by a lightweight weighted Procrustes polish (SWOP-lite)."""
        H128 = self._hadamard(128)  # 128x128, orthonormal
        T = H128[:, :n]             # 128x80 truncation (columns)

        # Greedy minimax-coherence row selection: pick 80 rows from 128 deterministically
        G = T @ T.T  # 128x128 Gram
        selected: List[int] = [0]
        remaining = list(range(1, 128))
        while len(selected) < n:
            best_j = None
            best_metric = np.inf
            for j in remaining:
                # minimax absolute correlation to current set
                metric = np.max(np.abs(G[j, selected]))
                if metric < best_metric - 1e-15 or (np.isclose(metric, best_metric) and (best_j is None or j < best_j)):
                    best_metric = metric
                    best_j = j
            selected.append(best_j)  # type: ignore[arg-type]
            remaining.remove(best_j)  # type: ignore[arg-type]
        W0 = T[np.array(selected, dtype=int), :]  # 80x80

        # Weighted Procrustes (SWOP-lite):
        W = self._orthogonal_procrustes(W0)
        r = self._row_spectral_weights(W0, alpha=self._swop_alpha)  # (80,)
        b = self._column_bump(n, beta=self._swop_beta)              # (80,)
        S = r[:, None] * b[None, :]                                 # (80x80)

        eta = self._swop_eta
        prev_obj = np.linalg.norm(S * (W - W0)) ** 2
        for _ in range(self._swop_max_iter):
            Gw = 2.0 * (S * (W - W0))
            W_try = self._orthogonal_procrustes(W - eta * Gw)
            obj = np.linalg.norm(S * (W_try - W0)) ** 2
            if obj <= prev_obj - self._swop_tol:
                W = W_try
                prev_obj = obj
            else:
                eta *= 0.5
                if eta < 1e-6:
                    break
        return W

    def _orthogonal_procrustes(self, X: np.ndarray) -> np.ndarray:
        """Return the closest orthogonal matrix to X in Frobenius norm (UV^T with det fix)."""
        U, _, Vt = np.linalg.svd(X, full_matrices=False)
        Q = U @ Vt
        if np.linalg.det(Q) < 0:
            Vt[-1, :] *= -1.0
            Q = U @ Vt
        return Q

    def _row_spectral_weights(self, W0: np.ndarray, alpha: float) -> np.ndarray:
        """Row weights from normalized FFT magnitudes; returns (n,) in [1, 1+alpha]."""
        n = W0.shape[1]
        weights = np.empty(W0.shape[0], dtype=float)
        for i in range(W0.shape[0]):
            f = np.abs(np.fft.fft(W0[i]))
            f /= (np.linalg.norm(f) + 1e-12)
            # emphasize mid-band energy deterministically
            mid = slice(n // 4, 3 * n // 4)
            r_i = 1.0 + alpha * float(np.mean(f[mid]))
            weights[i] = r_i
        return weights

    def _column_bump(self, n: int, beta: float) -> np.ndarray:
        """Column bump b_k with a Gaussian centered at n/2 to slightly emphasize mid-frequencies."""
        k = np.arange(n, dtype=float)
        mu = 0.5 * n
        sigma = n / 6.0
        g = np.exp(-0.5 * ((k - mu) / sigma) ** 2)
        return 1.0 + beta * g

    def _build_assignment(self, L: int, Q0: int) -> Tuple[np.ndarray, np.ndarray]:
        """Deterministically assign 80 feature indices to (axis, layer, q) slots.
        - First assign 40 to Z-axis, then 40 to Y-axis.
        - Unused slots are -1.
        Returns:
            z_slots, y_slots: shape (L, Q0), values in [0..39] for Z and [40..79] for Y; else -1.
        """
        z_slots = -np.ones((L, Q0), dtype=int)
        y_slots = -np.ones((L, Q0), dtype=int)
        count_z = 0
        count_y = 40
        for ell in range(L):
            for q in range(Q0):
                if count_z < 40:
                    z_slots[ell, q] = count_z
                    count_z += 1
                elif count_y < 80:
                    y_slots[ell, q] = count_y
                    count_y += 1
                else:
                    # remaining are unused; keep as -1
                    pass
        return z_slots, y_slots

    def _rudin_shapiro(self, n: int) -> np.ndarray:
        """Rudin–Shapiro +/-1 sequence of length n (deterministic)."""
        # Build via recursion on polynomials A_k, B_k evaluated at x=1
        # For practical purposes, generate using bit-count parity rule.
        # a(n) = (-1)^{#(overlapping '11' in binary n)}
        seq = np.empty(n, dtype=int)
        for i in range(n):
            x = i
            count = 0
            while x:
                count += (x & 3) == 3  # count '11' blocks
                x >>= 1
            seq[i] = 1 if (count % 2 == 0) else -1
        return seq.astype(float)

    def _pseudorandom_pm1(self, n: int, seed: int = 1337) -> np.ndarray:
        """Seeded pseudo-random +/-1 vector of length n (deterministic via seed)."""
        rng = np.random.RandomState(seed)
        return (2 * rng.randint(0, 2, size=n) - 1).astype(float)

    def _stride_for_layer(self, ell: int, axis: str) -> int:
        idx = ell % len(self.top3_strides)
        if axis == 'z':
            return self.top3_strides[idx]
        else:
            return self.top3_strides[(ell + 1) % len(self.top3_strides)]

    def _scale_sz(self, ell: int) -> float:
        frac = (ell * self.tau_phi) % 1.0
        return 1.0 + 0.30 * (2.0 * frac - 1.0)

    def _scale_sy(self, ell: int) -> float:
        frac = ((ell + 1) * self.tau_phi) % 1.0
        return 1.0 + 0.20 * (2.0 * frac - 1.0)

    # ----------------- PennyLane circuit builder -----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit.

        The input data x is 80-D (PCA-compressed, scaled to [0,1]). We center it,
        deterministically mask it per layer and axis, and linearly embed with
        axis-specific transforms (Walsh-derived for Z, DCT-II for Y). Each layer:
          H^{\otimes Q0} -> encoding RZ/RY -> ring IsingZZ(pi/4) -> mixer RX/RY(pi/2)

        Args:
            x (np.ndarray): input data shape (80,).
        """
        # Validate and center
        assert x.shape[0] == self.N_feat, "Input x must have shape (80,)"
        x_c = x.astype(float) - 0.5

        Q0 = self.Q0
        L = self.L_fixed

        # Build once per call: masks per layer
        for ell in range(L):
            # Layer-specific masks and scales
            sz = self._scale_sz(ell)
            sy = self._scale_sy(ell)
            stride_z = self._stride_for_layer(ell, axis='z')
            stride_y = self._stride_for_layer(ell, axis='y')

            # Determine cyclic masks (length-80) per axis
            # c_j^(ell) = F((j + ell * s) mod 80)
            idxs = (np.arange(self.N_feat, dtype=int) + ell * stride_z) % self.N_feat
            mask_z = self.F_z[idxs]
            idxs = (np.arange(self.N_feat, dtype=int) + ell * stride_y) % self.N_feat
            mask_y = self.F_y[idxs]

            xz = mask_z * x_c
            xy = mask_y * x_c

            # H layer (WHIP sandwich entry)
            for q in range(Q0):
                qml.Hadamard(wires=q)

            # Axis-specific linear embeddings
            for q in range(Q0):
                jz = int(self.z_slots[ell, q])
                jy = int(self.y_slots[ell, q])
                if jz >= 0:
                    # Z-axis: use row jz of W (0..39) with 2*pi scaling
                    theta = self.two_pi * sz * float(np.dot(self.W[jz], xz))
                    qml.RZ(phi=theta, wires=q)
                elif jy >= 0:
                    # Y-axis: use row (jy-40) of V (0..39) with pi scaling
                    vrow = jy - 40
                    theta = self.pi * sy * float(np.dot(self.V[vrow], xy))
                    qml.RY(phi=theta, wires=q)
                else:
                    # unused slot -> identity (no-op)
                    pass

            # Ring entanglement with ZZ(pi/4)
            for q in range(Q0):
                qml.IsingZZ(phi=self.zz_angle, wires=[q, (q + 1) % Q0])

            # Alternating mixers
            if ell % 2 == 0:
                for q in range(Q0):
                    qml.RX(phi=self.mixer_x_angle, wires=q)
            else:
                for q in range(Q0):
                    qml.RY(phi=self.mixer_y_angle, wires=q)

        # Any extra physical wires beyond Q0 remain idle, implementing U_logic \otimes I_extra
