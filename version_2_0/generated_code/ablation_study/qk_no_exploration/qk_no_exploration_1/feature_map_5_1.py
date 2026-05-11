import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class CodeMixFEESF(BaseFeatureMap):
    """CodeMix-FE-ESF (Final): Fixed-L ±1 Linear Code‑Projection with Min‑Angle Guard
    and Deterministic Row‑Selected Hadamard feature map.

    This implementation follows the provided idea:
    - Fixed L = 14 layers
    - Rotation sweeps per layer in order: Z, X, Y; over qubits 0..n-1
    - Row-selected Hadamard codebook C_base (80x80, entries in {±1}) via greedy coherence minimization
    - Per-layer code transform C_l = P_l C_base D_l with deterministic row permutation and column sign map
    - Guarded incommensurate angle schedule with min-angle ε and global scale λ
    - Entangler per layer: E_l = F_l^† (product over edges of IsingZZ(phi)) F_l
      with F_l built from G ∈ {I, H, SH} using g(i,l)=(i+t_l) mod 3, t_l=(l-1) mod 3
    - Delta offsets for edges cycle through {1,2,4}

    Args:
        n_qubits (int): number of qubits
        L (int, optional): number of layers (depth). Defaults to 14.
        lambda_strength (float, optional): λ scaling of rotation angles. Defaults to 0.38.
        epsilon (float, optional): ε min-angle guard (fraction). Defaults to 0.08.
        entangler_strength (float, optional): ZZ entangling angle (phi). Defaults to 0.9.
        use_mixer (bool, optional): Whether to use a fixed orthonormal mixer Q_l. Defaults to False (identity).

    Notes:
        - Input x is expected as an 80-dim vector with values in [0,1].
        - No measurements are performed inside this feature map.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 14,
        lambda_strength: float = 0.38,
        epsilon: float = 0.08,
        entangler_strength: float = 0.9,
        use_mixer: bool = False,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = int(L)
        self.lambda_strength: float = float(lambda_strength)
        self.epsilon: float = float(epsilon)
        self.entangler_strength: float = float(entangler_strength)
        self.use_mixer: bool = bool(use_mixer)

        # fixed constants
        self.d: int = 80  # feature dimension after PCA
        self.sqrt_d: float = float(np.sqrt(self.d))
        self.pi: float = float(np.pi)
        # incommensurate constants for axes
        self.kappa_Z: float = float(np.sqrt(2.0))
        self.kappa_X: float = float((1.0 + np.sqrt(5.0)) / 2.0)  # golden ratio
        self.kappa_Y: float = float(np.sqrt(3.0))
        self.delta_choices: Tuple[int, ...] = (1, 2, 4)

        # thresholds for codebook diagnostics (deterministic fallback)
        self.mu_thresh: float = 0.25
        self.cond_thresh: float = 50.0

        # build primary codebook (80x80) via row-selected Sylvester Hadamard H_128
        self.C_base: np.ndarray = self._build_primary_codebook()

        # optional fixed mixer Q_l (orthonormal). Here: identity by default.
        # If extended in the future, one could set a deterministic orthonormal set per layer.
        self.Q_list: List[np.ndarray] = [np.eye(self.d, dtype=float) for _ in range(self.L)]

    # ---------------------- core feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the CodeMix-FE-ESF feature map.
        The input data is a sample of MNIST image data decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure correct shape
        if x is None:
            raise ValueError("Input x must not be None.")
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.d:
            raise ValueError(f"Input x must have shape ({self.d},), got {x.shape}.")

        n = self.n_qubits
        # layer loop: rotations first (Z->X->Y), then entangler
        for l in range(1, self.L + 1):
            # precompute alpha per axis
            alpha_Z = self._alpha(self.kappa_Z, l)
            alpha_X = self._alpha(self.kappa_X, l)
            alpha_Y = self._alpha(self.kappa_Y, l)

            # choose layer mixer Q_l (identity by default)
            Qx = self.Q_list[l - 1] @ x if self.use_mixer else x

            # rotation sweeps in order Z, X, Y
            # axis index convention for s(l,a,q): Z->1, X->2, Y->3
            # Z rotations
            a_idx = 1
            for q in range(n):
                s = self._s_index(l, a_idx, q, n)
                row_idx = self._row_index(s)
                w = self._code_row_vector(l, row_idx)  # {±1} vector length d
                dot = float(np.dot(w, Qx) / self.sqrt_d)
                theta = alpha_Z * dot
                qml.RZ(phi=theta, wires=q)

            # X rotations
            a_idx = 2
            for q in range(n):
                s = self._s_index(l, a_idx, q, n)
                row_idx = self._row_index(s)
                w = self._code_row_vector(l, row_idx)
                dot = float(np.dot(w, Qx) / self.sqrt_d)
                theta = alpha_X * dot
                qml.RX(phi=theta, wires=q)

            # Y rotations
            a_idx = 3
            for q in range(n):
                s = self._s_index(l, a_idx, q, n)
                row_idx = self._row_index(s)
                w = self._code_row_vector(l, row_idx)
                dot = float(np.dot(w, Qx) / self.sqrt_d)
                theta = alpha_Y * dot
                qml.RY(phi=theta, wires=q)

            # entangler: E_l = F_l^† (∏_edges IsingZZ(phi)) F_l
            self._apply_frames(l)
            delta = self.delta_choices[(l - 1) % len(self.delta_choices)]
            for (u, v) in self._edge_list(n, delta):
                qml.IsingZZ(phi=self.entangler_strength, wires=[u, v])
            self._apply_inverse_frames(l)

    # ---------------------- helpers: scheduling and angles ----------------------
    def _s_index(self, l: int, a_idx: int, q: int, n: int) -> int:
        # s(l,a,q) = (l−1)*3n + (a_idx−1)*n + (q−1) + 1, with q passed 0-based here
        return (l - 1) * 3 * n + (a_idx - 1) * n + q + 1

    def _row_index(self, s: int) -> int:
        # rowIndex(s) = s if s<=80 else ((s-1) mod 80)+1
        return s if s <= self.d else ((s - 1) % self.d) + 1

    def _alpha(self, kappa_a: float, l: int) -> float:
        # guarded incommensurate scalar schedule: c_a(l) = λπ [ ε + (1−2ε) * frac(l κ_a) ]
        frac = float((l * kappa_a) - np.floor(l * kappa_a))
        return self.lambda_strength * self.pi * (self.epsilon + (1.0 - 2.0 * self.epsilon) * frac)

    # ---------------------- helpers: codebook and transforms ----------------------
    def _build_primary_codebook(self) -> np.ndarray:
        # build Sylvester Hadamard H_128 (±1) and select 80 rows greedily to form C_base (80x80)
        H128 = self._sylvester_hadamard(128)  # shape (128,128), dtype int8 in {+1,-1}
        H80 = H128[:, : self.d]  # project to first 80 columns
        selected_rows = self._greedy_row_selection(H80, target_rows=self.d)
        C_base = H80[selected_rows, :]  # (80,80)

        # diagnostics
        mu_row, mu_mean, cond_num = self._codebook_diagnostics(C_base)
        if (mu_row > self.mu_thresh) or (cond_num > self.cond_thresh):
            # fallback to Legendre-based construction (prime length p >= 80, e.g., p=83)
            C_base = self._build_legendre_codebook()
        return C_base.astype(np.int8, copy=False)

    def _build_legendre_codebook(self) -> np.ndarray:
        p = 83  # smallest prime >= 80
        base_seq = np.empty(p, dtype=np.int8)
        base_seq[0] = 1
        for j in range(1, p):
            # Euler's criterion: j^((p-1)/2) mod p in {1, p-1} for residues/non-residues
            e = pow(j, (p - 1) // 2, p)
            base_seq[j] = 1 if e == 1 else -1
        # circulant family of length-p rows, then truncate to 80 columns
        candidates = np.empty((p, self.d), dtype=np.int8)
        for r in range(p):
            row = np.roll(base_seq, r)
            candidates[r, :] = row[: self.d]
        selected_rows = self._greedy_row_selection(candidates, target_rows=self.d)
        C_base = candidates[selected_rows, :]
        return C_base.astype(np.int8, copy=False)

    def _sylvester_hadamard(self, m: int) -> np.ndarray:
        if m & (m - 1) != 0:
            raise ValueError("Sylvester Hadamard requires power-of-two size.")
        H = np.array([[1]], dtype=np.int8)
        k = 1
        while k < m:
            # H_{2n} = [[H_n, H_n],[H_n, -H_n]]
            top = np.concatenate((H, H), axis=1)
            bottom = np.concatenate((H, -H), axis=1)
            H = np.concatenate((top, bottom), axis=0).astype(np.int8, copy=False)
            k *= 2
        return H

    def _greedy_row_selection(self, A: np.ndarray, target_rows: int) -> List[int]:
        # A: candidate rows (M x d) with entries ±1; select 'target_rows' rows minimizing max coherence
        M, d = A.shape
        if target_rows > M:
            raise ValueError("target_rows cannot exceed number of candidates")
        # deterministic: start with row 0
        selected = [0]
        remaining = [i for i in range(1, M)]
        # normalized inner product by d
        for _ in range(1, target_rows):
            best_r = None
            best_val = np.inf
            for r in remaining:
                # compute max |<A[r], A[s]>| over selected s (normalized by d)
                dots = np.abs(A[r].astype(np.int32) @ A[selected].T.astype(np.int32)) / float(d)
                max_coh = float(np.max(dots))
                if max_coh < best_val - 1e-12:
                    best_val = max_coh
                    best_r = r
                elif abs(max_coh - best_val) <= 1e-12 and r < (best_r if best_r is not None else M + 1):
                    best_r = r
            selected.append(best_r)
            remaining.remove(best_r)
        return selected

    def _codebook_diagnostics(self, C: np.ndarray) -> Tuple[float, float, float]:
        # mutual coherence and condition number diagnostics
        d = C.shape[1]
        # compute normalized Gram of rows
        G = (C @ C.T).astype(float) / float(d)
        # off-diagonal absolute values
        mask = ~np.eye(G.shape[0], dtype=bool)
        off = np.abs(G[mask])
        mu_row = 0.0 if off.size == 0 else float(np.max(off))
        mu_mean = 0.0 if off.size == 0 else float(np.mean(off))
        # condition number via singular values
        svals = np.linalg.svd(C.astype(float), compute_uv=False)
        smin = float(np.min(svals)) if svals.size > 0 else 0.0
        smax = float(np.max(svals)) if svals.size > 0 else 0.0
        cond = (smax / smin) if smin > 1e-12 else np.inf
        _ = mu_mean  # retained for completeness; not used further
        return mu_row, mu_mean, float(cond)

    def _code_row_vector(self, l: int, row_idx_1based: int) -> np.ndarray:
        # C_l = P_l C_base D_l
        # P_l: deterministic row rotation by shift_rows = (13*l) mod 80
        # D_l: column sign map: alternating signs shifted by l
        shift_rows = (13 * l) % self.d
        pos = (row_idx_1based - 1 - shift_rows) % self.d
        base_row = self.C_base[pos, :].astype(np.int8, copy=False)
        # D_l columns: (-1)^( (j + l) mod 2 )
        j = np.arange(self.d, dtype=int)
        D_cols = np.where(((j + l) % 2) == 0, 1, -1).astype(np.int8, copy=False)
        row = (base_row * D_cols).astype(np.float64, copy=False)
        return row

    # ---------------------- helpers: frames and entanglers ----------------------
    def _apply_frames(self, l: int) -> None:
        # g(i,l) = (i + t_l) mod 3; t_l = (l-1) mod 3; G_0=I, G_1=H, G_2=SH (S then H)
        t_l = (l - 1) % 3
        for i in range(self.n_qubits):
            g = (i + t_l) % 3
            if g == 1:
                qml.Hadamard(wires=i)
            elif g == 2:
                qml.S(wires=i)
                qml.Hadamard(wires=i)
            # g == 0: identity (no-op)

    def _apply_inverse_frames(self, l: int) -> None:
        # inverse of H is H; inverse of SH (S then H) is H then S†
        t_l = (l - 1) % 3
        for i in range(self.n_qubits):
            g = (i + t_l) % 3
            if g == 1:
                qml.Hadamard(wires=i)
            elif g == 2:
                qml.Hadamard(wires=i)
                qml.adjoint(qml.S)(wires=i)
            # g == 0: identity

    def _edge_list(self, n: int, delta: int) -> List[Tuple[int, int]]:
        # unique undirected edges E_Δ = { {q, (q+Δ) mod n} }
        edges = set()
        for q in range(n):
            v = (q + delta) % n
            u, w = (q, v) if q < v else (v, q)
            if u != w:
                edges.add((u, w))
        # deterministic lexicographic order
        return sorted(edges)
