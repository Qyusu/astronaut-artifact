import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Optional, Tuple
import math


class IDAX2AxisProPolarMinimaxLatinFS(BaseFeatureMap):
    """IDAX-2Axis-ProPolar-MinimaxLatin-FS feature map.

    Two-axis (Z/Y) inner-product encoding with Latin-affine scheduling and
    polar/SVD orthonormalization robustness. Works with any number of qubits.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): circuit depth (repetitions of the 2-axis block). Default: 4
        alpha_z (float, optional): encoding strength for Z-axis angles. Default: 3.141592653589793
        alpha_y (float, optional): encoding strength for Y-axis angles. Default: 1.5707963267948966
        zz_strength (float, optional): ZZ entangler strength per layer (scaled as PauliRot with 2*strength). Default: 0.9
        xx_strength (float, optional): XX entangler strength per layer (scaled as PauliRot with 2*strength). Default: 0.9
        seed (int, optional): random seed placeholder (deterministic pipeline here). Default: 13

    Notes:
        - The input x is assumed shape (80,), values in [0,1], but implementation adapts to any len(x).
        - No measurements are added; this is a pure state-preparation feature map.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 4,
        alpha_z: float = np.pi,
        alpha_y: float = np.pi / 2.0,
        zz_strength: float = 0.9,
        xx_strength: float = 0.9,
        seed: int = 13,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.alpha_z: float = float(alpha_z)
        self.alpha_y: float = float(alpha_y)
        self.zz_strength: float = float(zz_strength)
        self.xx_strength: float = float(xx_strength)
        self.seed: int = int(seed)

        # internal caches keyed by data dimension d
        self._compiled: Dict[int, Dict[str, np.ndarray]] = {}
        # schedule cache per (d, Q)
        self._sched_cache: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}

    # --------------- core linear algebra utilities ---------------
    @staticmethod
    def _next_pow2(n: int) -> int:
        return 1 << (n - 1).bit_length()

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        # Sylvester-type Hadamard, n must be power of 2
        if n == 1:
            return np.array([[1.0]])
        h2 = IDAX2AxisProPolarMinimaxLatinFS._hadamard(n // 2)
        top = np.concatenate([h2, h2], axis=1)
        bot = np.concatenate([h2, -h2], axis=1)
        H = np.concatenate([top, bot], axis=0)
        return H / math.sqrt(n)

    @staticmethod
    def _dct2(n: int) -> np.ndarray:
        # Orthonormal DCT-II (n x n)
        k = np.arange(n).reshape(-1, 1)
        m = np.arange(n).reshape(1, -1)
        C = np.sqrt(2.0 / n) * np.cos(np.pi * (m + 0.5) * k / n)
        C[0, :] = 1.0 / np.sqrt(n)
        return C

    @staticmethod
    def _units_sorted(n: int) -> List[int]:
        return [u for u in range(1, n) if math.gcd(u, n) == 1]

    @staticmethod
    def _polar_rows(W_raw: np.ndarray) -> np.ndarray:
        # Row-orthonormalization via polar decomposition (Gram-based)
        G = W_raw @ W_raw.T
        G = 0.5 * (G + G.T)
        # eigen-decomp
        vals, vecs = np.linalg.eigh(G)
        vmax = float(np.max(vals)) if vals.size > 0 else 1.0
        if vmax <= 0.0:
            vmax = 1.0
        eps = 1e-12 * vmax
        inv_sqrt = np.diag(1.0 / np.sqrt(vals + eps))
        G_inv_sqrt = vecs @ inv_sqrt @ vecs.T
        return G_inv_sqrt @ W_raw

    @staticmethod
    def _svd_procrustes_rows(W_raw: np.ndarray) -> np.ndarray:
        # Nearest orthonormal (rows) using SVD of W_raw
        U, _, Vt = np.linalg.svd(W_raw, full_matrices=False)
        return U @ Vt

    @staticmethod
    def _col_procrustes_rows(W_raw: np.ndarray) -> np.ndarray:
        # Orthonormalize columns, then transpose back (alternative)
        Uc, _, Vct = np.linalg.svd(W_raw.T, full_matrices=False)
        return (Uc @ Vct).T

    @staticmethod
    def _mu_post(W: np.ndarray, V: np.ndarray) -> float:
        # max coherence between row sets: max_{i,k} |<W_i, V_k>|
        M = np.abs(W @ V.T)
        return float(np.max(M)) if M.size > 0 else 0.0

    # --------------- candidate construction & selection ---------------
    def _build_bases(self, d: int) -> Tuple[np.ndarray, np.ndarray]:
        # V: DCT-II(d) rows (orthonormal)
        V = self._dct2(d)

        # Candidates from S (first d rows of DCT-II(N)) composed with Walsh(Hadamard) of size N
        N = max(128, self._next_pow2(d))
        C_N = self._dct2(N)
        S = C_N[:d, :]  # (d x N)
        H = self._hadamard(N)  # (N x N), rows orthonormal
        # s_j columns in S @ H^T
        SHt = S @ H.T  # (d x N)
        norms = np.linalg.norm(SHt, axis=0)
        median_norm = float(np.median(norms)) if norms.size > 0 else 1.0
        tau = max(1e-8, 0.01 * median_norm)
        valid = norms >= tau
        if np.count_nonzero(valid) < d:
            # Fallback: use leading DCT rows directly as candidates
            C_fallback = self._dct2(d)
            W_raw = C_fallback.copy()
            return W_raw, V

        # Normalized candidates C (d x Ncand)
        C_norm = SHt[:, valid] / norms[valid]
        Ncand = C_norm.shape[1]

        # Precompute coherence with V rows
        base_coh = np.max(np.abs(C_norm.T @ V), axis=1)  # (Ncand,)
        selected_idx: List[int] = []
        inter_max = np.zeros(Ncand)
        remaining = set(range(Ncand))

        for _ in range(d):
            # Objective O_j = max(base_coh[j], inter_max[j])
            if not remaining:
                break
            rem_list = sorted(list(remaining))
            O_vals = np.maximum(base_coh[rem_list], inter_max[rem_list])
            j_local = int(np.argmin(O_vals))
            j = rem_list[j_local]
            selected_idx.append(j)
            remaining.remove(j)
            # update inter_max with the new selected direction
            w = C_norm[:, j]
            sims = np.abs(C_norm.T @ w)
            inter_max = np.maximum(inter_max, sims)
            if len(selected_idx) >= d:
                break

        # Build W_raw from unnormalized SHt columns corresponding to selected normalized indices
        # We must map back from filtered indices to original SHt columns
        valid_indices = np.where(valid)[0]
        chosen_cols = valid_indices[np.array(selected_idx, dtype=int)]
        if len(chosen_cols) < d:
            # pad with DCT rows if needed
            pad = d - len(chosen_cols)
            extra = self._dct2(d)[:pad, :]  # pad rows
            W_raw = np.vstack([SHt[:, chosen_cols].T, extra])
        else:
            W_raw = SHt[:, chosen_cols[:d]].T  # (d x d)

        # Orthonormalization candidates
        W_polar = self._polar_rows(W_raw)
        W_svd = self._svd_procrustes_rows(W_raw)
        W_col = self._col_procrustes_rows(W_raw)

        mu_p = self._mu_post(W_polar, V)
        mu_s = self._mu_post(W_svd, V)
        mu_c = self._mu_post(W_col, V)

        # Choose best by minimal mu; tie-break by smaller rotation from W_raw; then prefer polar
        mus = [mu_p, mu_s, mu_c]
        Ws = [W_polar, W_svd, W_col]
        best_idx = int(np.argmin(mus))
        best_mu = mus[best_idx]
        tied = [i for i, m in enumerate(mus) if abs(m - best_mu) <= 1e-12]
        if len(tied) > 1:
            diffs = [np.linalg.norm(Ws[i] - W_raw) for i in tied]
            j2 = int(np.argmin(diffs))
            best_idx = tied[j2]
        # prefer polar if still tied in floating point sense
        if best_idx not in (0, 1, 2):
            best_idx = 0

        W = Ws[best_idx]
        return W, V

    # --------------- Latin schedule ---------------
    def _coverage_cv(self, counts: np.ndarray) -> float:
        mean = float(np.mean(counts)) if counts.size > 0 else 1.0
        std = float(np.std(counts)) if counts.size > 0 else 0.0
        return 0.0 if mean == 0.0 else std / mean

    def _build_schedule(self, d: int, Q: int) -> Dict[str, np.ndarray]:
        key = (d, Q)
        if key in self._sched_cache:
            return self._sched_cache[key]

        units = self._units_sorted(d)
        if len(units) == 0:
            units = [1]
        slopes = np.array([units[i % len(units)] for i in range(self.layers)], dtype=int)

        # choose t_Z, t_Y coprime to d
        t_candidates = [11, 13, 17, 19, 23, 29, 31, 37]
        t_Z = next((t for t in t_candidates if math.gcd(t, d) == 1), 11)
        t_Y = next((t for t in t_candidates[::-1] if math.gcd(t, d) == 1), 13)

        # candidate scrambles from U(d)
        cand_s = [1, 3, 7, 9, 11, 13, 17, 19]
        cand_s = [s for s in cand_s if math.gcd(s, d) == 1] or [1]

        def choose_s(axis: str) -> int:
            best_s = cand_s[0]
            best_cv = float("inf")
            for s in cand_s:
                counts = np.zeros(d, dtype=int)
                for ell in range(self.layers):
                    a = int(slopes[ell])
                    b = (ell * (t_Z if axis == "Z" else t_Y)) % d
                    for q in range(Q):
                        idx = (s * (a * q + b)) % d
                        counts[idx] += 1
                cv = self._coverage_cv(counts)
                if cv < best_cv - 1e-12 or (abs(cv - best_cv) <= 1e-12 and s < best_s):
                    best_cv = cv
                    best_s = s
            return best_s

        s_Z = choose_s("Z")
        s_Y = choose_s("Y")

        # build final index maps
        idx_Z = np.zeros((self.layers, Q), dtype=int)
        idx_Y = np.zeros((self.layers, Q), dtype=int)
        for ell in range(self.layers):
            a = int(slopes[ell])
            bZ = (ell * t_Z) % d
            bY = (ell * t_Y) % d
            for q in range(Q):
                idx_Z[ell, q] = (s_Z * (a * q + bZ)) % d
                idx_Y[ell, q] = (s_Y * (a * q + bY)) % d

        sched = {
            "slopes": slopes,
            "t_Z": np.array([t_Z], dtype=int),
            "t_Y": np.array([t_Y], dtype=int),
            "s_Z": np.array([s_Z], dtype=int),
            "s_Y": np.array([s_Y], dtype=int),
            "idx_Z": idx_Z,
            "idx_Y": idx_Y,
        }
        self._sched_cache[key] = sched
        return sched

    def _ensure_compiled(self, d: int) -> None:
        if d in self._compiled:
            return
        W, V = self._build_bases(d)
        self._compiled[d] = {"W": W, "V": V}

    # --------------- entanglers ---------------
    def _ring_entangle(self, op: str, strength: float) -> None:
        # op in {"ZZ","XX"}; use PauliRot with angle = 2*strength
        Q = self.n_qubits
        for q in range(Q):
            qn = (q + 1) % Q
            qml.PauliRot(theta=2.0 * float(strength), pauli_word=op, wires=[q, qn])

    # --------------- feature map circuit ---------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        d = int(x.shape[0])
        self._ensure_compiled(d)
        W = self._compiled[d]["W"]  # (d x d)
        V = self._compiled[d]["V"]  # (d x d)
        sched = self._build_schedule(d=d, Q=self.n_qubits)
        idx_Z = sched["idx_Z"]
        idx_Y = sched["idx_Y"]

        # center input around 0
        x_c = x.astype(float) - 0.5

        Q = self.n_qubits
        L = self.layers

        for ell in range(L):
            # Z-axis block
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
            self._ring_entangle(op="ZZ", strength=self.zz_strength)
            # angles for Z
            thetas_z = np.zeros(Q)
            for q in range(Q):
                i = int(idx_Z[ell, q])
                thetas_z[q] = self.alpha_z * float(W[i, :].dot(x_c))
            for q in range(Q):
                qml.RZ(phi=float(thetas_z[q]), wires=q)
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Y-axis block
            thetas_y = np.zeros(Q)
            for q in range(Q):
                i = int(idx_Y[ell, q])
                thetas_y[q] = self.alpha_y * float(V[i, :].dot(x_c))
            for q in range(Q):
                qml.RY(phi=float(thetas_y[q]), wires=q)
            self._ring_entangle(op="XX", strength=self.xx_strength)

        # No measurements here (feature map only).
