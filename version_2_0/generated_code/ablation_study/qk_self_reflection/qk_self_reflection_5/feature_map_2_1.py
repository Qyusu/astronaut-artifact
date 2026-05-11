import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional, Sequence
import math


class ECRMuSCATWHRefinedFeatureMap(BaseFeatureMap):
    """ECR-MuSCAT-WH (refined) feature map with echoed CRX/CRY blocks,
    Walsh–Hadamard masks, chirps, and deterministic orthonormal row blocks.

    Deterministic, non-trainable and linear in the input x. Works for any number of qubits.

    Args:
        n_qubits (int): number of qubits
        L (int, optional): number of echoed layers (depth). Defaults to 3.
        T (int, optional): coverage multiplicity factor used to size the row pool M=2^ceil(log2(d*T)). Defaults to 4.
        block_size (int, optional): block size for Gram–Schmidt orthonormalization. Defaults to 8.
        gamma_x (Optional[Sequence[float]], optional): per-layer CRX coefficients. Defaults to a descending schedule if None.
        gamma_y (Optional[Sequence[float]], optional): per-layer CRY coefficients. Defaults to a descending schedule if None.
        rswap (int, optional): deterministic row-index local swap offset between CRX and CRY within an echo. Defaults to 3.
        tau_coh (float, optional): coherence pruning threshold for row pool. Defaults to 0.85.
        tau_mean (float, optional): mean-bias pruning threshold for row pool. Defaults to 0.30.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 3,
        T: int = 4,
        block_size: int = 8,
        gamma_x: Optional[Sequence[float]] = None,
        gamma_y: Optional[Sequence[float]] = None,
        rswap: int = 3,
        tau_coh: float = 0.85,
        tau_mean: float = 0.30,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.d: int = 80  # input feature dimension (PCA-compressed MNIST)
        self.L: int = int(L)
        self.T_cover: int = int(T)
        self.block_size: int = int(block_size)
        self.rswap: int = int(rswap)
        self.tau_coh: float = float(tau_coh)
        self.tau_mean: float = float(tau_mean)

        # layer coefficients (descending schedule by default)
        if gamma_x is None:
            # Good empirical schedule; capped to length L
            base = [0.26, 0.22, 0.18, 0.14, 0.12]
            self.gamma_x = np.array(base[: self.L], dtype=float)
        else:
            self.gamma_x = np.array(gamma_x, dtype=float)
            if self.gamma_x.size < self.L:
                # pad with last value if shorter
                self.gamma_x = np.pad(self.gamma_x, (0, self.L - self.gamma_x.size), mode="edge")

        if gamma_y is None:
            base = [0.24, 0.20, 0.16, 0.14, 0.12]
            self.gamma_y = np.array(base[: self.L], dtype=float)
        else:
            self.gamma_y = np.array(gamma_y, dtype=float)
            if self.gamma_y.size < self.L:
                self.gamma_y = np.pad(self.gamma_y, (0, self.L - self.gamma_y.size), mode="edge")

        # Row-pool size M = next power of two >= d * T
        self.M: int = int(2 ** int(np.ceil(np.log2(self.d * self.T_cover))))

        # Deterministic constants for row indexing (co-prime-ish to diversify coverage)
        self._c_a1 = 73
        self._c_b1 = 97
        self._c_c1 = 31
        self._c_d1 = 11

        # Build deterministic row pool and per-row scales
        W = self._build_row_pool(self.d, self.M, self.block_size, self.tau_coh, self.tau_mean)
        self.W: np.ndarray = W  # shape (M, d), rows L2-normalized
        self.row_l1: np.ndarray = np.sum(np.abs(self.W), axis=1)

        # Per-row scale s(w) = min(1, c / ||w||_1), with c chosen conservatively
        gamma_max = float(max(np.max(self.gamma_x), np.max(self.gamma_y)))
        c_bound = 0.8 * np.pi / gamma_max
        c_balanced = np.sqrt(self.d) * 0.9
        c = float(min(c_bound, c_balanced))  # keeps worst-case angles <= 0.8*pi, improves balance
        self.row_scale: np.ndarray = np.where(self.row_l1 > 1e-12, np.minimum(1.0, c / self.row_l1), 1.0)

        # Layer Walsh–Hadamard masks (deterministic, high Hamming distance)
        self.layer_masks: List[np.ndarray] = self._select_wh_masks(d=self.d, L=self.L)

        # Precompute per-layer wire permutations P_l(q) = (p_l * q + o_l) mod n
        self._plist, self._olist = self._make_layer_permutations(self.n_qubits, self.L)

        # Precompute chord steps (multi-scale ring chords)
        self.chords: List[int] = self._compute_chords(self.n_qubits)

    # ------------------------------- helper builders ---------------------------------
    def _compute_chords(self, n: int) -> List[int]:
        steps = set()
        if n >= 2:
            steps.add(1)
        if n >= 3:
            steps.add(max(1, n // 2))
        if n >= 4:
            steps.add(max(1, n // 3))
        if n >= 5:
            steps.add(max(1, n // 4))
        steps = {s for s in steps if 0 < s < n}
        return sorted(steps)

    def _popcount_uint32(self, arr: np.ndarray) -> np.ndarray:
        """Vectorized popcount for uint32 arrays using bitwise trick (no Python int.bit_count)."""
        x = arr.astype(np.uint32)
        x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
        x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
        x = (x + (x >> np.uint32(4))) & np.uint32(0x0F0F0F0F)
        x = (x * np.uint32(0x01010101)) >> np.uint32(24)
        return x.astype(np.int32)

    def _hadamard_signs(self, P: int) -> np.ndarray:
        """Return a P x P Hadamard (Walsh) matrix with entries in {+1,-1} using binary parity.
        Rows/cols indexed in natural order (sequencies differ but deterministic)."""
        idx = np.arange(P, dtype=np.uint32)
        I = idx[:, None]
        J = idx[None, :]
        M = (I & J).astype(np.uint32)
        pop = self._popcount_uint32(M)
        H = 1 - 2 * (pop & 1)
        return H.astype(int)

    def _select_wh_masks(self, d: int, L: int) -> List[np.ndarray]:
        P = 1
        while P < 128:
            P *= 2
        H = self._hadamard_signs(P)
        # Exclude DC row (all +1)
        candidates = list(range(1, P))
        chosen: List[int] = []
        # Greedy farthest-point sampling by Hamming distance (on first d bits)
        def hamming(a: np.ndarray, b: np.ndarray) -> int:
            return int(np.sum(a[:d] != b[:d]))

        # start with a deterministic first row (index 1)
        chosen.append(1)
        while len(chosen) < L:
            best_idx = None
            best_score = -1
            for idx in candidates:
                if idx in chosen:
                    continue
                score = min(hamming(H[idx], H[j]) for j in chosen)
                if score > best_score:
                    best_score = score
                    best_idx = idx
            chosen.append(best_idx)  # type: ignore[arg-type]
        masks = [H[i, :d].astype(float) for i in chosen]
        return masks

    def _normalize_rows(self, rows: List[np.ndarray]) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for r in rows:
            v = np.array(r, dtype=float).reshape(-1)
            # de-bias slightly then L2 normalize
            m = float(np.mean(v))
            v = v - m
            nrm = float(np.linalg.norm(v) + 1e-12)
            out.append(v / nrm)
        return out

    def _blockwise_qr(self, rows: List[np.ndarray], block_size: int) -> List[np.ndarray]:
        ortho: List[np.ndarray] = []
        # chunk rows and orthonormalize within each block (deterministic Householder QR on M^T)
        for i in range(0, len(rows), block_size):
            blk = rows[i : i + block_size]
            if len(blk) == 0:
                continue
            B = np.stack(self._normalize_rows(blk), axis=0)  # shape (b, d)
            # QR on transpose to orthonormalize rows
            Q, _ = np.linalg.qr(B.T, mode="reduced")  # Q: (d, b)
            Rblk = Q.T  # (b, d) orthonormal rows
            for k in range(Rblk.shape[0]):
                ortho.append(Rblk[k].copy())
        return ortho

    def _prune_rows(self, R: np.ndarray, tau_coh: float, tau_mean: float) -> np.ndarray:
        # mean-bias pruning
        mean_abs = np.abs(np.mean(R, axis=1))
        keep = mean_abs <= float(tau_mean)
        Rf = R[keep]
        if Rf.shape[0] == 0:
            Rf = R
        # coherence pruning using Gram matrix
        Rf = np.nan_to_num(Rf, nan=0.0, posinf=0.0, neginf=0.0)
        G = np.abs(Rf @ Rf.T)
        np.fill_diagonal(G, 0.0)
        coh = np.max(G, axis=1)
        keep2 = coh <= float(tau_coh)
        Rf2 = Rf[keep2]
        if Rf2.shape[0] == 0:
            Rf2 = Rf
        return Rf2

    def _circular_shift(self, v: np.ndarray, s: int) -> np.ndarray:
        s = int(s) % v.size
        if s == 0:
            return v.copy()
        return np.concatenate([v[-s:], v[:-s]])

    def _build_raw_pool(self, d: int) -> List[np.ndarray]:
        rows: List[np.ndarray] = []
        x = np.arange(d, dtype=float)
        # multi-scale localized windows (Gaussian/Hann hybrids)
        scales = [4, 6, 8, 10, 12, 16, 20]
        for s in scales:
            step = max(1, s // 2)
            sigma = max(1.0, s / 3.0)
            for c in range(0, d, step):
                g = np.exp(-0.5 * ((x - c) / sigma) ** 2)
                w = 0.5 * (1 - np.cos(2 * np.pi * np.clip((x - (c - s / 2)) / max(s, 1e-12), 0, 1)))
                win = g * w
                rows.append(win)
                # small circular shifts to enrich pool
                rows.append(self._circular_shift(win, step // 2))
        # harmonic rows (cos/sin) with multiple phase offsets
        freqs = list(range(1, 31))  # 30 frequencies
        phases = [0.0, 0.25 * np.pi, 0.5 * np.pi, 0.75 * np.pi]
        for k in freqs:
            w = 2 * np.pi * k / d
            for phi in phases:
                rows.append(np.cos(w * x + phi))
                rows.append(np.sin(w * x + phi))
        # chirped rows (quadratic phase) with modest rates
        base_k = [3, 5, 7, 9, 11]
        rates = [0.5, 1.0, 1.5, 2.0]
        for k in base_k:
            for r in rates:
                phase = 2 * np.pi * (k * x / d + 0.5 * r * (x / d) ** 2)
                rows.append(np.cos(phase))
                rows.append(np.sin(phase))
                # add a circular shift variant
                rows.append(self._circular_shift(np.cos(phase), 3))
                rows.append(self._circular_shift(np.sin(phase), 5))
        return rows

    def _complete_pool_to_M(self, R: np.ndarray, M: int, d: int) -> np.ndarray:
        if R.shape[0] >= M:
            return R[:M].copy()
        needed = M - R.shape[0]
        # Fill with truncated Walsh rows (different from layer masks)
        P = 1
        while P < max(256, 2 * M):
            P *= 2
        H = self._hadamard_signs(P)
        fill: List[np.ndarray] = []
        # skip DC row, iterate deterministically
        for rid in range(1, P):
            v = H[rid, :d].astype(float)
            v = v - np.mean(v)
            v /= (np.linalg.norm(v) + 1e-12)
            fill.append(v)
            if len(fill) >= needed:
                break
        if len(fill) < needed:
            # pad with repeated but orthogonalized variants if ever needed
            more = [R[i % R.shape[0]].copy() for i in range(needed - len(fill))]
            fill.extend(more)
        F = np.stack(fill, axis=0)
        return np.concatenate([R, F], axis=0)[:M]

    def _build_row_pool(
        self,
        d: int,
        M: int,
        block_size: int,
        tau_coh: float,
        tau_mean: float,
    ) -> np.ndarray:
        raw = self._build_raw_pool(d)
        ortho_rows = self._blockwise_qr(raw, block_size)
        R = np.stack(self._normalize_rows(ortho_rows), axis=0)
        R = self._prune_rows(R, tau_coh=tau_coh, tau_mean=tau_mean)
        R = self._complete_pool_to_M(R, M, d)
        # final L2 normalization (safety)
        R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
        R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
        return R

    def _make_layer_permutations(self, n: int, L: int) -> Tuple[List[int], List[int]]:
        def gcd(a: int, b: int) -> int:
            while b:
                a, b = b, a % b
            return a
        plist: List[int] = []
        offs: List[int] = []
        # choose co-prime multipliers deterministically (odd integers)
        cand = 1
        while len(plist) < L:
            if gcd(cand, max(1, n)) == 1:
                plist.append(cand)
                offs.append(len(plist) % n if n > 0 else 0)
            cand += 2  # odd numbers
        return plist, offs

    def _edges_for_layer(self, l: int) -> List[Tuple[int, int]]:
        """Unique undirected edges for the entangler graph on a ring with chords.
        Oriented as (i->j) with i<j to keep determinism and avoid duplicates."""
        n = self.n_qubits
        if n <= 1:
            return []
        p = self._plist[l % len(self._plist)]
        o = self._olist[l % len(self._olist)]
        perm = [int((p * q + o) % n) for q in range(n)]
        edges_set = set()
        for s in self.chords:
            for q in range(n):
                i = perm[q]
                j = perm[(q + s) % n]
                a, b = (i, j) if i < j else (j, i)
                if a != b:
                    edges_set.add((a, b))
        edges = sorted(list(edges_set))
        return edges

    def _apply_twirls(self, l: int, inverse: bool = False) -> None:
        # Deterministic per-qubit twirl: H or H S^†, then undo later
        for q in range(self.n_qubits):
            alt = ((q + l) % 2 == 1)
            if not inverse:
                # forward twirl T_l
                qml.Hadamard(wires=q)
                if alt:
                    qml.adjoint(qml.S)(wires=q)
            else:
                # inverse T_l^†
                if alt:
                    qml.S(wires=q)
                qml.Hadamard(wires=q)

    # ------------------------------- main feature map -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the refined ECR-MuSCAT-WH feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure shape and type
        xv = np.asarray(x, dtype=float).reshape(-1)
        if xv.size != self.d:
            # Robustness: if unexpected size, clip or pad deterministically (should not happen in pipeline)
            if xv.size > self.d:
                xv = xv[: self.d]
            else:
                xv = np.pad(xv, (0, self.d - xv.size), mode="constant")

        # Precompute projs per layer: proj[l, k] = (m_l ⊙ w_k)^T x = w_k^T (m_l ⊙ x)
        projs: List[np.ndarray] = []
        for l in range(self.L):
            x_mask = self.layer_masks[l] * xv
            x_mask = np.nan_to_num(x_mask, nan=0.0, posinf=0.0, neginf=0.0)
            projs.append(self.W @ x_mask)

        # Build layers
        for l in range(self.L):
            # Twirl T_l
            self._apply_twirls(l=l, inverse=False)

            # Entangler edges for this layer
            edges = self._edges_for_layer(l)

            # First CZ layer (echo begin)
            for (i, j) in edges:
                qml.CZ(wires=[i, j])

            # Controlled rotations between echoes
            for (i, j) in edges:
                # deterministic row indices for this oriented edge
                idx1 = (self._c_a1 * l + self._c_b1 * i + self._c_c1 * j + self._c_d1) % self.M
                idx2 = (idx1 + self.rswap) % self.M
                alpha = float(self.gamma_x[l] * self.row_scale[idx1] * projs[l][idx1])
                beta = float(self.gamma_y[l] * self.row_scale[idx2] * projs[l][idx2])
                qml.CRX(alpha, wires=[i, j])
                qml.CRY(beta, wires=[j, i])

            # Second CZ layer (echo end)
            for (i, j) in edges:
                qml.CZ(wires=[i, j])

            # Undo twirl T_l^†
            self._apply_twirls(l=l, inverse=True)
