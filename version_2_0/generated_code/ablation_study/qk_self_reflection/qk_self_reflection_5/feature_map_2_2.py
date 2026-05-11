import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional, Sequence


class WCEMPlusFeatureMap(BaseFeatureMap):
    """WCEM+: Walsh–Chirped Echo Mix with deterministic RX/RY echo and partial ECR+iSWAP layers.

    Linear, non-trainable angles from fixed deterministic projections of x. Device-agnostic and
    scalable to any qubit count; defaults target a 10-qubit noiseless simulator.

    Args:
        n_qubits (int): number of qubits (dynamic; any n>=1)
        L (int, optional): number of layers. Defaults to 4 (balanced, A–B–A–B).
        preset (str, optional): 'balanced' or 'conservative'. Controls chords and scales. Defaults to 'balanced'.
        T (int, optional): coverage multiplicity for pool size M >= d*T (next power of two). Defaults to 4.
        tau_mean (float, optional): mean-bias pruning threshold for row pool. Defaults to 0.35.
        tau_coh (float, optional): coherence pruning threshold. Defaults to 0.90.
        rswap (int, optional): local row-index offset between CRX/CRY within Type-B. Defaults to 2.
        block_size (int, optional): orthonormalization block size for rows. Defaults to 8.
        gamma_rx (Optional[Sequence[float]], optional): per-layer RX scale (Type-A). If None, set by preset.
        gamma_ry (Optional[Sequence[float]], optional): per-layer RY scale (Type-A). If None, set by preset.
        gamma_cx (Optional[Sequence[float]], optional): per-layer CRX scale (Type-B). If None, set by preset.
        gamma_cy (Optional[Sequence[float]], optional): per-layer CRY scale (Type-B). If None, set by preset.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 4,
        preset: str = "balanced",
        T: int = 4,
        tau_mean: float = 0.35,
        tau_coh: float = 0.90,
        rswap: int = 2,
        block_size: int = 8,
        gamma_rx: Optional[Sequence[float]] = None,
        gamma_ry: Optional[Sequence[float]] = None,
        gamma_cx: Optional[Sequence[float]] = None,
        gamma_cy: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.d: int = 80
        self.L: int = int(L)
        self.preset: str = str(preset).lower()
        self.T_cover: int = int(T)
        self.tau_mean: float = float(tau_mean)
        self.tau_coh: float = float(tau_coh)
        self.rswap: int = int(rswap)
        self.block_size: int = int(block_size)

        # schedules by preset (defaults chosen for strong performance under 10q noiseless sim)
        if self.preset not in ("balanced", "conservative"):
            self.preset = "balanced"
        if self.preset == "balanced":
            default_rx = [0.24, 0.22, 0.20, 0.18]
            default_ry = [0.22, 0.20, 0.18, 0.18]
            default_cx = [0.22, 0.20, 0.18, 0.18]
            default_cy = [0.20, 0.18, 0.18, 0.16]
        else:  # conservative
            # fewer/lower scales to mitigate overfitting
            self.L = min(self.L, 2)
            default_rx = [0.18, 0.16]
            default_ry = [0.18, 0.16]
            default_cx = [0.18, 0.16]
            default_cy = [0.18, 0.16]

        def pad(arr: Sequence[float], L: int) -> np.ndarray:
            a = np.array(arr, dtype=float)
            if a.size >= L:
                return a[:L]
            if a.size == 0:
                a = np.array([0.18], dtype=float)
            return np.pad(a, (0, L - a.size), mode="edge")

        self.gamma_rx = pad(default_rx if gamma_rx is None else gamma_rx, self.L)
        self.gamma_ry = pad(default_ry if gamma_ry is None else gamma_ry, self.L)
        self.gamma_cx = pad(default_cx if gamma_cx is None else gamma_cx, self.L)
        self.gamma_cy = pad(default_cy if gamma_cy is None else gamma_cy, self.L)

        # pool size M = next power of two >= d*T
        self.M: int = int(2 ** int(np.ceil(np.log2(self.d * self.T_cover))))

        # deterministic constants for modular row indexing
        self._qa, self._qb, self._qc = 131, 197, 59   # per-qubit indices
        self._ea, self._eb, self._ec, self._ed = 181, 193, 127, 83  # per-edge indices

        # build row pool and per-row scaling
        self.W: np.ndarray = self._build_row_pool(d=self.d, M=self.M)
        self.row_l1: np.ndarray = np.sum(np.abs(self.W), axis=1)
        gamma_max = float(
            max(
                np.max(self.gamma_rx),
                np.max(self.gamma_ry),
                np.max(self.gamma_cx),
                np.max(self.gamma_cy),
            )
        )
        # pick c so that max angle <= 0.8*pi in worst-case ||x||_inf<=1
        c_bound = 0.8 * np.pi / max(gamma_max, 1e-12)
        c_bal = np.sqrt(self.d) * 0.9
        c = float(min(c_bound, c_bal))
        self.row_scale: np.ndarray = np.where(self.row_l1 > 1e-12, np.minimum(1.0, c / self.row_l1), 1.0)

        # layer Walsh masks with large Hamming distances
        self.layer_masks: List[np.ndarray] = self._select_wh_masks(self.d, self.L)

        # chords by preset
        self.chords: List[int] = self._compute_chords(self.n_qubits, mode=self.preset)

        # per-layer wire permutations P_l(q) = (p_l*q + o_l) mod n, with p_l co-prime to n
        self._plist, self._olist = self._make_layer_permutations(self.n_qubits, self.L)

    # -------------------- builders --------------------
    def _compute_chords(self, n: int, mode: str = "balanced") -> List[int]:
        if n <= 1:
            return []
        if mode == "conservative":
            steps = {1}
        else:
            steps = {1}
            if n >= 3:
                steps.add(max(1, n // 2))
            if n >= 3:
                steps.add(max(1, n // 3))
        steps = {s for s in steps if 0 < s < n}
        return sorted(steps)

    def _hadamard_signs(self, P: int) -> np.ndarray:
        idx = np.arange(P, dtype=np.uint32)
        I = idx[:, None]
        J = idx[None, :]
        M = I & J
        # Use Python int bit_count via vectorize to avoid numpy uint32 incompatibility
        pop = np.vectorize(lambda x: int(x).bit_count(), otypes=[int])(M)
        H = 1 - 2 * (pop % 2)
        return H.astype(int)

    def _select_wh_masks(self, d: int, L: int) -> List[np.ndarray]:
        P = 1
        while P < 128:
            P <<= 1
        H = self._hadamard_signs(P)
        cand = list(range(1, P))
        chosen = [1]
        def ham(a: np.ndarray, b: np.ndarray) -> int:
            return int(np.sum(a[:d] != b[:d]))
        while len(chosen) < L:
            best, bests = None, -1
            for idx in cand:
                if idx in chosen:
                    continue
                s = min(ham(H[idx], H[j]) for j in chosen)
                if s > bests:
                    bests, best = s, idx
            chosen.append(best)
        return [H[i, :d].astype(float) for i in chosen]

    def _normalize_rows(self, rows: List[np.ndarray]) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for r in rows:
            v = np.array(r, dtype=float).reshape(-1)
            v = v - float(np.mean(v))
            nrm = float(np.linalg.norm(v) + 1e-12)
            out.append(v / nrm)
        return out

    def _blockwise_qr(self, rows: List[np.ndarray], block_size: int) -> List[np.ndarray]:
        ortho: List[np.ndarray] = []
        for i in range(0, len(rows), block_size):
            blk = rows[i : i + block_size]
            if not blk:
                continue
            B = np.stack(self._normalize_rows(blk), axis=0)  # (b, d)
            Q, _ = np.linalg.qr(B.T, mode="reduced")       # (d, b)
            for k in range(Q.shape[1]):
                ortho.append(Q[:, k].T)
        return ortho

    def _prune_rows(self, R: np.ndarray, tau_mean: float, tau_coh: float) -> np.ndarray:
        mean_abs = np.abs(np.mean(R, axis=1))
        keep = mean_abs <= float(tau_mean)
        R1 = R[keep] if np.any(keep) else R
        G = np.abs(R1 @ R1.T)
        np.fill_diagonal(G, 0.0)
        coh = np.max(G, axis=1)
        keep2 = coh <= float(tau_coh)
        R2 = R1[keep2] if np.any(keep2) else R1
        return R2

    def _circular_shift(self, v: np.ndarray, s: int) -> np.ndarray:
        s = int(s) % v.size
        if s == 0:
            return v.copy()
        return np.concatenate([v[-s:], v[:-s]])

    def _build_raw_rows(self, d: int) -> List[np.ndarray]:
        rows: List[np.ndarray] = []
        x = np.arange(d, dtype=float)
        # Local Hann/Gaussian windows at multiple scales and centers
        scales = [4, 6, 8, 12, 16, 20]
        for s in scales:
            step = max(1, s // 2)
            sigma = max(1.0, s / 3.0)
            for c in range(0, d, step):
                g = np.exp(-0.5 * ((x - c) / sigma) ** 2)
                w = 0.5 * (1 - np.cos(2 * np.pi * np.clip((x - (c - s / 2)) / max(s, 1e-12), 0, 1)))
                win = g * w
                rows.append(win)
                rows.append(self._circular_shift(win, step // 2))
        # Harmonic/DCT-like cos/sin
        freqs = list(range(1, 26))
        phases = [0.0, 0.5 * np.pi]
        for k in freqs:
            w = 2 * np.pi * k / d
            for ph in phases:
                rows.append(np.cos(w * x + ph))
                rows.append(np.sin(w * x + ph))
        # Chirps
        base_k = [3, 5, 7, 9]
        rates = [0.5, 1.0, 1.5]
        for k in base_k:
            for r in rates:
                phi = 2 * np.pi * (k * x / d + 0.5 * r * (x / d) ** 2)
                rows.append(np.cos(phi))
                rows.append(np.sin(phi))
                rows.append(self._circular_shift(np.cos(phi), 3))
                rows.append(self._circular_shift(np.sin(phi), 5))
        return rows

    def _complete_pool_to_M(self, R: np.ndarray, M: int, d: int) -> np.ndarray:
        if R.shape[0] >= M:
            return R[:M].copy()
        need = M - R.shape[0]
        P = 1
        while P < max(256, 2 * M):
            P <<= 1
        H = self._hadamard_signs(P)
        fillers: List[np.ndarray] = []
        for rid in range(1, P):
            v = H[rid, :d].astype(float)
            v = v - np.mean(v)
            v /= (np.linalg.norm(v) + 1e-12)
            fillers.append(v)
            if len(fillers) >= need:
                break
        F = np.stack(fillers, axis=0) if fillers else np.empty((0, d), dtype=float)
        return np.concatenate([R, F], axis=0)[:M]

    def _build_row_pool(self, d: int, M: int) -> np.ndarray:
        raw = self._build_raw_rows(d)
        ortho = self._blockwise_qr(raw, self.block_size)
        R = np.stack(self._normalize_rows(ortho), axis=0)
        R = self._prune_rows(R, tau_mean=self.tau_mean, tau_coh=self.tau_coh)
        R = self._complete_pool_to_M(R, M, d)
        R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
        return R

    def _make_layer_permutations(self, n: int, L: int) -> Tuple[List[int], List[int]]:
        def gcd(a: int, b: int) -> int:
            while b:
                a, b = b, a % b
            return a
        plist: List[int] = []
        offs: List[int] = []
        cand = 1
        while len(plist) < max(1, L):
            if gcd(cand, max(1, n)) == 1:
                plist.append(cand)
                offs.append(len(plist) % max(1, n))
            cand += 2
        return plist[:L], offs[:L]

    def _edges_for_layer(self, l: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n <= 1:
            return []
        p = self._plist[l % len(self._plist)]
        o = self._olist[l % len(self._olist)]
        perm = [int((p * q + o) % n) for q in range(n)]
        E = set()
        for s in self.chords:
            for q in range(n):
                i = perm[q]
                j = perm[(q + s) % n]
                a, b = (i, j) if i < j else (j, i)
                if a != b:
                    E.add((a, b))
        return sorted(E)

    # -------------------- circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Build WCEM+ feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        xv = np.asarray(x, dtype=float).reshape(-1)
        if xv.size != self.d:
            if xv.size > self.d:
                xv = xv[: self.d]
            else:
                xv = np.pad(xv, (0, self.d - xv.size), mode="constant")

        # Precompute masked projections proj[l, k] = (m_l ⊙ w_k)^T x
        projs: List[np.ndarray] = []
        for l in range(self.L):
            xm = self.layer_masks[l] * xv
            projs.append(self.W @ xm)

        # Build layers
        for l in range(self.L):
            edges = self._edges_for_layer(l)

            if l % 2 == 0:
                # Type-A: deterministic RX/RY echo with CZ
                # Echo start
                for (i, j) in edges:
                    qml.CZ(wires=[i, j])
                # Local single-qubit encodings from deterministic row indices
                for q in range(self.n_qubits):
                    idxx = (self._qa * l + self._qb * q + self._qc) % self.M
                    idxy = (self._qa * (l + 1) + self._qb * (q + 3) + (self._qc + 17)) % self.M
                    ax = float(self.gamma_rx[l] * self.row_scale[idxx] * projs[l][idxx])
                    ay = float(self.gamma_ry[l] * self.row_scale[idxy] * projs[l][idxy])
                    qml.RX(phi=ax, wires=q)
                    qml.RY(phi=ay, wires=q)
                # Echo end
                for (i, j) in edges:
                    qml.CZ(wires=[i, j])
            else:
                # Type-B: partial ECR+iSWAP mixing + CRX/CRY inside CZ echo
                # Pre-mix using two-qubit gates on a deterministic subset
                for (i, j) in edges:
                    h = (7 * i + 11 * j + 13 * l) % 3
                    if h == 0:
                        qml.ECR(wires=[i, j])  # ~1/3 edges
                    elif h == 1:
                        qml.ISWAP(wires=[i, j])  # ~1/3 edges
                    # else: skip (~1/3)
                # Echo start
                for (i, j) in edges:
                    qml.CZ(wires=[i, j])
                # Edge-oriented controlled rotations
                for (i, j) in edges:
                    idx1 = (self._ea * l + self._eb * i + self._ec * j + self._ed) % self.M
                    idx2 = (idx1 + self.rswap) % self.M
                    alpha = float(self.gamma_cx[l] * self.row_scale[idx1] * projs[l][idx1])
                    beta = float(self.gamma_cy[l] * self.row_scale[idx2] * projs[l][idx2])
                    qml.CRX(phi=alpha, wires=[i, j])
                    qml.CRY(phi=beta, wires=[j, i])
                # Echo end
                for (i, j) in edges:
                    qml.CZ(wires=[i, j])
