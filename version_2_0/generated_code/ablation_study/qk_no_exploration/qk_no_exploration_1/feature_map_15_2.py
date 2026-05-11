import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple
import math


class XORTriadHDCTEC3RobustFeatureMap(BaseFeatureMap):
    """XOR‑Triad H/DCT + Single‑Pass EC3 (Robust Duplication, Block‑Preserve Triads, Dyadic Fallback & Scalability).

    Deterministic feature map implementing:
      - Triad-aware block orthonormalization of restricted Walsh rows (80×80) to get B (rows orthonormal)
      - Round-robin Latin assignment across layers/axes/qubits
      - Robust duplication mitigation for n>80 using local neighbor mixing within span(B)
      - Variance-aware amplitude scaling theta0(n) = theta_ref * sqrt(n/n_ref)
      - Single-pass EC3 entanglers with robust Δ-sequence (coprime-jump fallback)
      - Orthonormal classical pre-projection Q_ell ∈ {DCT80, H80-like}

    Args:
        n_qubits (int): number of qubits (device width)
        rho (float, optional): coverage multiplier controlling depth (L = ceil(rho*80/(3n))). Defaults to 1.2.
        theta_ref (float, optional): base encoding amplitude at n_ref. Defaults to np.pi/56.
        n_ref (int, optional): reference qubit count for variance-invariant scaling. Defaults to 64.
        axis_weights (Tuple[float, float, float], optional): per-axis weights (Z, X, Y). Defaults to (1.0, 1.0, 1.0).
        use_input_hadamards (bool, optional): apply an initial Hadamard layer. Defaults to True.
        alternate_Q (bool, optional): alternate classical projection per layer between DCT80 and H80-like. Defaults to True.
        use_dyadic (bool, optional): use dyadic Δ sequence (1,2,4,...) if True; otherwise use coprime prime-based jumps. Defaults to False.
    """

    # fixed internal constants (design choices, not exposed as init args)
    _dup_stride: int = 7  # stride S used in duplication neighbor selection (coprime with 80)
    _eps_ortho: float = 1e-12

    def __init__(
        self,
        n_qubits: int,
        rho: float = 1.2,
        theta_ref: float = float(np.pi / 56.0),
        n_ref: int = 64,
        axis_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        use_input_hadamards: bool = True,
        alternate_Q: bool = True,
        use_dyadic: bool = False,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.rho: float = float(rho)
        self.theta_ref: float = float(theta_ref)
        self.n_ref: int = int(n_ref)
        self.axis_weights: Tuple[float, float, float] = tuple(axis_weights)
        self.use_input_hadamards: bool = bool(use_input_hadamards)
        self.alternate_Q: bool = bool(alternate_Q)
        self.use_dyadic: bool = bool(use_dyadic)

        # depth (at least one layer)
        self.L: int = max(1, int(math.ceil(self.rho * 80.0 / (3.0 * max(1, self.n_qubits)))))

        # Build deterministic 80 indices: 20 low5 reps, triads (3) + filler (1) per rep
        # Order per rep: [r, r^32, r^64] then filler [r^96]
        self._low5_reps: np.ndarray = np.arange(20, dtype=np.uint8)  # 0..19
        S_cols: List[int] = []
        self._triad_blocks: List[Tuple[int, int, int]] = []  # store (r, r^32, r^64) for each rep
        self._filler_list: List[int] = []
        for low5 in self._low5_reps:
            r = int(low5)
            r32 = r ^ 32
            r64 = r ^ 64
            r96 = r ^ 96
            # triad first
            S_cols.extend([r, r32, r64])
            self._triad_blocks.append((r, r32, r64))
            # filler last
            S_cols.append(r96)
            self._filler_list.append(r96)
        self._S_cols80: np.ndarray = np.array(S_cols, dtype=np.uint8)  # len 80

        # Build restricted Walsh rows matrix M (80x80), normalized
        M = self._build_restricted_walsh_matrix(self._S_cols80)

        # Block-preserving (triad-aware) orthonormalization -> B (rows orthonormal)
        self._B: np.ndarray = self._block_preserve_orthonormalize(M)

        # Precompute classical orthonormal projections Q (DCT80 and H80-like)
        self._Q_dct80: np.ndarray = self._build_dct80()
        # H80-like from Walsh via polar factor on the same index set (orthonormal, deterministic)
        self._Q_h80: np.ndarray = self._polar_rows(M)

        # Round-robin base row schedule: per (layer, axis, qubit) -> base index b in [0..79]
        self._base_order: np.ndarray = np.arange(80, dtype=np.int64)  # triads then filler order
        self._schedule: List[List[List[int]]] = self._build_round_robin_base_schedule()

        # Δ sequence for EC3 entanglers
        self._delta_list: List[int] = self._build_delta_sequence()

    # ---------- construction helpers ----------
    @staticmethod
    def _parity_popcount_uint8(vals: np.ndarray) -> np.ndarray:
        return np.array([bin(int(v)).count("1") & 1 for v in vals], dtype=np.uint8)

    def _build_restricted_walsh_matrix(self, S_cols: np.ndarray) -> np.ndarray:
        # H[i,j] = (-1)^{popcount(i & j)} with i,j in 0..127 (7-bit), restricted to 80 cols/rows
        rows = []
        for r in S_cols:
            par = self._parity_popcount_uint8(np.bitwise_and(np.uint8(r), S_cols))
            row = 1.0 - 2.0 * par.astype(np.float64)
            rows.append(row)
        M = np.stack(rows, axis=0).astype(np.float64)
        M = M / math.sqrt(80.0)  # unit row-norms
        return M

    def _polar_rows(self, R: np.ndarray) -> np.ndarray:
        # Row-orthonormalization via right polar factor: C = R (R^T R)^{-1/2}
        G = R.T @ R
        evals, evecs = np.linalg.eigh(G)
        evals = np.clip(evals, self._eps_ortho, None)
        inv_sqrt = evecs @ np.diag(evals ** (-0.5)) @ evecs.T
        C = R @ inv_sqrt
        return C.astype(np.float64)

    def _block_preserve_orthonormalize(self, M: np.ndarray) -> np.ndarray:
        # Orthonormalize 20 triad 3×80 blocks locally, then orthonormalize 20 fillers against them
        B = np.zeros_like(M)
        accepted: List[int] = []
        # triad blocks (indices: 4k, 4k+1, 4k+2)
        for k in range(20):
            idxs = [4 * k + 0, 4 * k + 1, 4 * k + 2]
            T = M[idxs, :]  # 3x80
            G = T @ T.T
            # stabilize and invert Cholesky
            try:
                L = np.linalg.cholesky(G + self._eps_ortho * np.eye(3))
                U = np.linalg.solve(L, T)  # 3x80, rows orthonormal
            except np.linalg.LinAlgError:
                # fallback to eigen inverse sqrt
                w, V = np.linalg.eigh(G)
                w = np.clip(w, self._eps_ortho, None)
                G_inv_sqrt = V @ np.diag(w ** -0.5) @ V.T
                U = G_inv_sqrt @ T
            for j, ridx in enumerate(idxs):
                B[ridx, :] = U[j, :]
                accepted.append(ridx)
        # fillers (indices: 4k+3) via modified Gram-Schmidt against all accepted
        for k in range(20):
            ridx = 4 * k + 3
            v = M[ridx, :].copy()
            # one reorthogonalization pass
            for _ in range(2):
                for a in accepted:
                    coef = float(np.dot(v, B[a, :]))
                    if abs(coef) > 0.0:
                        v = v - coef * B[a, :]
            norm = float(np.linalg.norm(v))
            if norm < 1e-10:
                # extremely rare; pick deterministic standard basis direction then orthogonalize
                e_idx = k % 80
                v = np.zeros(80, dtype=np.float64)
                v[e_idx] = 1.0
                for a in accepted:
                    coef = float(np.dot(v, B[a, :]))
                    if abs(coef) > 0.0:
                        v = v - coef * B[a, :]
                norm = float(np.linalg.norm(v))
            v = v / max(norm, self._eps_ortho)
            B[ridx, :] = v
            accepted.append(ridx)
        return B.astype(np.float64)

    def _build_dct80(self) -> np.ndarray:
        N = 80
        C = np.zeros((N, N), dtype=np.float64)
        factor = math.sqrt(2.0 / N)
        for k in range(N):
            ck = factor if k != 0 else factor / math.sqrt(2.0)
            for n in range(N):
                C[k, n] = ck * math.cos(math.pi * (n + 0.5) * k / N)
        return C

    def _build_round_robin_base_schedule(self) -> List[List[List[int]]]:
        total_slots = 3 * self.n_qubits * self.L
        schedule: List[List[List[int]]] = [
            [[0 for _ in range(self.n_qubits)] for _ in range(3)] for _ in range(self.L)
        ]
        base = self._base_order
        for k in range(total_slots):
            layer = k // (3 * self.n_qubits)
            axis = k % 3
            q = (k // 3) % self.n_qubits
            b = int(base[k % 80])
            schedule[layer][axis][q] = b
        return schedule

    def _build_delta_sequence(self) -> List[int]:
        n = self.n_qubits
        if n <= 1:
            return [0]
        if self.use_dyadic:
            # dyadic powers of two modulo n, drop 0 and duplicates
            deltas: List[int] = []
            seen = set()
            val = 1 % n
            for _ in range(max(1, int(math.ceil(math.log2(max(2, n)) + 2)))):
                d = val % n
                if d != 0 and d not in seen:
                    deltas.append(d)
                    seen.add(d)
                val = (val * 2) % n
            if not deltas:
                deltas = [1]
            return deltas
        # prime-based coprime jumps (fallback, robust). Length T = ceil(log2 n)+2
        primes = [
            7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67,
            71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113
        ]
        T = max(1, int(math.ceil(math.log2(max(2, n))) + 2))
        deltas: List[int] = []
        idx = 0
        while len(deltas) < T and idx < len(primes) + n:
            cand = primes[idx] if idx < len(primes) else (primes[-1] + (idx - len(primes)) * 2 + 1)
            d = cand % n
            if d == 0:
                d = 1
            # ensure gcd(d, n) == 1
            while math.gcd(d, n) != 1 or d == 0:
                d = (d + 1) % n
                if d == 0:
                    d = 1
            if d not in deltas:
                deltas.append(d)
            idx += 1
        if not deltas:
            deltas = [1]
        return deltas

    # ---------- scaling helpers ----------
    def _theta0(self) -> float:
        return float(self.theta_ref * math.sqrt(self.n_qubits / max(1, self.n_ref)))

    # ---------- circuit ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # preprocess input
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != 80:
            x = x[:80] if x.shape[0] > 80 else np.pad(x, (0, 80 - x.shape[0]))
        xbar = x - 0.5

        theta0 = self._theta0()
        wz, wx, wy = self.axis_weights

        # optional input Hadamards
        if self.use_input_hadamards:
            for q in range(self.n_qubits):
                qml.Hadamard(wires=q)

        # layers
        for ell in range(self.L):
            # choose classical orthonormal projection Q_ell
            if self.alternate_Q and (ell % 2 == 1):
                Q = self._Q_h80
            else:
                Q = self._Q_dct80
            y = Q @ xbar  # 80-dim projected

            # compute duplication counts per base index for this layer
            base_counts = np.zeros(80, dtype=np.int64)
            for axis in range(3):
                for q in range(self.n_qubits):
                    b = self._schedule[ell][axis][q]
                    base_counts[b] += 1
            r_max = int(np.max(base_counts)) if np.max(base_counts) > 0 else 1
            alpha0 = math.pi / (4.0 * r_max)

            # occurrence trackers per base
            occ = np.zeros(80, dtype=np.int64)

            # data-encoding rotations
            for q in range(self.n_qubits):
                # axis Z
                b0 = self._schedule[ell][0][q]
                k0 = int(occ[b0]); occ[b0] += 1
                sZ = self._mixed_row_vector(b0, k0, base_counts[b0], r_max, alpha0)
                angle_z = theta0 * wz * float(np.dot(sZ, y))
                qml.RZ(phi=angle_z, wires=q)

                # axis X
                b1 = self._schedule[ell][1][q]
                k1 = int(occ[b1]); occ[b1] += 1
                sX = self._mixed_row_vector(b1, k1, base_counts[b1], r_max, alpha0)
                angle_x = theta0 * wx * float(np.dot(sX, y))
                qml.RX(phi=angle_x, wires=q)

                # axis Y
                b2 = self._schedule[ell][2][q]
                k2 = int(occ[b2]); occ[b2] += 1
                sY = self._mixed_row_vector(b2, k2, base_counts[b2], r_max, alpha0)
                angle_y = theta0 * wy * float(np.dot(sY, y))
                qml.RY(phi=angle_y, wires=q)

            # EC3 single-pass entanglers using robust Δ sequence
            delta = self._delta_list[ell % len(self._delta_list)]
            if self.n_qubits >= 2 and delta != 0:
                edges = self._build_matching_edges(self.n_qubits, delta)
                # color by min(i,j) % 3 to avoid collisions if needed
                colors = {0: [], 1: [], 2: []}
                for (u, v) in edges:
                    colors[min(u, v) % 3].append((u, v))
                for c in (0, 1, 2):
                    for (u, v) in colors[c]:
                        qml.CZ(wires=[u, v])

    # ---------- per-layer helpers ----------
    def _mixed_row_vector(
        self,
        b: int,
        k: int,
        d_b: int,
        r_max: int,
        alpha0: float,
    ) -> np.ndarray:
        """Deterministic duplicate-mitigated row s_{b,k} in span(B).

        If d_b == 1, return B[b]. Otherwise mix with a neighbor controlled by k and stride.
        """
        base = self._B[b, :]
        if d_b <= 1:
            return base
        # neighbor index
        shift = 1 + (k * self._dup_stride) % 80
        neighbor = self._B[(b + shift) % 80, :]
        # sign pattern +,+,-,+,-,...
        sign = 1.0 if (k % 4 in (0, 1)) else -1.0
        alpha_k = alpha0 * float(k)
        c = math.cos(alpha_k)
        s = math.sin(alpha_k) * sign
        mix = c * base + s * neighbor
        # normalize to unit norm (numerical safety)
        norm = float(np.linalg.norm(mix))
        if norm > 0:
            mix = mix / norm
        return mix

    @staticmethod
    def _build_matching_edges(n: int, delta: int) -> List[Tuple[int, int]]:
        used = [False] * n
        edges: List[Tuple[int, int]] = []
        for i in range(n):
            if used[i]:
                continue
            j = (i + delta) % n
            if i == j or used[j]:
                continue
            used[i] = True
            used[j] = True
            edges.append((i, j))
        return edges
