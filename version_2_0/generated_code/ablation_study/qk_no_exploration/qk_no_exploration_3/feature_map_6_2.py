import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple
import math


class MUBEchoAXY_X3FeatureMap(BaseFeatureMap):
    """MUB-Echo-AXY-X3 (v3): Calibrated M_segment, Nyström defenses, and combinatorial scheduler.

    Deterministic, non-trainable feature map with:
    - U_Z single-qubit encodings from an orthonormal bank (80D)
    - Echoed ZZ interactions (two half-angle frames) to diversify Pauli algebra
    - 3-body ZZZ triads via standardized 4-CNOT chain
    - Per-layer scales set by conservative percentile budgets using M_segment

    Args:
        n_qubits (int): number of qubits
        L (int, optional): number of layers. Defaults to 6.
        p_quantile (int, optional): percentile for budget calibration. Defaults to 95.
        M_ref (int, optional): number of reference samples for quantiles. Defaults to 8192.
        M_thresh (int or None, optional): cap on M_segment before splitting logic. Defaults to None
            (internally set to min(8, max(1, n_qubits//2))).
        seed (int, optional): deterministic seed. Defaults to 20251003.
    """

    # Deterministic mixer and Clifford parameters (fixed constants)
    mixer_angle: float = math.pi / 4.0
    T_cliff: int = 2  # insert a fixed Clifford permutation every T_cliff layers

    # Conservative remainder thresholds (C0=1 -> theta95 ≈ 0.25/M)
    theta95_numer: float = 0.25

    # Row-mapping constants (coprime with 80)
    P_A: int = 7
    O_A: int = 1
    P_B: int = 11
    O_B: int = 3
    P_C: int = 13
    O_C: int = 5

    def __init__(
        self,
        n_qubits: int,
        L: int = 6,
        p_quantile: int = 95,
        M_ref: int = 8192,
        M_thresh: int | None = None,
        seed: int = 20251003,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.L: int = int(L)
        self.p_quantile: int = int(p_quantile)
        self.M_ref: int = int(M_ref)
        self.seed: int = int(seed)
        self.dim_x: int = 80
        self.M_thresh: int = (
            int(M_thresh)
            if M_thresh is not None
            else max(1, min(8, self.n_qubits // 2 if self.n_qubits >= 2 else 1))
        )

        # RNG
        self._rng = np.random.RandomState(self.seed)

        # Build three orthonormal banks (80x80) via deterministic QR
        self.bank_A = self._orthonormal_bank(self.dim_x, self._rng.randint(0, 2**31 - 1))
        self.bank_B = self._orthonormal_bank(self.dim_x, self._rng.randint(0, 2**31 - 1))
        self.bank_C = self._orthonormal_bank(self.dim_x, self._rng.randint(0, 2**31 - 1))

        # Reference set for percentile calibration (uniform in l2 unit ball)
        self.X_ref = self._sample_unit_ball(self.M_ref, self.dim_x, self._rng)

        # Precompute per-row absolute projection quantiles
        self.qA_50, self.qA_95 = self._bank_quantiles(self.bank_A, self.X_ref)
        self.qB_50, self.qB_95 = self._bank_quantiles(self.bank_B, self.X_ref)
        self.qC_50, self.qC_95 = self._bank_quantiles(self.bank_C, self.X_ref)

        # Per-layer physical scheduling (pairs and triads) using coprime strides
        self.phys_stride = self._layer_strides(self.n_qubits)
        self.phys_offset = [(3 * l + 1) % max(1, self.n_qubits) for l in range(self.L)]
        self.pairs_per_layer: List[List[Tuple[int, int]]] = []
        self.triads_per_layer: List[List[Tuple[int, int, int]]] = []
        for l in range(self.L):
            pairs_l = self._greedy_pairs(self.n_qubits, self.phys_stride[l], self.phys_offset[l])
            triads_l = self._greedy_triads(self.n_qubits, self.phys_stride[l], self.phys_offset[l])
            self.pairs_per_layer.append(pairs_l)
            self.triads_per_layer.append(triads_l)

        # Precompute M_segment per layer (pairs-only, triads-only, combined with echo frames)
        self.M_pairs: List[int] = []
        self.M_triad: List[int] = []
        self.M_all: List[int] = []
        for l in range(self.L):
            Mp, Mt, Mall = self._compute_M_segment(self.n_qubits, self.pairs_per_layer[l], self.triads_per_layer[l])
            self.M_pairs.append(Mp)
            self.M_triad.append(Mt)
            self.M_all.append(Mall)

        # Precompute scales s_phi, s_gamma, s_3 using theta95 = 0.25 / M_eff
        self.s_phi: List[float] = [0.0] * self.L
        self.s_gamma: List[float] = [0.0] * self.L
        self.s_3: List[float] = [0.0] * self.L
        sqrt2 = math.sqrt(2.0)
        sqrt3 = math.sqrt(3.0)
        for l in range(self.L):
            # Row indices for singles/pairs/triads (deterministic mapping r_*(l,q))
            rA = np.array([self._row_A(l, q) for q in range(self.n_qubits)], dtype=int)
            # singles budget (commuting -> M=1)
            denom_single_95 = float(np.sum(self.qA_95[rA]))
            theta95_single = self.theta95_numer / 1.0
            self.s_phi[l] = 0.0 if denom_single_95 == 0.0 else (theta95_single / denom_single_95)

            # pairs budget
            pairs_l = self.pairs_per_layer[l]
            denom_pair_95 = 0.0
            for (i, j) in pairs_l:
                ri = self._row_B(l, i)
                rj = self._row_B(l, j)
                denom_pair_95 += (self.qB_95[ri] + self.qB_95[rj]) / sqrt2
            M_eff_pairs = max(1, min(self.M_pairs[l], self.M_thresh))
            theta95_pairs = self.theta95_numer / float(M_eff_pairs)
            self.s_gamma[l] = 0.0 if denom_pair_95 == 0.0 else (theta95_pairs / float(denom_pair_95))

            # triads budget
            tri_l = self.triads_per_layer[l]
            denom_triad_95 = 0.0
            for (i, j, k) in tri_l:
                ri = self._row_C(l, i)
                rj = self._row_C(l, j)
                rk = self._row_C(l, k)
                denom_triad_95 += (self.qC_95[ri] + self.qC_95[rj] + self.qC_95[rk]) / sqrt3
            M_eff_triad = max(1, min(self.M_triad[l], self.M_thresh))
            theta95_triad = self.theta95_numer / float(M_eff_triad)
            self.s_3[l] = 0.0 if denom_triad_95 == 0.0 else (theta95_triad / float(denom_triad_95))

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None or x.shape[0] != self.dim_x:
            raise ValueError(f"Input dimension must be {self.dim_x}.")

        # Initial Hadamards
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        sqrt2 = math.sqrt(2.0)
        sqrt3 = math.sqrt(3.0)

        for l in range(self.L):
            # U_Z singles
            for q in range(self.n_qubits):
                r = self._row_A(l, q)
                phi = self.s_phi[l] * float(np.dot(self.bank_A[r], x))
                if phi != 0.0:
                    qml.RZ(phi=phi, wires=q)

            # Pre-mixer (segment start)
            for q in range(self.n_qubits):
                qml.RX(phi=self.mixer_angle, wires=q)

            # Echoed ZZ pairs
            pairs_l = self.pairs_per_layer[l]
            for g, (i, j) in enumerate(pairs_l):
                # gamma = s_gamma * (b_i^T x + (-1)^p b_j^T x) / sqrt(2)
                ri = self._row_B(l, i)
                rj = self._row_B(l, j)
                vi = float(np.dot(self.bank_B[ri], x))
                vj = float(np.dot(self.bank_B[rj], x))
                sign = 1.0 if (((g + l) & 1) == 0) else -1.0
                gamma = self.s_gamma[l] * (vi + sign * vj) / sqrt2
                if gamma != 0.0:
                    # Half 1 in Z frame: e^{-i (gamma/2) Z_i Z_j} via CNOT-RZ(gamma)-CNOT
                    qml.CNOT(wires=[i, j])
                    qml.RZ(phi=gamma, wires=j)
                    qml.CNOT(wires=[i, j])
                    # Half 2 in conjugated frame (H on j): e^{-i (gamma/2) Z_i X_j}
                    qml.Hadamard(wires=j)
                    qml.CNOT(wires=[i, j])
                    qml.RZ(phi=gamma, wires=j)
                    qml.CNOT(wires=[i, j])
                    qml.Hadamard(wires=j)

            # Optional split (cap M_segment) is implicitly realized by mixers around triads
            # 3-body ZZZ triads via 4-CNOT chain
            tri_l = self.triads_per_layer[l]
            for t, (i, j, k) in enumerate(tri_l):
                ui = float(np.dot(self.bank_C[self._row_C(l, i)], x))
                uj = float(np.dot(self.bank_C[self._row_C(l, j)], x))
                uk = float(np.dot(self.bank_C[self._row_C(l, k)], x))
                eta = self.s_3[l] * (ui + uj + uk) / sqrt3
                if eta != 0.0:
                    qml.CNOT(wires=[j, k])
                    qml.CNOT(wires=[i, k])
                    qml.RZ(phi=2.0 * eta, wires=k)
                    qml.CNOT(wires=[i, k])
                    qml.CNOT(wires=[j, k])

            # Post-mixer (segment end)
            for q in range(self.n_qubits):
                qml.RX(phi=self.mixer_angle, wires=q)

            # Deterministic Clifford permutation every T_cliff layers
            if (l + 1) % self.T_cliff == 0:
                for q in range(self.n_qubits):
                    if (q % 2) == 0:
                        qml.Hadamard(wires=q)
                    if (q % 3) == 0:
                        qml.S(wires=q)

    # ---------------------- helpers ----------------------
    @staticmethod
    def _orthonormal_bank(dim: int, seed: int) -> np.ndarray:
        rng = np.random.RandomState(seed)
        A = rng.normal(size=(dim, dim))
        Q, R = np.linalg.qr(A)
        # Fix signs for determinism
        d = np.sign(np.diag(R))
        d[d == 0.0] = 1.0
        Q = Q * d
        # Return rows as orthonormal vectors
        return Q.T.astype(float)

    @staticmethod
    def _sample_unit_ball(M: int, d: int, rng: np.random.RandomState) -> np.ndarray:
        if M <= 0:
            return np.zeros((0, d), dtype=float)
        G = rng.normal(size=(M, d))
        norms = np.linalg.norm(G, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        U = rng.rand(M, 1)
        radii = U ** (1.0 / d)
        X = (G / norms) * radii
        return X.astype(float)

    def _bank_quantiles(self, bank: np.ndarray, X_ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Y = np.abs(X_ref @ bank.T)
        q50 = np.quantile(Y, 0.50, axis=0)
        q95 = np.quantile(Y, min(max(self.p_quantile, 50), 99) / 100.0, axis=0)
        eps = 1e-12
        return np.maximum(q50, eps), np.maximum(q95, eps)

    def _row_A(self, l: int, q: int) -> int:
        return int(((q % self.dim_x) * self.P_A + l * self.O_A) % self.dim_x)

    def _row_B(self, l: int, q: int) -> int:
        return int(((q % self.dim_x) * self.P_B + l * self.O_B) % self.dim_x)

    def _row_C(self, l: int, q: int) -> int:
        return int(((q % self.dim_x) * self.P_C + l * self.O_C) % self.dim_x)

    @staticmethod
    def _coprimes(n: int) -> List[int]:
        if n <= 1:
            return []
        return [s for s in range(1, n) if math.gcd(s, n) == 1]

    def _layer_strides(self, n: int) -> List[int]:
        if n <= 1:
            return [1] * self.L
        cop = self._coprimes(n)
        if not cop:
            cop = [1]
        return [cop[l % len(cop)] for l in range(self.L)]

    @staticmethod
    def _greedy_pairs(n: int, stride: int, offset: int) -> List[Tuple[int, int]]:
        if n < 2:
            return []
        used = [False] * n
        edges: List[Tuple[int, int]] = []
        for t in range(n):
            a = (offset + t) % n
            b = (a + stride) % n
            if a != b and (not used[a]) and (not used[b]):
                used[a] = True
                used[b] = True
                edges.append((a, b))
        return edges

    @staticmethod
    def _greedy_triads(n: int, stride: int, offset: int) -> List[Tuple[int, int, int]]:
        if n < 3:
            return []
        used = [False] * n
        tri: List[Tuple[int, int, int]] = []
        for t in range(n):
            a = (offset + t) % n
            b = (a + stride) % n
            c = (b + stride) % n
            if len({a, b, c}) == 3 and (not used[a]) and (not used[b]) and (not used[c]):
                used[a] = used[b] = used[c] = True
                tri.append((a, b, c))
        return tri

    def _compute_M_segment(
        self,
        n: int,
        pairs: List[Tuple[int, int]],
        triads: List[Tuple[int, int, int]],
    ) -> Tuple[int, int, int]:
        # Build Pauli strings for: pairs echo -> {Z_i Z_j, Z_i X_j}; triads -> {Z_i Z_j Z_k}
        def pauli_vecs_for_pairs() -> List[Tuple[np.ndarray, np.ndarray]]:
            res: List[Tuple[np.ndarray, np.ndarray]] = []
            for (i, j) in pairs:
                x = np.zeros(n, dtype=int)
                z = np.zeros(n, dtype=int)
                # ZZ
                z[i] = 1
                z[j] = 1
                res.append((x.copy(), z.copy()))
                # ZX (H on j)
                x2 = np.zeros(n, dtype=int)
                z2 = np.zeros(n, dtype=int)
                z2[i] = 1
                x2[j] = 1
                res.append((x2, z2))
            return res

        def pauli_vecs_for_triads() -> List[Tuple[np.ndarray, np.ndarray]]:
            res: List[Tuple[np.ndarray, np.ndarray]] = []
            for (i, j, k) in triads:
                x = np.zeros(n, dtype=int)
                z = np.zeros(n, dtype=int)
                z[i] = 1
                z[j] = 1
                z[k] = 1
                res.append((x, z))
            return res

        pair_ps = pauli_vecs_for_pairs()
        tri_ps = pauli_vecs_for_triads()
        all_ps = pair_ps + tri_ps

        def comp_size(ps: List[Tuple[np.ndarray, np.ndarray]]) -> int:
            if len(ps) == 0:
                return 1
            # adjacency via symplectic inner product
            adj: List[List[int]] = [[] for _ in range(len(ps))]
            for a in range(len(ps)):
                x1, z1 = ps[a]
                for b in range(a + 1, len(ps)):
                    x2, z2 = ps[b]
                    s = (int(np.dot(x1, z2)) + int(np.dot(z1, x2))) % 2
                    if s == 1:
                        adj[a].append(b)
                        adj[b].append(a)
            # BFS components
            seen = [False] * len(ps)
            best = 1
            for u in range(len(ps)):
                if not seen[u]:
                    # BFS
                    q = [u]
                    seen[u] = True
                    cnt = 0
                    while q:
                        v = q.pop()
                        cnt += 1
                        for w in adj[v]:
                            if not seen[w]:
                                seen[w] = True
                                q.append(w)
                    best = max(best, cnt)
            return best

        Mp = comp_size(pair_ps)
        Mt = comp_size(tri_ps)
        Mall = comp_size(all_ps)
        return Mp, Mt, Mall
