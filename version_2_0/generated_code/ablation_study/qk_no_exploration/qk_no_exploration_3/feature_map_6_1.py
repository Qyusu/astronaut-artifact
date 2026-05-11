import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple
import math


class LPABAXY_X3FeatureMap(BaseFeatureMap):
    """LPAB-AXY-X3 (Final) quantum feature map.

    Implements a dynamically scalable, deterministic, depth-controlled feature map
    with single-qubit Z encodings, packed ZZ pair interactions via CNOT-RZ-CNOT,
    and standardized 3-body ZZZ triads via a 4-CNOT chain.

    Calibrations use seeded quantile precomputation on a fixed reference set.

    Args:
        n_qubits (int): number of qubits
        L (int, optional): number of layers. Defaults to 6.
        epsilon_target (float, optional): BCH commutator tolerance for µ selection. Defaults to 1e-4.
        p_quantile (int, optional): percentile p for Recipe A quantiles. Defaults to 99.
        M_ref (int, optional): number of reference samples for quantiles. Defaults to 8192.
        use_margolus (bool, optional): if True, use 3-CNOT Margolus variant for triads (off by default). Defaults to False.
        seed (int, optional): deterministic seed for all constructions. Defaults to 20251003.
    """

    # Fixed design constants (non-essential as __init__ args)
    coverage_threshold: float = 0.90  # minimal triad coverage ratio
    mix_pre: bool = True
    mix_post: bool = True

    # Target angle statistics for deterministic calibration
    theta_med_single: float = 0.20
    theta_95_single: float = math.pi / 4.0

    theta_med_pair: float = 0.15
    theta_95_pair: float = math.pi / 6.0

    theta_med_triad: float = 0.08
    theta_95_triad: float = math.pi / 8.0

    def __init__(
        self,
        n_qubits: int,
        L: int = 6,
        epsilon_target: float = 1e-4,
        p_quantile: int = 99,
        M_ref: int = 8192,
        use_margolus: bool = False,
        seed: int = 20251003,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = int(L)
        self.epsilon_target: float = float(epsilon_target)
        self.p_quantile: int = int(p_quantile)
        self.M_ref: int = int(M_ref)
        self.use_margolus: bool = bool(use_margolus)
        self.seed: int = int(seed)

        # Problem dimension after PCA
        self.dim_x: int = 80

        # Build deterministic resources
        self._rng = np.random.RandomState(self.seed)

        # Banks A, B, C (80x80) using orthonormal DCT-II rows with deterministic permutations
        base = self._dct_basis(self.dim_x)  # shape (80,80)
        self.perm_A = self._rng.permutation(self.dim_x)
        self.perm_B = self._rng.permutation(self.dim_x)
        self.perm_C = self._rng.permutation(self.dim_x)
        self.bank_A = base[self.perm_A]
        self.bank_B = base[self.perm_B]
        self.bank_C = base[self.perm_C]

        # Reference set X_ref for quantiles (uniform in l2 unit ball)
        X_ref = self._sample_unit_ball(self.M_ref, self.dim_x, self._rng)

        # Precompute quantiles for each bank row: q50, q95, qp
        self.qA_50, self.qA_95, self.qA_p = self._bank_quantiles(self.bank_A, X_ref, self.p_quantile)
        self.qB_50, self.qB_95, self.qB_p = self._bank_quantiles(self.bank_B, X_ref, self.p_quantile)
        self.qC_50, self.qC_95, self.qC_p = self._bank_quantiles(self.bank_C, X_ref, self.p_quantile)

        # Row mapping strides (mod 80) per layer chosen coprime to 80
        cop_80 = self._coprimes(self.dim_x)
        self.row_stride: List[int] = [int(cop_80[l % len(cop_80)]) for l in range(self.L)]
        self.row_offset: List[int] = [int((13 * l + 7) % self.dim_x) for l in range(self.L)]

        # Auxiliary row steps for pairs/triads (distinct coprimes)
        self.pair_step2: List[int] = [int(cop_80[(3 * l + 5) % len(cop_80)]) for l in range(self.L)]
        self.tri_step2: List[int] = [int(cop_80[(4 * l + 11) % len(cop_80)]) for l in range(self.L)]
        self.tri_step3: List[int] = [int(cop_80[(7 * l + 17) % len(cop_80)]) for l in range(self.L)]

        # Physical strides (wire graph) per layer chosen coprime to n_qubits
        cop_n = self._coprimes(self.n_qubits)
        if len(cop_n) == 0:
            # Fallback for n_qubits==1 or 2: no pairs/triads possible; keep empty
            cop_n = [1]
        self.phys_stride: List[int] = [int(cop_n[l % len(cop_n)]) for l in range(self.L)]
        self.phys_offset: List[int] = [int((2 * l) % max(1, self.n_qubits)) for l in range(self.L)]

        # Precompute per-layer matchings and triads with deterministic fallbacks
        self.pairs_per_layer: List[List[Tuple[int, int]]] = []
        self.triads_per_layer: List[List[Tuple[int, int, int]]] = []
        for l in range(self.L):
            pairs_l, triads_l = self._schedule_layer_packings(l)
            self.pairs_per_layer.append(pairs_l)
            self.triads_per_layer.append(triads_l)

        # Precompute row indices used by each layer for singles/pairs/triads
        self.row_idx_singles: List[np.ndarray] = []  # shape (L, n_qubits)
        self.row_idx_pairs_main: List[np.ndarray] = []  # per-layer, len=#pairs
        self.row_idx_pairs_aux: List[np.ndarray] = []
        self.row_idx_triad_r1: List[np.ndarray] = []
        self.row_idx_triad_r2: List[np.ndarray] = []
        self.row_idx_triad_r3: List[np.ndarray] = []
        for l in range(self.L):
            s = self.row_stride[l]
            r0 = self.row_offset[l]
            # singles mapping
            r_sing = np.mod(r0 + s * np.arange(self.n_qubits, dtype=int), self.dim_x)
            self.row_idx_singles.append(r_sing)
            # pairs mapping
            num_pairs = len(self.pairs_per_layer[l])
            r_pair_main = np.mod((r0 + 7) + s * np.arange(num_pairs, dtype=int), self.dim_x)
            r_pair_aux = np.mod(r_pair_main + self.pair_step2[l], self.dim_x)
            self.row_idx_pairs_main.append(r_pair_main)
            self.row_idx_pairs_aux.append(r_pair_aux)
            # triads mapping
            num_tri = len(self.triads_per_layer[l])
            r1 = np.mod((r0 + 19) + s * np.arange(num_tri, dtype=int), self.dim_x)
            r2 = np.mod(r1 + self.tri_step2[l], self.dim_x)
            r3 = np.mod(r2 + self.tri_step3[l], self.dim_x)
            self.row_idx_triad_r1.append(r1)
            self.row_idx_triad_r2.append(r2)
            self.row_idx_triad_r3.append(r3)

        # Calibrate per-layer budgets s_phi, s_gamma (with µ), s_3
        self.s_phi: List[float] = [0.0] * self.L
        self.s_gamma: List[float] = [0.0] * self.L
        self.s_gamma_nom: List[float] = [0.0] * self.L
        self.s_3: List[float] = [0.0] * self.L
        self.mu: List[float] = [0.0] * self.L

        sqrt2 = math.sqrt(2.0)
        sqrt3 = math.sqrt(3.0)

        for l in range(self.L):
            # Singles denominators (Recipe A)
            r_sing = self.row_idx_singles[l]
            denom_single_qp = float(np.sum(self.qA_p[r_sing]))
            denom_single_q50 = float(np.sum(self.qA_50[r_sing]))
            denom_single_q95 = float(np.sum(self.qA_95[r_sing]))
            B_single_med = self.theta_med_single * denom_single_q50
            B_single_95 = self.theta_95_single * denom_single_q95
            B_single = min(B_single_med, B_single_95)
            self.s_phi[l] = 0.0 if denom_single_qp == 0.0 else (B_single / denom_single_qp)

            # Pair denominators
            r_pair = self.row_idx_pairs_main[l]
            denom_pair_qp = float(sqrt2 * np.sum(self.qB_p[r_pair]))
            denom_pair_q50 = float(sqrt2 * np.sum(self.qB_50[r_pair]))
            denom_pair_q95 = float(sqrt2 * np.sum(self.qB_95[r_pair]))
            B_pair_med = self.theta_med_pair * denom_pair_q50
            B_pair_95 = self.theta_95_pair * denom_pair_q95
            B_pair = min(B_pair_med, B_pair_95)
            self.s_gamma_nom[l] = 0.0 if denom_pair_qp == 0.0 else (B_pair / denom_pair_qp)

            # Triad denominators
            r_triad = self.row_idx_triad_r1[l]
            denom_tri_qp = float(sqrt3 * np.sum(self.qC_p[r_triad]))
            denom_tri_q50 = float(sqrt3 * np.sum(self.qC_50[r_triad]))
            denom_tri_q95 = float(sqrt3 * np.sum(self.qC_95[r_triad]))
            B_tri_med = self.theta_med_triad * denom_tri_q50
            B_tri_95 = self.theta_95_triad * denom_tri_q95
            B_tri = min(B_tri_med, B_tri_95)
            self.s_3[l] = 0.0 if denom_tri_qp == 0.0 else (B_tri / denom_tri_qp)

            # µ selection from epsilon_target using |eta|max and |gamma|_nom,max
            # |eta|max <= s3 * max_g (sqrt3 * Qp(c_row))
            if len(r_triad) > 0:
                eta_max = self.s_3[l] * float(sqrt3 * np.max(self.qC_p[r_triad]))
            else:
                eta_max = 0.0
            if len(r_pair) > 0:
                gamma_nom_max = self.s_gamma_nom[l] * float(sqrt2 * np.max(self.qB_p[r_pair]))
            else:
                gamma_nom_max = 0.0
            if eta_max > 0.0 and gamma_nom_max > 0.0:
                gamma_allowed = self.epsilon_target / eta_max
                mu_val = max(0.0, (gamma_nom_max / max(gamma_allowed, 1e-12)) - 1.0)
            else:
                mu_val = 0.0
            self.mu[l] = mu_val
            # Final s_gamma with denominator inflation (1+µ)
            self.s_gamma[l] = 0.0 if denom_pair_qp == 0.0 else (B_pair / ((1.0 + self.mu[l]) * denom_pair_qp))

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Input validation (lightweight)
        if x is None:
            raise ValueError("Input x must be provided.")
        if x.shape[0] != self.dim_x:
            raise ValueError(f"Input dimension must be {self.dim_x}, got {x.shape[0]}.")

        # Initial H layer
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        sqrt2 = math.sqrt(2.0)
        sqrt3 = math.sqrt(3.0)

        # Per-layer encoding
        for l in range(self.L):
            # U_Z singles
            r_sing = self.row_idx_singles[l]
            for q in range(self.n_qubits):
                r = int(r_sing[q])
                phi = self.s_phi[l] * float(np.dot(self.bank_A[r], x))
                if phi != 0.0:
                    qml.RZ(phi=phi, wires=q)

            # M_pre: deterministic X mixing on alternating pattern (optional)
            if self.mix_pre:
                for q in range(self.n_qubits):
                    if ((q + l) & 1) == 1:
                        qml.X(wires=q)

            # E^(2): ZZ pairs via CNOT-RZ-CNOT
            pairs_l = self.pairs_per_layer[l]
            r_pair_main = self.row_idx_pairs_main[l]
            r_pair_aux = self.row_idx_pairs_aux[l]
            for g, (i, j) in enumerate(pairs_l):
                r_main = int(r_pair_main[g])
                r_aux = int(r_pair_aux[g])
                v1 = float(np.dot(self.bank_B[r_main], x))
                v2 = float(np.dot(self.bank_B[r_aux], x))
                sign = 1.0 if (((g + l) & 1) == 0) else -1.0
                gamma = self.s_gamma[l] * (v1 + sign * v2) / sqrt2
                if gamma != 0.0:
                    # Implement e^{-i gamma Z_i Z_j} via CNOT(i->j), RZ_j(2 gamma), CNOT(i->j)
                    qml.CNOT(wires=[i, j])
                    qml.RZ(phi=2.0 * gamma, wires=j)
                    qml.CNOT(wires=[i, j])

            # E^(3): ZZZ triads via standardized 4-CNOT chain
            tri_l = self.triads_per_layer[l]
            r1 = self.row_idx_triad_r1[l]
            r2 = self.row_idx_triad_r2[l]
            r3 = self.row_idx_triad_r3[l]
            for t, (i, j, k) in enumerate(tri_l):
                u1 = float(np.dot(self.bank_C[int(r1[t])], x))
                u2 = float(np.dot(self.bank_C[int(r2[t])], x))
                u3 = float(np.dot(self.bank_C[int(r3[t])], x))
                eta = self.s_3[l] * (u1 + u2 + u3) / sqrt3
                if eta != 0.0:
                    # Default 4-CNOT chain
                    qml.CNOT(wires=[j, k])
                    qml.CNOT(wires=[i, k])
                    qml.RZ(phi=2.0 * eta, wires=k)
                    qml.CNOT(wires=[i, k])
                    qml.CNOT(wires=[j, k])

            # M_post: complementary X pattern (optional)
            if self.mix_post:
                for q in range(self.n_qubits):
                    if ((q + l) & 1) == 0:
                        qml.X(wires=q)

    # ---------------------- helpers ----------------------
    @staticmethod
    def _coprimes(n: int) -> List[int]:
        if n <= 1:
            return []
        res = []
        for s in range(1, n):
            if math.gcd(s, n) == 1:
                res.append(s)
        return res

    @staticmethod
    def _dct_basis(N: int) -> np.ndarray:
        # Orthonormal DCT-II basis (rows k=0..N-1)
        k = np.arange(N).reshape(-1, 1).astype(float)
        n = np.arange(N).reshape(1, -1).astype(float)
        mat = np.cos(math.pi / N * (n + 0.5) * k)
        mat[0, :] *= 1.0 / math.sqrt(N)
        if N > 1:
            mat[1:, :] *= math.sqrt(2.0 / N)
        # Rows are basis vectors already
        return mat

    @staticmethod
    def _sample_unit_ball(M: int, d: int, rng: np.random.RandomState) -> np.ndarray:
        if M <= 0:
            return np.zeros((0, d), dtype=float)
        G = rng.normal(loc=0.0, scale=1.0, size=(M, d))
        norms = np.linalg.norm(G, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        U = rng.rand(M, 1)
        radii = U ** (1.0 / d)
        X = (G / norms) * radii
        return X.astype(float)

    @staticmethod
    def _bank_quantiles(bank: np.ndarray, X_ref: np.ndarray, p_quantile: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # bank: (80,80) rows; compute |X_ref @ bank.T|
        Y = np.abs(X_ref @ bank.T)  # shape (M, 80)
        q50 = np.quantile(Y, 0.50, axis=0)
        q95 = np.quantile(Y, 0.95, axis=0)
        qp = np.quantile(Y, min(max(p_quantile, 1), 99) / 100.0, axis=0)
        # avoid exact zeros
        eps = 1e-12
        return np.maximum(q50, eps), np.maximum(q95, eps), np.maximum(qp, eps)

    def _greedy_pairs(self, n: int, stride: int, offset: int) -> List[Tuple[int, int]]:
        used = [False] * n
        edges: List[Tuple[int, int]] = []
        for q in range(n):
            a = (offset + q) % n
            b = (a + stride) % n
            if not used[a] and not used[b] and a != b:
                used[a] = True
                used[b] = True
                edges.append((a, b))
        return edges

    def _greedy_triads(self, n: int, stride: int, offset: int) -> List[Tuple[int, int, int]]:
        used = [False] * n
        triads: List[Tuple[int, int, int]] = []
        for q in range(n):
            a = (offset + q) % n
            b = (a + stride) % n
            c = (b + stride) % n
            if len({a, b, c}) == 3 and (not used[a]) and (not used[b]) and (not used[c]):
                used[a] = True
                used[b] = True
                used[c] = True
                triads.append((a, b, c))
        return triads

    def _schedule_layer_packings(self, l: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int, int]]]:
        # Deterministic fallback over coprime strides and rotated offsets
        n = self.n_qubits
        if n < 2:
            return [], []
        cop_n = self._coprimes(n)
        if len(cop_n) == 0:
            cop_n = [1]
        max_triad_possible = n // 3
        best_pairs: List[Tuple[int, int]] = []
        best_triads: List[Tuple[int, int, int]] = []
        best_ratio = -1.0

        # Try a bounded number of deterministic attempts
        for idx in range(len(cop_n)):
            stride = cop_n[(l + idx) % len(cop_n)]
            for off_rot in range(min(n, 5)):
                offset = (self.phys_offset[l] + off_rot) % n
                pairs = self._greedy_pairs(n, stride, offset)
                triads = self._greedy_triads(n, stride, offset)
                ratio = 0.0 if max_triad_possible == 0 else (len(triads) / max_triad_possible)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_pairs = pairs
                    best_triads = triads
                if ratio >= self.coverage_threshold:
                    return pairs, triads
        return best_pairs, best_triads
