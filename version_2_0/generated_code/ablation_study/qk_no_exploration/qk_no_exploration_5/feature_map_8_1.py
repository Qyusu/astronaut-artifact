import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class GAxisRRQR2CPPFeatureMap(BaseFeatureMap):
    """G-AXIS-RRQR-2C++ feature map.

    Axis-scaled generator bank with deterministic expander-style strides,
    low-discrepancy dithers (rational-quantized), and two commuting clusters (ZZ/XX).

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of reuploading passes. Defaults to 3.
        alpha_local (float, optional): single-qubit axis scale. Defaults to 0.5.
        alpha_ent (float, optional): two-qubit entangler scale. Defaults to 0.35.
        gamma (float, optional): dither intensity. Defaults to 0.15.
        Q_prime (int, optional): rationalization denominator. Defaults to 997.
        stride_budget (int, optional): max number of strides for composite n. Defaults to 6.
    """

    # fixed design constants
    _DATA_DIM_DEFAULT: int = 80
    _SEED: int = 1337

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        alpha_local: float = 0.5,
        alpha_ent: float = 0.35,
        gamma: float = 0.15,
        Q_prime: int = 997,
        stride_budget: int = 6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.alpha_local: float = float(alpha_local)
        self.alpha_ent: float = float(alpha_ent)
        self.gamma: float = float(gamma)
        self.Q_prime: int = int(Q_prime)
        self.stride_budget: int = int(stride_budget)

        # input data dimension (fixed by design; used to pre-build generators)
        self.data_dim: int = self._DATA_DIM_DEFAULT

        # deterministic stride construction
        self.strides: List[int] = self._build_strides(self.n_qubits, self.stride_budget)

        # unique undirected edges induced by strides
        self.edges: List[Tuple[int, int]] = self._build_edges(self.n_qubits, self.strides)
        self.n_edges: int = len(self.edges)

        # precompute deterministic permutations per pass
        self.wire_perms: List[np.ndarray] = [self._wire_perm(self.n_qubits, p) for p in range(self.depth)]
        self.feat_perms: List[np.ndarray] = [self._perm_indices(self.data_dim, p) for p in range(self.depth)]

        # generator banks (sparse Rademacher vectors) and dithers per pass
        k_local = max(8, self.data_dim // 5)  # sparse support size for singles
        k_edge = max(12, self.data_dim // 3)  # sparse support size for edges

        # single-qubit generators: shapes (depth, n_qubits, data_dim)
        self.gen_local_z = np.zeros((self.depth, self.n_qubits, self.data_dim), dtype=float)
        self.gen_local_y = np.zeros((self.depth, self.n_qubits, self.data_dim), dtype=float)
        for p in range(self.depth):
            for i in range(self.n_qubits):
                self.gen_local_z[p, i] = self._sparse_rademacher(self._mix_key(10_001, p, i), self.data_dim, k_local)
                self.gen_local_y[p, i] = self._sparse_rademacher(self._mix_key(10_002, p, i), self.data_dim, k_local)

        # edge generators: shapes (depth, n_edges, data_dim)
        self.gen_edge_zz = np.zeros((self.depth, self.n_edges, self.data_dim), dtype=float)
        self.gen_edge_xx = np.zeros((self.depth, self.n_edges, self.data_dim), dtype=float)
        for p in range(self.depth):
            for e in range(self.n_edges):
                self.gen_edge_zz[p, e] = self._sparse_rademacher(self._mix_key(20_001, p, e), self.data_dim, k_edge)
                self.gen_edge_xx[p, e] = self._sparse_rademacher(self._mix_key(20_002, p, e), self.data_dim, k_edge)

        # dithers (beta_r) via low-discrepancy u_r with rational-quantization
        self.beta_z = self._make_betas(self.depth * self.n_qubits, base=2).reshape(self.depth, self.n_qubits)
        self.beta_y = self._make_betas(self.depth * self.n_qubits, base=3).reshape(self.depth, self.n_qubits)
        self.beta_zz = self._make_betas(self.depth * self.n_edges, base=5).reshape(self.depth, self.n_edges)
        self.beta_xx = self._make_betas(self.depth * self.n_edges, base=7).reshape(self.depth, self.n_edges)

    # ------------------------ helper builders ------------------------
    def _is_prime(self, n: int) -> bool:
        if n <= 1:
            return False
        if n <= 3:
            return True
        if n % 2 == 0 or n % 3 == 0:
            return False
        i = 5
        while i * i <= n:
            if n % i == 0 or n % (i + 2) == 0:
                return False
            i += 6
        return True

    def _phi_factors(self, n: int) -> List[int]:
        # factors of n (for primitive root check when n is prime -> use n-1 factors)
        factors = []
        d = 2
        m = n
        while d * d <= m:
            if m % d == 0:
                factors.append(d)
                while m % d == 0:
                    m //= d
            d += 1
        if m > 1:
            factors.append(m)
        return factors

    def _primitive_root(self, p: int) -> int:
        # smallest primitive root modulo prime p
        assert self._is_prime(p)
        phi = p - 1
        factors = self._phi_factors(phi)
        for g in range(2, p):
            ok = True
            for q in factors:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2

    def _algebraic_connectivity(self, n: int, strides: List[int]) -> float:
        if n == 1:
            return 0.0
        A = np.zeros((n, n), dtype=float)
        for s in set(int(abs(s)) % n for s in strides if s % n != 0):
            for i in range(n):
                j = (i + s) % n
                if i != j:
                    A[i, j] = 1.0
                    A[j, i] = 1.0
        D = np.diag(np.sum(A, axis=1))
        L = D - A
        # use eigvalsh (symmetric)
        w = np.linalg.eigvalsh(L)
        w.sort()
        if len(w) >= 2:
            return float(w[1])
        return 0.0

    def _build_strides(self, n: int, k_max: int) -> List[int]:
        if n <= 2:
            return [1]
        if self._is_prime(n):
            g = self._primitive_root(n)
            t = int(math.ceil(0.5 * math.log2(n)))
            S = []
            cur = 1
            for _ in range(t):
                S.append(cur % n)
                cur = (cur * g) % n
            S = [s if s != 0 else 1 for s in S]
            S = sorted(set(S))
            return S
        # composite n: deterministic augmentation
        S = {1, int(math.sqrt(n)), n // 2}
        S = {s if s % n != 0 else 1 for s in S}
        S = {s if s != 0 else 1 for s in S}
        S = {int(s) for s in S}
        lam2 = self._algebraic_connectivity(n, list(S))
        lam_target = 0.5 / float(n)
        coprime_candidates = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
        idx = 0
        while (lam2 < lam_target) and (len(S) < max(1, k_max)) and (idx < len(coprime_candidates)):
            c = coprime_candidates[idx]
            idx += 1
            if math.gcd(c, n) == 1 and c not in S:
                S.add(c)
                lam2 = self._algebraic_connectivity(n, list(S))
        return sorted(S)

    def _build_edges(self, n: int, strides: List[int]) -> List[Tuple[int, int]]:
        edges = set()
        for s in strides:
            s = int(abs(s)) % n
            if s == 0:
                continue
            for i in range(n):
                j = (i + s) % n
                if i == j:
                    continue
                u, v = (i, j) if i < j else (j, i)
                edges.add((u, v))
        edges = sorted(edges)
        return edges

    def _co_prime_step(self, n: int) -> int:
        for k in [2, 3, 5, 7, 11, 13]:
            if math.gcd(k, n) == 1:
                return k
        return 1

    def _wire_perm(self, n: int, p: int) -> np.ndarray:
        step = self._co_prime_step(n)
        base = (np.arange(n) * step + p) % n
        if p % 2 == 1:
            base = base[::-1]
        if p % 3 == 2 and n > 2:
            # interleave (perfect shuffle style)
            even = base[::2]
            odd = base[1::2]
            base = np.concatenate([odd, even])
        return base.astype(int)

    def _perm_indices(self, length: int, p: int) -> np.ndarray:
        # permutation over features used before computing dot products
        idx = (np.arange(length) + (7 * p)) % length
        if p % 2 == 1:
            idx = idx[::-1]
        if p % 3 == 2 and length > 2:
            left = idx[::2]
            right = idx[1::2]
            idx = np.concatenate([right, left])
        return idx.astype(int)

    def _mix_key(self, a: int, b: int, c: int) -> int:
        # 64-bit mix
        x = (self._SEED ^ (a * 0x9E3779B185EBCA87)) & 0xFFFFFFFFFFFFFFFF
        x ^= (b * 0xD1B54A32D192ED03) & 0xFFFFFFFFFFFFFFFF
        x ^= (c * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return int(x)

    def _rng(self, key: int) -> np.random.Generator:
        return np.random.default_rng(np.random.PCG64(key))

    def _sparse_rademacher(self, key: int, dim: int, k: int) -> np.ndarray:
        # exactly k nonzeros in {-1,+1}, scaled to L1 norm 1
        k = int(max(1, min(dim, k)))
        rng = self._rng(key)
        idx = rng.choice(dim, size=k, replace=False)
        signs = rng.integers(0, 2, size=k) * 2 - 1  # {-1, +1}
        w = np.zeros(dim, dtype=float)
        w[idx] = signs.astype(float) / float(k)
        return w

    def _vd_corput(self, n: int, base: int, offset: int = 0) -> np.ndarray:
        # Van der Corput sequence in [0,1)
        seq = np.zeros(n, dtype=float)
        for t in range(n):
            x = 0.0
            f = 1.0
            i = t + 1 + offset
            while i > 0:
                f /= float(base)
                x += f * float(i % base)
                i //= base
            seq[t] = x
        return seq

    def _rq(self, v: np.ndarray) -> np.ndarray:
        return np.round(v * float(self.Q_prime)) / float(self.Q_prime)

    def _make_betas(self, count: int, base: int) -> np.ndarray:
        # u in [-1,1] from low-discrepancy, then beta = RQ(1 + gamma*u)
        u01 = self._vd_corput(count, base=base, offset=base)  # offset to avoid tiny first terms
        u = 2.0 * u01 - 1.0
        beta = 1.0 + self.gamma * u
        beta = self._rq(beta)
        return beta.astype(float)

    # ------------------------ circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the G-AXIS-RRQR-2C++ feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        d = self.data_dim
        # initial mixing
        for w in range(n):
            qml.Hadamard(wires=int(w))

        two_pi = 2.0 * math.pi

        # passes
        for p in range(self.depth):
            perm_wires = self.wire_perms[p]
            perm_feats = self.feat_perms[p]
            # feature permutation (work on a view to avoid allocations)
            x_p = x[perm_feats]

            # local single-qubit encodings (commuting when same axis, applied sequentially)
            for i_raw in range(n):
                w_idx = int(perm_wires[i_raw])
                # Z axis
                s_z = self.alpha_local * float(self.beta_z[p, i_raw])
                theta_z = two_pi * s_z * float(np.dot(self.gen_local_z[p, i_raw], x_p))
                qml.RZ(phi=theta_z, wires=w_idx)
                # Y axis
                s_y = self.alpha_local * float(self.beta_y[p, i_raw])
                theta_y = two_pi * s_y * float(np.dot(self.gen_local_y[p, i_raw], x_p))
                qml.RY(phi=theta_y, wires=w_idx)

            # entangling cluster 1: ZZ (commuting)
            for e, (u_base, v_base) in enumerate(self.edges):
                u = int(perm_wires[u_base])
                v = int(perm_wires[v_base])
                s_zz = self.alpha_ent * float(self.beta_zz[p, e])
                phi_zz = two_pi * s_zz * float(np.dot(self.gen_edge_zz[p, e], x_p))
                qml.IsingZZ(phi=phi_zz, wires=[u, v])

            # entangling cluster 2: XX (commuting)
            for e, (u_base, v_base) in enumerate(self.edges):
                u = int(perm_wires[u_base])
                v = int(perm_wires[v_base])
                s_xx = self.alpha_ent * float(self.beta_xx[p, e])
                phi_xx = two_pi * s_xx * float(np.dot(self.gen_edge_xx[p, e], x_p))
                qml.IsingXX(phi=phi_xx, wires=[u, v])
