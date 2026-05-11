import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Tuple
import math


class DOPEAXYV12FeatureMap(BaseFeatureMap):
    """DOPE-AXY v1.2 — Regularized Per-Entangler Scaling & Low-L Coverage Scheduler.

    Deterministic, non-trainable feature map implementing:
      - Orthonormal DCT-II basis linear encodings for single- and two-qubit angles
      - Per-entangler scaling with deterministic regularization (clip by 90th percentile)
      - Low-depth coverage scheduler via multiple stride groups (t) chosen from a heuristic
      - Axis cycling across ZZ -> XX -> YY
      - Optional wire permutation per layer and light mixing CZ ring (M_l)

    Notes:
      - The map is dimension-agnostic but defaults to PCA-80; constants are (re)built lazily on
        the first call with x, keyed by x.shape[0].
      - No mid-circuit measurement or outputs are performed here; this only encodes x.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 8,
        L_target: Optional[int] = None,
        beta: float = 0.2,
        basis: str = "dct",  # 'dct' recommended for N=80
        seed: int = 1337,
        scale_mode: str = "clip",  # {'clip', 'compress'}
        t_stride_groups: Optional[int] = None,
        add_mixing: bool = True,
        use_wire_permutation: bool = True,
    ) -> None:
        """Initialize the DOPE-AXY v1.2 feature map.

        Args:
            n_qubits (int): number of qubits
            n_layers (int, optional): depth L. Defaults to 8.
            L_target (Optional[int], optional): target L for coverage heuristic. Defaults to n_layers.
            beta (float, optional): bias term for U_Z phase, scales direct coordinate injection. Defaults to 0.2.
            basis (str, optional): basis for linear embeddings ('dct' or 'walsh'). Defaults to 'dct'.
            seed (int, optional): deterministic seed for LCG and permutations. Defaults to 1337.
            scale_mode (str, optional): per-edge scaling regularization ('clip' or 'compress'). Defaults to 'clip'.
            t_stride_groups (Optional[int], optional): override stride groups t; if None, computed heuristically. Defaults to None.
            add_mixing (bool, optional): include M_l as CZ ring before data entanglers. Defaults to True.
            use_wire_permutation (bool, optional): cycle a deterministic per-layer wire permutation. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.beta: float = float(beta)
        self.basis: str = str(basis).lower()
        self.seed: int = int(seed)
        self.scale_mode: str = str(scale_mode).lower()
        self.t_override: Optional[int] = int(t_stride_groups) if t_stride_groups is not None else None
        self.add_mixing: bool = bool(add_mixing)
        self.use_wire_permutation: bool = bool(use_wire_permutation)
        self.L_target: int = int(L_target) if L_target is not None else int(n_layers)

        # Fixed deterministic constants
        self._axis_cycle = ("zz", "xx", "yy")
        self._offset_a = 3  # coprime to 80
        self._offset_b_step = 7
        self._endpoint_shifts = [0, 41]  # co-prime style diversity across rows
        self._tau_shift = 13  # for the beta term index shift

        # Lazily built per input-dimension
        self._pre_dim: Optional[int] = None
        self._A: Optional[np.ndarray] = None
        self._B: Optional[np.ndarray] = None
        self._t: Optional[int] = None
        self._R0: Optional[np.ndarray] = None  # length n_qubits
        self._stride_sets: Optional[np.ndarray] = None  # shape (t, n_qubits)
        self._phi_rows: Optional[np.ndarray] = None  # shape (L, n_qubits)
        self._edge_rows_i: Optional[np.ndarray] = None  # shape (L, n_qubits)
        self._edge_rows_j: Optional[np.ndarray] = None  # shape (L, n_qubits)
        self._edge_parity: Optional[np.ndarray] = None  # shape (L, n_qubits), {0,1}
        self._edge_sprime: Optional[np.ndarray] = None  # shape (L, n_qubits)
        self._s_phi: Optional[float] = None

    # ------------------------------ Helpers (deterministic precomputation) ------------------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    @staticmethod
    def _coprime(a: int, b: int) -> bool:
        return DOPEAXYV12FeatureMap._gcd(a, b) == 1

    @staticmethod
    def _dct2_orthonormal(N: int) -> np.ndarray:
        # Orthonormal DCT-II (MATLAB style, unitary rows)
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        mat = np.cos(np.pi * (n + 0.5) * k / N)
        mat[0, :] *= 1.0 / np.sqrt(N)
        if N > 1:
            mat[1:, :] *= np.sqrt(2.0 / N)
        return mat

    @staticmethod
    def _walsh_hadamard(N: int) -> np.ndarray:
        # For non power-of-two N, fall back to DCT. Otherwise, normalized Walsh-Hadamard (Sylvester order)
        if (N & (N - 1)) != 0:
            return DOPEAXYV12FeatureMap._dct2_orthonormal(N)
        H = np.array([[1.0]])
        while H.shape[0] < N:
            H = np.block([[H, H], [H, -H]])
        H = H / np.sqrt(N)
        return H

    def _rng(self, seed: int) -> np.random.RandomState:
        return np.random.RandomState(seed)

    def _generate_stride_sets(self, N: int, t: int) -> np.ndarray:
        # Generate t stride sets of length n_qubits each, coprime with N
        rng = self._rng(self.seed ^ 0x9E3779B97F4A7C15 & 0xFFFFFFFF)
        strides = np.zeros((t, self.n_qubits), dtype=int)
        for u in range(t):
            q = 0
            seen = set()
            while q < self.n_qubits:
                # Draw in [1, N-1]
                cand = int(rng.randint(1, max(2, N)))  # avoid 0
                if cand % N == 0:
                    continue
                cand %= N
                if cand == 0:
                    cand = 1
                # ensure coprime and avoid duplicates within the set for better spread
                if self._coprime(cand, N) and cand not in seen:
                    strides[u, q] = cand
                    seen.add(cand)
                    q += 1
        return strides

    def _heuristic_t(self, N: int) -> int:
        if self.t_override is not None:
            return max(1, int(self.t_override))
        # ln(10) ~ 2.3026 for ~90% coverage
        val = math.ceil((2.3026 * float(N)) / (float(self.n_qubits) * float(self.L_target)))
        return max(1, int(val))

    def _wire_perm(self, l: int, q: int) -> int:
        if not self.use_wire_permutation:
            return q
        return (q + l) % self.n_qubits

    def _offset(self, l: int, u: int, N: int) -> int:
        return (self._offset_a * l + (u * self._offset_b_step)) % N

    def _build_R0(self, N: int) -> np.ndarray:
        # Evenly spread, then seeded rotation
        base = np.array([int(np.floor(q * N / self.n_qubits)) for q in range(self.n_qubits)], dtype=int)
        shift = int(self.seed % max(1, N))
        R0 = (base + shift) % N
        return R0

    def _perm_optimize_R0(self, N: int, A: np.ndarray, B: np.ndarray, R0: np.ndarray, K: int = 500) -> np.ndarray:
        # Greedy deterministic improvement of minimal L1 for pair combos on base ring (layer 0)
        rng = self._rng(self.seed ^ 0xA5A5A5A5)
        R = R0.copy()
        # compute baseline metric
        def min_pair_L1(Rcur: np.ndarray) -> float:
            # layer l=0, group u=0
            l = 0
            u = 0
            off = self._offset(l, u, N)
            rows = (Rcur + l * self._stride_sets[u] + off) % N
            # ring pairs with endpoint shift 0
            min_val = np.inf
            for q in range(self.n_qubits):
                ri = rows[q]
                rj = rows[(q + 1) % self.n_qubits]
                bi = B[ri]
                bj = B[rj]
                l1p = np.sum(np.abs(bi + bj))
                l1m = np.sum(np.abs(bi - bj))
                cand = max(l1p, l1m)  # we will choose the larger denom in actual encoding
                if cand < min_val:
                    min_val = cand
            return float(min_val)

        if self._stride_sets is None:
            # minimal dependency order: ensure strides exist
            self._stride_sets = self._generate_stride_sets(N=N, t=self._t)
        best = min_pair_L1(R)
        n = self.n_qubits
        # Deterministic sequence of candidate swaps
        for _ in range(int(K)):
            i = int(rng.randint(0, n))
            j = int(rng.randint(0, n))
            if i == j:
                continue
            R[i], R[j] = R[j], R[i]
            val = min_pair_L1(R)
            if val + 1e-12 >= best:
                best = val
            else:
                # revert
                R[i], R[j] = R[j], R[i]
        return R

    def _precompute(self, N: int) -> None:
        # Basis matrices
        if self.basis == "dct":
            A = self._dct2_orthonormal(N)
            B = A.copy()
        else:
            A = self._walsh_hadamard(N)
            B = A.copy()

        # stride groups t
        t = self._heuristic_t(N)
        stride_sets = self._generate_stride_sets(N=N, t=t)

        # Initial R0 and permutation-optimization (deterministic)
        R0 = self._build_R0(N)
        self._t = t
        self._stride_sets = stride_sets
        R0_opt = self._perm_optimize_R0(N=N, A=A, B=B, R0=R0, K=500)

        # Precompute row schedules for all layers
        L = self.n_layers
        n = self.n_qubits
        phi_rows = np.zeros((L, n), dtype=int)
        edge_rows_i = np.zeros((L, n), dtype=int)
        edge_rows_j = np.zeros((L, n), dtype=int)
        edge_parity = np.zeros((L, n), dtype=int)
        raw_scales = []

        for l in range(L):
            u = l % t
            off_l = self._offset(l=l, u=u, N=N)
            # R rows per qubit for this layer
            rows = (R0_opt + l * stride_sets[u] + off_l) % N
            phi_rows[l, :] = rows
            # endpoint shift selection (deterministic)
            e_shift = self._endpoint_shifts[l % len(self._endpoint_shifts)] % N

            for q in range(n):
                # ring edge (q, q+1)
                ri = int(rows[q])
                rj = int((rows[(q + 1) % n] + e_shift) % N)
                bi = B[ri]
                bj = B[rj]
                l1p = float(np.sum(np.abs(bi + bj)))
                l1m = float(np.sum(np.abs(bi - bj)))
                # Choose parity to maximize denominator => reduces scale and heterogeneity
                if l1p >= l1m:
                    parity = 0
                    denom = l1p
                else:
                    parity = 1
                    denom = l1m
                # raw scaling per-edge (π/6)*(√2/||...||_1)
                s_raw = (np.pi / 6.0) * (np.sqrt(2.0) / max(1e-12, denom))

                edge_rows_i[l, q] = ri
                edge_rows_j[l, q] = rj
                edge_parity[l, q] = parity
                raw_scales.append(s_raw)

        raw_scales = np.array(raw_scales, dtype=float)
        # Regularization parameters
        # s_min ~ π / (6 * sqrt(2N))
        s_min = float(np.pi / (6.0 * np.sqrt(2.0 * float(N))))
        if self.scale_mode == "compress":
            mu = float(np.median(raw_scales))
            q1 = float(np.quantile(raw_scales, 0.25))
            q3 = float(np.quantile(raw_scales, 0.75))
            tau = max(1e-12, q3 - q1)
            s_reg = mu + tau * np.tanh((raw_scales - mu) / tau)
            s_reg = np.maximum(s_reg, s_min)
        else:
            s90 = float(np.quantile(raw_scales, 0.9))
            s_reg = np.clip(raw_scales, a_min=s_min, a_max=s90)

        # Map s_reg back to (L, n)
        edge_sprime = s_reg.reshape((self.n_layers, self.n_qubits))

        # s_phi scaling: constrain max |phi| ~= pi/3 over x in [0,1]^N on used rows
        used_rows = np.unique(phi_rows)
        # L1 norms of A rows used
        a_l1 = np.array([np.sum(np.abs(A[r])) for r in used_rows], dtype=float)
        a_l1_max = float(np.max(a_l1)) if a_l1.size > 0 else 1.0
        s_phi = (np.pi / 3.0) / max(1e-12, a_l1_max)
        s_phi *= 0.85  # headroom

        # Bind
        self._pre_dim = N
        self._A = A
        self._B = B
        self._R0 = R0_opt
        self._stride_sets = stride_sets
        self._t = t
        self._phi_rows = phi_rows
        self._edge_rows_i = edge_rows_i
        self._edge_rows_j = edge_rows_j
        self._edge_parity = edge_parity
        self._edge_sprime = edge_sprime
        self._s_phi = s_phi

    def _ensure_precomputed(self, x: np.ndarray) -> None:
        N = int(x.shape[0])
        if self._pre_dim is None or self._pre_dim != N:
            self._precompute(N)

    # ------------------------------------ Quantum circuit ------------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure deterministic precomputation for current input dimension
        self._ensure_precomputed(x)
        assert self._A is not None and self._B is not None
        assert self._phi_rows is not None and self._edge_rows_i is not None
        assert self._edge_rows_j is not None and self._edge_parity is not None
        assert self._edge_sprime is not None and self._s_phi is not None

        A = self._A
        B = self._B
        L = self.n_layers
        n = self.n_qubits
        N = self._pre_dim  # type: ignore
        t = self._t  # type: ignore
        s_phi = self._s_phi

        # Initial H layer
        for w in range(n):
            qml.Hadamard(wires=w)

        # Layered encoding
        for l in range(L):
            u = l % int(t)
            # U_Z^{(l)}(x): product of RZ on permuted wires
            for q in range(n):
                w_phys = self._wire_perm(l=l, q=q)
                r_idx = int(self._phi_rows[l, q])
                # phi = s_phi * a_r^T x + beta * x_{tau}
                phi = float(s_phi * float(np.dot(A[r_idx], x)) + self.beta * float(x[(r_idx + self._tau_shift) % N]))
                qml.RZ(phi=phi, wires=w_phys)

            # M_l: simple CZ ring (optional) on permuted wires
            if self.add_mixing:
                for q in range(n):
                    wi = self._wire_perm(l=l, q=q)
                    wj = self._wire_perm(l=l, q=(q + 1) % n)
                    if wi != wj:
                        qml.CZ(wires=[wi, wj])

            # E_l(x): data-dependent Pauli entanglers with regularized scales
            axis = self._axis_cycle[l % len(self._axis_cycle)]
            for q in range(n):
                wi = self._wire_perm(l=l, q=q)
                wj = self._wire_perm(l=l, q=(q + 1) % n)
                if wi == wj:
                    continue
                ri = int(self._edge_rows_i[l, q])
                rj = int(self._edge_rows_j[l, q])
                parity = int(self._edge_parity[l, q])
                s_gamma = float(self._edge_sprime[l, q])
                # gamma(x) = s' * 1/sqrt(2) * (b_ri^T x + (-1)^p b_rj^T x)
                vi = float(np.dot(B[ri], x))
                vj = float(np.dot(B[rj], x))
                comb = vi + ((-1.0) ** parity) * vj
                gamma = s_gamma * (comb / np.sqrt(2.0))
                angle = 2.0 * gamma  # IsingXX/YY/ZZ implement exp(-i angle/2 * P)
                if axis == "zz":
                    qml.IsingZZ(phi=angle, wires=[wi, wj])
                elif axis == "xx":
                    qml.IsingXX(phi=angle, wires=[wi, wj])
                else:
                    qml.IsingYY(phi=angle, wires=[wi, wj])

        # No measurements here (feature map only)
