import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class WLFSRTriadECDyadics(BaseFeatureMap):
    """WLFSR-Triad + EC-Dyadics (SRHT-anchored) feature map.

    Deterministic SRHT anchoring, triad indexing via LFSR-affine mapping,
    and dyadic-offset entanglers with 3-color implementation.

    Args:
        n_qubits (int): number of qubits
        n_layers (int | None): number of encoder layers; if None, computed from n_qubits
        layers_scale (float): scale to set layers via ceil(layers_scale * L / (3*n))
        lambda_rot (float): global strength for single-qubit rotation angles
        lambda_ent (float): global strength for ZZ entangler angles

    Notes:
        - Input x must have shape (80,).
        - No measurements are performed.
        - Deterministic, seed-free at runtime (fixed internal seeds).
    """

    # Fixed constants of the design
    _K: int = 80              # target SRHT-projected dimension
    _N_SRHT: int = 128        # SRHT working dimension (nextPow2(80))
    _t1: int = 32             # triad offset 1
    _t2: int = 64             # triad offset 2
    _alpha: int = 3           # affine bijection multiplier for h(s)
    _beta: int = 1            # affine bijection offset for h(s)
    _g: int = 3               # base for power seeding when L is prime
    _rng_seed: int = 42       # fixed seed for SRHT sign pattern and S selection

    def __init__(
        self,
        n_qubits: int,
        n_layers: int | None = None,
        layers_scale: float = 1.2,
        lambda_rot: float = 0.85,
        lambda_ent: float = 0.30,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers_scale: float = float(layers_scale)
        self.lambda_rot: float = float(lambda_rot)
        self.lambda_ent: float = float(lambda_ent)

        # Choose LFSR order m and period L per scalability rules.
        # For n <= 127, anchor to m=7 to leverage pruned H128 rows deterministically.
        if n_qubits <= 127:
            self.m: int = 7
        else:
            # minimal m s.t. L = 2^m - 1 >= n_qubits
            self.m = int(math.ceil(math.log2(n_qubits + 1)))
            if self.m < 7:
                self.m = 7
        self.L: int = (1 << self.m) - 1

        # Auto layers if not supplied
        if n_layers is None:
            # coverage-first heuristic: ceil(scale * L / (3n))
            auto_layers = int(math.ceil(self.layers_scale * self.L / max(3 * self.n_qubits, 1)))
            self.n_layers: int = max(1, auto_layers)
        else:
            self.n_layers = int(n_layers)

        # SRHT setup (fixed, deterministic)
        self._srht_signs: np.ndarray
        self._srht_select_rows: np.ndarray
        self._srht_signs, self._srht_select_rows = self._build_srht_anchors()

        # Build c-bank (row directions) of size L x K
        # When m==7, use greedy-pruned rows from H128 (excluding row 127) and map Z_L to these 127 rows.
        # When m!=7, fall back to deterministic Hadamard rows of H_{2^m} with direct mapping.
        self._row_index_map: np.ndarray  # maps r in [0..L-1] -> actual Hadamard row index
        self._c_bank: np.ndarray         # shape (L, K) with entries in {+1, -1}
        self._row_index_map, self._c_bank = self._build_c_bank()

        # Seeds and per-layer offsets
        self._seed_indices: np.ndarray = self._build_seeds(self.L, self.n_qubits)
        self._offset_B: int = self._choose_coprime_B(self.L)

        # Precompute dyadic offsets for entanglers
        self._dyadic_offsets: List[int] = self._build_dyadic_offsets(self.n_qubits)

    # -----------------------
    # Feature map circuit
    # -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # 1) Deterministic SRHT projection to K=80
        y: np.ndarray = self._srht_project(x)

        # 2) Apply layered encoder
        for ell in range(self.n_layers):
            # Per-layer coefficients for single-qubit rotations (deterministic)
            cZ = self.lambda_rot * math.pi * self._frac(math.sqrt(2.0) * (ell + 1))
            phi = (1.0 + math.sqrt(5.0)) * 0.5
            cX = self.lambda_rot * math.pi * self._frac(phi * (ell + 1))
            cY = self.lambda_rot * math.pi * self._frac(math.sqrt(3.0) * (ell + 1))

            # Per-layer global entangler angle
            theta_ent = self.lambda_ent * math.pi * float(np.mean(np.abs(y)))

            # Streaming offset
            O_ell = (ell * self._offset_B) % self.L

            # Single-qubit data re-upload (RY, RX, RZ)
            for q in range(self.n_qubits):
                # Base index with affine folding h(s)
                s_q = (int(self._seed_indices[q]) + O_ell) % self.L
                idx_base = (self._alpha * s_q + self._beta) % self.L

                rZ = idx_base
                rX = (idx_base + self._t1) % self.L
                rY = (idx_base + self._t2) % self.L

                # Inner products with c-bank directions
                vz = float(np.dot(self._c_bank[rZ], y))
                vx = float(np.dot(self._c_bank[rX], y))
                vy = float(np.dot(self._c_bank[rY], y))

                thetaZ = cZ * vz
                thetaX = cX * vx
                thetaY = cY * vy

                qml.RY(phi=thetaY, wires=q)
                qml.RX(phi=thetaX, wires=q)
                qml.RZ(phi=thetaZ, wires=q)

            # Dyadic offset ZZ entanglers with 3-color implementation
            if self._dyadic_offsets:
                for offset in self._dyadic_offsets:
                    edges = self._matching_edges(offset, self.n_qubits)
                    if not edges:
                        continue
                    # 3-color split (deterministic partition)
                    nE = len(edges)
                    t1 = nE // 3
                    t2 = (2 * nE) // 3
                    E1 = edges[:t1]
                    E2 = edges[t1:t2]
                    E3 = edges[t2:]

                    # Color 1: direct ZZ
                    for (i, j) in E1:
                        qml.IsingZZ(phi=theta_ent, wires=[i, j])
                    # Color 2: H on i
                    for (i, j) in E2:
                        qml.Hadamard(wires=i)
                        qml.IsingZZ(phi=theta_ent, wires=[i, j])
                        qml.Hadamard(wires=i)
                    # Color 3: H on j
                    for (i, j) in E3:
                        qml.Hadamard(wires=j)
                        qml.IsingZZ(phi=theta_ent, wires=[i, j])
                        qml.Hadamard(wires=j)

    # -----------------------
    # Helpers: SRHT
    # -----------------------
    def _build_srht_anchors(self) -> Tuple[np.ndarray, np.ndarray]:
        """Build SRHT sign diagonal and row selector S (size K=80).
        Returns:
            (signs, S_rows)
        """
        rng = np.random.RandomState(self._rng_seed)
        signs = rng.choice([-1.0, 1.0], size=self._N_SRHT).astype(float)
        # Deterministic row selector of size K from [0..N_SRHT-1]
        # Use near-uniform stride based on golden ratio spacing.
        N = self._N_SRHT
        K = self._K
        # evenly-spaced indices without randomness
        S_rows = np.floor(np.arange(K) * (N / K)).astype(int)
        # Ensure uniqueness and in-range
        S_rows = np.clip(S_rows, 0, N - 1)
        # Deduplicate while keeping order
        S_rows = np.array(sorted(set(S_rows), key=list(S_rows).index))
        # If any duplicates removed, fill up deterministically
        if S_rows.shape[0] < K:
            needed = K - S_rows.shape[0]
            pool = [i for i in range(N) if i not in set(S_rows.tolist())]
            S_rows = np.concatenate([S_rows, np.array(pool[:needed], dtype=int)])
        return signs, S_rows.astype(int)

    def _srht_project(self, x: np.ndarray) -> np.ndarray:
        """Apply SRHT: pad->signs->Hadamard->select rows->scale to R^K.
        Returns K=80 vector.
        """
        K = self._K
        N = self._N_SRHT
        xp = np.zeros(N, dtype=float)
        # x is in [0,1]; copy first K entries
        x_in = np.asarray(x, dtype=float).reshape(-1)
        xp[:min(K, x_in.size)] = x_in[:min(K, x_in.size)]
        # Sign diagonal
        xp *= self._srht_signs
        # FWHT (normalized)
        hf = self._fwht_normalized(xp)
        # Row selection and final normalization by sqrt(K)
        y = hf[self._srht_select_rows] / math.sqrt(K)
        return y.astype(float)

    @staticmethod
    def _fwht_normalized(a: np.ndarray) -> np.ndarray:
        """Normalized fast Walsh-Hadamard transform (size must be power of two)."""
        h = 1
        x = a.astype(float).copy()
        n = x.shape[0]
        while h < n:
            for i in range(0, n, h << 1):
                i1 = i + h
                for j in range(i, i1):
                    u = x[j]
                    v = x[j + h]
                    x[j] = u + v
                    x[j + h] = u - v
            h <<= 1
        return x / math.sqrt(n)

    # -----------------------
    # Helpers: Hadamard rows and c-bank
    # -----------------------
    def _build_c_bank(self) -> Tuple[np.ndarray, np.ndarray]:
        """Build mapping Z_L -> Hadamard row indices and the c-bank matrix (L x K)."""
        L = self.L
        K = self._K
        m = self.m
        N = 1 << m

        # Column indices used to restrict rows to length K
        col_idx = np.floor(np.arange(K) * (N / K)).astype(int)

        if m == 7:
            # Greedy prune 127 rows from H128 excluding row 127
            candidates = [r for r in range(N) if r != (N - 1)]
            C = self._hadamard_rows_subset(candidates, col_idx, N)
            selected = self._greedy_prune(C)
            # Map r in [0..126] to selected Hadamard row indices
            row_index_map = np.array([candidates[idx] for idx in selected], dtype=int)
            # Build c-bank (entries in {+1,-1})
            c_bank = self._rows_to_signs(row_index_map, col_idx, N)
        else:
            # Direct mapping: take first L rows [0..L-1]
            row_index_map = np.arange(L, dtype=int)
            c_bank = self._rows_to_signs(row_index_map, col_idx, N)

        return row_index_map, c_bank

    def _hadamard_rows_subset(self, rows: List[int], cols: np.ndarray, N: int) -> np.ndarray:
        """Return matrix of shape (len(rows), len(cols)) with signs of H_N[rows, cols]."""
        M = len(rows)
        K = len(cols)
        out = np.empty((M, K), dtype=int)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                out[i, j] = self._walsh_sign(r, c)
        return out

    def _rows_to_signs(self, rows: np.ndarray, cols: np.ndarray, N: int) -> np.ndarray:
        """Build sign matrix for given rows and cols (values in {+1,-1})."""
        L = rows.shape[0]
        K = cols.shape[0]
        out = np.empty((L, K), dtype=float)
        for i in range(L):
            r = int(rows[i])
            for j in range(K):
                out[i, j] = float(self._walsh_sign(r, int(cols[j])))
        return out

    @staticmethod
    def _walsh_sign(i: int, j: int) -> int:
        """Entry sign of unnormalized Walsh-Hadamard H_N at (i,j): (-1)^{<i,j>} in {+1,-1}."""
        return 1 if ((i & j).bit_count() % 2 == 0) else -1

    def _greedy_prune(self, C: np.ndarray) -> List[int]:
        """Greedy deterministic pruning to select 127 low-coherence rows from candidates C.
        C has shape (num_candidates, K) with entries in {+1,-1}.
        Returns list of indices into C of length 127.
        """
        num_target = 127
        num_cand = C.shape[0]
        selected: List[int] = []
        # Start with the first candidate deterministically
        selected.append(0)
        # Normalize rows for inner-product comparability
        Cn = C.astype(float) / math.sqrt(C.shape[1])
        chosen = {0}
        # Precompute Gram with incremental updates avoided for simplicity; small sizes
        while len(selected) < min(num_target, num_cand):
            best_idx = None
            best_score = float("inf")
            for idx in range(num_cand):
                if idx in chosen:
                    continue
                # max absolute inner product with already selected
                max_corr = 0.0
                for si in selected:
                    corr = abs(float(np.dot(Cn[idx], Cn[si])))
                    if corr > max_corr:
                        max_corr = corr
                        # early abort if already worse
                        if max_corr >= best_score:
                            break
                if max_corr < best_score:
                    best_score = max_corr
                    best_idx = idx
            chosen.add(int(best_idx))
            selected.append(int(best_idx))
        return selected

    # -----------------------
    # Helpers: LFSR seeds and offsets
    # -----------------------
    def _build_seeds(self, L: int, n: int) -> np.ndarray:
        """Build injective seeds σ(q) for q=0..n-1 modulo L."""
        seeds = np.zeros(n, dtype=int)
        # primality test for small L
        is_prime = self._is_prime(L)
        if is_prime:
            g = self._g
            for q in range(n):
                seeds[q] = pow(g, q + 1, L)
        else:
            # affine seeding with stride s coprime to L
            s = 3
            while math.gcd(s, L) != 1:
                s += 2
            q0 = 1
            for q in range(n):
                seeds[q] = (s * (q + 1) + q0) % L
        return seeds

    @staticmethod
    def _is_prime(x: int) -> bool:
        if x <= 1:
            return False
        if x <= 3:
            return True
        if x % 2 == 0 or x % 3 == 0:
            return False
        i = 5
        while i * i <= x:
            if x % i == 0 or x % (i + 2) == 0:
                return False
            i += 6
        return True

    @staticmethod
    def _choose_coprime_B(L: int) -> int:
        # Start from floor(L/phi) and adjust to be coprime
        phi = (1.0 + math.sqrt(5.0)) * 0.5
        B = int(max(1, math.floor(L / phi)))
        while math.gcd(B, L) != 1:
            B += 1
        return B

    # -----------------------
    # Helpers: Dyadic offsets and pairings
    # -----------------------
    @staticmethod
    def _build_dyadic_offsets(n: int) -> List[int]:
        off = []
        max_off = n // 2
        p = 0
        while (1 << p) <= max_off:
            off.append(1 << p)
            p += 1
        return off

    @staticmethod
    def _matching_edges(offset: int, n: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        for i in range(n):
            j = (i + offset) % n
            if i < j:
                edges.append((i, j))
        return edges

    # -----------------------
    # Misc helpers
    # -----------------------
    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)
