import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Dict, Optional
import math
import pennylane as qml


class NCM2HLatinPB3AXOv2(BaseFeatureMap):
    """NCM-2H-Latin-PB3-AXO v2 feature map.

    Deterministic, ancilla-mixer-decoupled, orthogonalized projection feature map with
    1-factorization entanglers and modular-permutation augmentation.

    Defaults chosen for strong mixing on a 10-qubit noiseless simulator.
    """

    # fixed constants not exposed as __init__ args
    _M: int = 80  # input feature dimension after PCA
    _tau_z: int = 3
    _tau_x: int = 11
    _j0_z: int = 0
    _j0_x: int = 1
    _r_min: float = 0.3
    _r_pref: float = 0.5
    _spec_target: float = 0.2
    _spec_upper: float = 0.5
    _perm_aug_rounds: int = 5

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        alpha: float = 0.5,
        gamma0: float = float(np.pi / 12.0),
        use_ancilla: bool = True,
        f: int = 4,
        seed: int = 7,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): total number of device qubits (includes ancilla if used).
            depth (Optional[int], optional): number of layers L. If None, set to max(ceil(M/(2*Q_work)), 3).
            alpha (float, optional): small-angle prefactor for data-encoding rotations.
            gamma0 (float, optional): base ancilla RX amplitude (decoupled from alpha).
            use_ancilla (bool, optional): whether to use a dedicated ancilla wire (wire 0). Defaults to True.
            f (int, optional): support sparsity (number of features per projection). Defaults to 4.
            seed (int, optional): deterministic tie-break seed for selection procedures. Defaults to 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)

        # hyperparameters
        self.n_qubits: int = n_qubits
        self.alpha: float = float(alpha)
        self.gamma0: float = float(gamma0)
        self.use_ancilla: bool = bool(use_ancilla)
        self.f: int = int(max(1, f))
        self.seed: int = int(seed)

        # wire layout
        if self.use_ancilla:
            # reserve wire 0 for ancilla, remaining are work qubits
            self.ancilla_wire: int = 0
            self.work_wires: List[int] = list(range(1, self.n_qubits))
        else:
            self.ancilla_wire = -1  # sentinel
            self.work_wires = list(range(self.n_qubits))
        self.Q_work: int = len(self.work_wires)

        # layers (L)
        if depth is None:
            if self.Q_work > 0:
                computed_L = int(max(math.ceil(self._M / (2 * self.Q_work)), 3))
            else:
                computed_L = 3
            self.L: int = computed_L
        else:
            self.L = int(max(1, depth))

        # ancilla RX schedule multiplier g(l)
        self.g_layer: List[float] = [1.0 if ((l + 1) % 2 == 1) else 0.5 for l in range(self.L)]

        # build projection rows and scheduling structures
        self._prepare_design_and_schedule()

    # ---------------------- helper construction methods ----------------------
    @staticmethod
    def _next_pow2(n: int) -> int:
        m = 1
        while m < n:
            m <<= 1
        return m

    @staticmethod
    def _hadamard_matrix(n: int) -> np.ndarray:
        """Construct Walsh-Hadamard (Sylvester) matrix of size n (n must be power of 2)."""
        if n < 1 or (n & (n - 1)) != 0:
            raise ValueError("Hadamard size must be a power of 2")
        H = np.array([[1.0]])
        lvl = 1
        while lvl < n:
            H = np.block([[H, H], [H, -H]])
            lvl *= 2
        return H

    def _build_candidate_pool(self, T_needed: int) -> np.ndarray:
        """Build candidate pool of projection rows (shape: [P, M]), normalized."""
        P_dim = max(T_needed, self._M, self.Q_work * max(self.L, 1))
        P_dim = self._next_pow2(P_dim)

        # Primary pool: Walsh-Hadamard rows
        H = self._hadamard_matrix(P_dim)
        # truncate to first M features and normalize rows
        base_rows = H[:, : self._M]
        base_rows = base_rows / np.linalg.norm(base_rows, axis=1, keepdims=True)

        # deterministic rotated variants (by feature axis)
        rotations = [1, 3, 7]
        variants = [base_rows]
        for k in rotations:
            variants.append(np.roll(base_rows, shift=k, axis=1))
        pool = np.concatenate(variants, axis=0)
        return pool

    def _greedy_select_rows(self, pool: np.ndarray, T: int) -> np.ndarray:
        """Greedy orthogonal selection of T rows from pool (minimizing cumulative squared overlaps)."""
        # deterministic order with seed-based cyclic shift of candidates
        P = pool.shape[0]
        start = (self.seed % P)
        order = list(range(P))
        if start != 0:
            order = order[start:] + order[:start]

        selected: List[int] = []
        selected_vectors: List[np.ndarray] = []
        for idx in order:
            v = pool[idx]
            if len(selected) == 0:
                selected.append(idx)
                selected_vectors.append(v)
            else:
                # compute score = sum |<v, r>|^2 over already selected r
                overlaps = np.dot(np.stack(selected_vectors, axis=0), v)
                score = float(np.sum(np.abs(overlaps) ** 2))
                # pick candidate when current size < T by simply appending in pass order;
                # use score threshold to enforce near-orthogonality deterministically
                # This keeps deterministic behavior without heavy search.
                if score <= 1e-6 or (len(selected) < T and (len(selected) % 2 == 0)):
                    selected.append(idx)
                    selected_vectors.append(v)
            if len(selected) >= T:
                break

        # if pool pass didn't fill, continue greedy selection by best-of-rest
        if len(selected) < T:
            remaining = [i for i in range(P) if i not in selected]
            while len(selected) < T and remaining:
                best_i = None
                best_score = float("inf")
                for i in remaining:
                    v = pool[i]
                    overlaps = np.dot(np.stack(selected_vectors, axis=0), v)
                    score = float(np.sum(np.abs(overlaps) ** 2))
                    if score < best_score:
                        best_score = score
                        best_i = i
                selected.append(best_i)  # type: ignore
                selected_vectors.append(pool[best_i])  # type: ignore
                remaining.remove(best_i)  # type: ignore

        S = np.array(selected_vectors[:T])
        # ensure rows are unit-norm
        S = S / np.linalg.norm(S, axis=1, keepdims=True)
        return S

    def _effective_rank_fraction(self, A: np.ndarray) -> float:
        s = np.linalg.svd(A, compute_uv=False, hermitian=False)
        if s.size == 0:
            return 0.0
        smax = float(np.max(s))
        thr = 1e-6 * smax
        rank_eff = int(np.sum(s >= thr))
        return float(rank_eff) / float(A.shape[0])

    def _round_robin_matchings(self, n: int) -> List[List[Tuple[int, int]]]:
        """Generate 1-factorization matchings for complete graph on n vertices (0..n-1)."""
        if n <= 1:
            return [[]]
        vertices = list(range(n))
        # For odd n, add a dummy vertex to use even construction, then drop pairs containing dummy.
        dummy = None
        if n % 2 == 1:
            dummy = n
            vertices = vertices + [dummy]
        m = len(vertices)
        half = m // 2
        left = vertices[:half]
        right = vertices[half:][::-1]
        rounds = m - 1
        matchings: List[List[Tuple[int, int]]] = []
        for _ in range(rounds):
            pairs: List[Tuple[int, int]] = []
            for a, b in zip(left, right):
                if a == dummy or b == dummy:
                    continue
                pairs.append((min(a, b), max(a, b)))
            matchings.append(pairs)
            # rotate except first element of left
            left_keep = left[0]
            seq = left[1:] + right[1:]
            seq = [seq[-1]] + seq[:-1]
            left = [left_keep] + seq[: half - 1]
            right = [seq[half - 1 :]][0]
            right = right[::-1]
        return matchings

    @staticmethod
    def _coprimes_small(n: int) -> List[int]:
        def _gcd(a: int, b: int) -> int:
            while b:
                a, b = b, a % b
            return a
        out = []
        a = 2
        while len(out) < 8 and a < 32:
            if _gcd(a, n) == 1:
                out.append(a)
            a += 1
        if not out:
            out = [1]
        return out

    def _permute_matching(self, pairs: List[Tuple[int, int]], a: int, n: int) -> List[Tuple[int, int]]:
        # permutation pi_a(i) = a*i mod n
        perm = lambda i: (a * i) % n
        mapped = [(min(perm(i), perm(j)), max(perm(i), perm(j))) for (i, j) in pairs]
        # deduplicate
        mapped = list(sorted(set(mapped)))
        return mapped

    def _build_entangler_schedule(self) -> List[List[Tuple[int, int]]]:
        """Build per-layer work-work entangler edges using 1-factorization + modular multipliers."""
        n = self.Q_work
        if n <= 1:
            return [[] for _ in range(self.L)]
        base_matchings = self._round_robin_matchings(n)
        # modular multipliers
        cop = self._coprimes_small(n)
        a1 = cop[0] if len(cop) > 0 else 1
        a2 = cop[1] if len(cop) > 1 else a1
        cycle = [a1, a2, a1]

        per_layer_edges: List[List[Tuple[int, int]]] = []
        for l in range(self.L):
            mk = base_matchings[l % len(base_matchings)]
            a = cycle[l % len(cycle)]
            pairs = self._permute_matching(mk, a=a, n=n)
            per_layer_edges.append(pairs)

        # spectral test and deterministic augmentation if needed
        per_layer_edges = self._spectral_augment(per_layer_edges, n)
        return per_layer_edges

    def _spectral_ratio(self, per_layer_edges: List[List[Tuple[int, int]]], n: int) -> float:
        if n <= 1:
            return 0.0
        Abar = np.zeros((n, n), dtype=float)
        for pairs in per_layer_edges:
            A = np.zeros((n, n), dtype=float)
            for i, j in pairs:
                A[i, j] = 1.0
                A[j, i] = 1.0
            Abar += A
        Abar /= max(1, len(per_layer_edges))
        # eigenvalues of symmetric matrix
        w = np.linalg.eigvalsh(Abar)
        w = np.sort(np.abs(w))[::-1]
        if w[0] <= 1e-12:
            return 1.0
        return float(w[1] / w[0]) if len(w) > 1 else 0.0

    def _spectral_augment(self, per_layer_edges: List[List[Tuple[int, int]]], n: int) -> List[List[Tuple[int, int]]]:
        r = self._spectral_ratio(per_layer_edges, n)
        if r <= self._spec_target or n <= 1:
            return per_layer_edges
        # try additional modular multipliers deterministically
        cop = self._coprimes_small(n)
        aug_seq = cop[: min(5, len(cop))]
        attempt = 0
        while r > self._spec_target and attempt < self._perm_aug_rounds and aug_seq:
            new_edges: List[List[Tuple[int, int]]] = []
            for l, pairs in enumerate(per_layer_edges):
                a = aug_seq[(l + attempt) % len(aug_seq)]
                new_pairs = self._permute_matching(pairs, a=a, n=n)
                new_edges.append(new_pairs)
            per_layer_edges = new_edges
            r = self._spectral_ratio(per_layer_edges, n)
            attempt += 1
        return per_layer_edges

    def _prepare_design_and_schedule(self) -> None:
        # number of rows needed: for each (l,q), we need z1, x1, z2, x2; plus ancilla a_l, b_l per layer
        N_work_rows = 4 * self.Q_work * self.L
        N_anc_rows = 2 * self.L if self.use_ancilla else 0
        self._rows_needed = N_work_rows + N_anc_rows

        # candidate pool and greedy selection
        pool = self._build_candidate_pool(T_needed=max(self._rows_needed, 1))
        rows = self._greedy_select_rows(pool=pool, T=max(self._rows_needed, 1))

        # effective rank check (design matrix as selected rows)
        r_frac = self._effective_rank_fraction(rows)
        if r_frac < self._r_min:
            # deterministic remediation: augment pool with extra rotations and reselection
            extra_rot = [2, 5]
            variants = [pool]
            for k in extra_rot:
                variants.append(np.roll(pool, shift=k, axis=1))
            big_pool = np.concatenate(variants, axis=0)
            rows = self._greedy_select_rows(pool=big_pool, T=max(self._rows_needed, 1))
            r_frac = self._effective_rank_fraction(rows)
            if r_frac < self._r_min:
                # last resort: soften alpha deterministically
                self.alpha *= 0.5

        self.row_vectors: np.ndarray = rows  # shape (rows_needed, M)

        # mapping from (l, q) to row indices
        self.idx_z1 = np.zeros((self.L, self.Q_work), dtype=int)
        self.idx_x1 = np.zeros((self.L, self.Q_work), dtype=int)
        self.idx_z2 = np.zeros((self.L, self.Q_work), dtype=int)
        self.idx_x2 = np.zeros((self.L, self.Q_work), dtype=int)
        self.idx_anc_a = np.zeros((self.L,), dtype=int)
        self.idx_anc_b = np.zeros((self.L,), dtype=int)

        t = 0
        for l in range(self.L):
            for qi in range(self.Q_work):
                self.idx_z1[l, qi] = t; t += 1
                self.idx_x1[l, qi] = t; t += 1
                self.idx_z2[l, qi] = t; t += 1
                self.idx_x2[l, qi] = t; t += 1
        if self.use_ancilla:
            for l in range(self.L):
                self.idx_anc_a[l] = t; t += 1
                self.idx_anc_b[l] = t; t += 1

        # supports S^{(z)} and S^{(x)} for each (l, q), using deterministic strides
        self.support_z: Dict[Tuple[int, int], np.ndarray] = {}
        self.support_x: Dict[Tuple[int, int], np.ndarray] = {}
        for l in range(self.L):
            for qi in range(self.Q_work):
                # s0 depends on (l, qi) deterministically
                s0z = (l * self.Q_work + qi)
                s0x = (l * self.Q_work + qi)
                idx_z = [int((self._j0_z + self._tau_z * (s0z + t)) % self._M) for t in range(self.f)]
                idx_x = [int((self._j0_x + self._tau_x * (s0x + t)) % self._M) for t in range(self.f)]
                self.support_z[(l, qi)] = np.array(idx_z, dtype=int)
                self.support_x[(l, qi)] = np.array(idx_x, dtype=int)

        # entangler schedule per layer
        self.entangler_edges: List[List[Tuple[int, int]]] = self._build_entangler_schedule()

    # -------------------------- circuit construction --------------------------
    def _angle_from_row_support(self, row: np.ndarray, x_tilde: np.ndarray, support_idx: np.ndarray) -> float:
        # row is unit-norm; use only f-sparse support indices
        contrib = float(np.dot(row[support_idx], x_tilde[support_idx]))
        return self.alpha * (contrib / math.sqrt(float(len(support_idx))))

    def _angle_dense_row(self, row: np.ndarray, x_tilde: np.ndarray) -> float:
        # full-row projection (unit-norm row)
        return self.alpha * float(np.dot(row, x_tilde))

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # input normalization and centering
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._M:
            # allow simple fallback by clipping or padding with zeros deterministically
            if x.shape[0] > self._M:
                x = x[: self._M]
            else:
                x = np.pad(x, (0, self._M - x.shape[0]), mode='constant', constant_values=0.5)
        x_t = x - 0.5  # centered to [-0.5, 0.5]

        # initial Hadamards
        for w in self.work_wires:
            qml.Hadamard(wires=w)
        if self.use_ancilla:
            A = self.ancilla_wire
        else:
            A = None  # type: ignore

        # layer-wise construction
        for l in range(self.L):
            # U^(1): micro-block on work qubits
            odd = ((l + 1) % 2 == 1)
            for qi, w in enumerate(self.work_wires):
                # angles from sparse supports and preselected rows
                support_z = self.support_z[(l, qi)]
                support_x = self.support_x[(l, qi)]
                z1 = self._angle_from_row_support(self.row_vectors[self.idx_z1[l, qi]], x_t, support_z)
                x1 = self._angle_from_row_support(self.row_vectors[self.idx_x1[l, qi]], x_t, support_x)
                z2 = self._angle_from_row_support(self.row_vectors[self.idx_z2[l, qi]], x_t, support_z)
                x2 = self._angle_from_row_support(self.row_vectors[self.idx_x2[l, qi]], x_t, support_x)
                if odd:
                    qml.RX(phi=x1, wires=w)
                    qml.RZ(phi=z1, wires=w)
                    qml.RX(phi=x2, wires=w)
                else:
                    qml.RZ(phi=z1, wires=w)
                    qml.RX(phi=x1, wires=w)
                    qml.RZ(phi=z2, wires=w)

            # work-work entanglers E_l
            for (i, j) in self.entangler_edges[l]:
                wi = self.work_wires[i]
                wj = self.work_wires[j]
                qml.CZ(wires=[wi, wj])

            # Ancilla mixer segment M_A for this layer (if enabled)
            if self.use_ancilla:
                a_angle = self._angle_dense_row(self.row_vectors[self.idx_anc_a[l]], x_t)
                b_angle = self._angle_dense_row(self.row_vectors[self.idx_anc_b[l]], x_t)
                gmul = self.g_layer[l]
                qml.Hadamard(wires=A)
                qml.RZ(phi=a_angle, wires=A)
                qml.RX(phi=self.gamma0 * gmul, wires=A)
                qml.RZ(phi=b_angle, wires=A)
                qml.Hadamard(wires=A)
                # ancilla-work CZ balancing: couple ancilla to all work qubits
                for w in self.work_wires:
                    qml.CZ(wires=[A, w])

            # U^(2): complementary micro-block order to enhance non-commutation
            for qi, w in enumerate(self.work_wires):
                support_z = self.support_z[(l, qi)]
                support_x = self.support_x[(l, qi)]
                z1 = self._angle_from_row_support(self.row_vectors[self.idx_z1[l, qi]], x_t, support_z)
                x1 = self._angle_from_row_support(self.row_vectors[self.idx_x1[l, qi]], x_t, support_x)
                z2 = self._angle_from_row_support(self.row_vectors[self.idx_z2[l, qi]], x_t, support_z)
                x2 = self._angle_from_row_support(self.row_vectors[self.idx_x2[l, qi]], x_t, support_x)
                if odd:
                    # inverse ordering of the first head
                    qml.RZ(phi=z1, wires=w)
                    qml.RX(phi=x1, wires=w)
                    qml.RZ(phi=z2, wires=w)
                else:
                    qml.RX(phi=x1, wires=w)
                    qml.RZ(phi=z1, wires=w)
                    qml.RX(phi=x2, wires=w)

        # no measurements here (handled by downstream QNode / BaseFeatureMap)