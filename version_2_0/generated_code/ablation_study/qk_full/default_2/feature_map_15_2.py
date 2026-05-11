import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Dict, Optional
import math
import pennylane as qml


class SBFNCM2HHLCPB3ALTZX(BaseFeatureMap):
    """Stabilized Block-Factorized NCM-2H-HLC-PB3-ALTZX feature map.

    Deterministic, block-factorized data encoding with two micro-heads per block, 1-factorization
    entanglers with modular permutation augmentation, and ancilla mixer with decoupled RX and CRZ.

    Defaults target a 10-qubit noiseless simulator (9 work + 1 ancilla), but construction is
    qubit-agnostic and adapts to any number of qubits.
    """

    # Fixed constants (not exposed via __init__)
    _M: int = 80  # PCA-compressed input size
    _r_min: float = 0.3
    _spec_target: float = 0.2
    _perm_aug_rounds: int = 5

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        n_block: int = 8,
        overlap: int = 2,
        alpha: float = 0.5,
        gamma_schedule: Optional[List[float]] = None,
        delta_crz: float = float(np.pi / 12.0),
        use_ancilla: bool = True,
        seed: int = 11,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): total number of device qubits.
            depth (Optional[int], optional): number of layers L; if None, set to max(ceil(M/(2*Q_work)), 3).
            n_block (int, optional): block width n in features (prefer 8 or 16). Defaults to 8.
            overlap (int, optional): each feature appears in at least r blocks (r>=1). Defaults to 2.
            alpha (float, optional): small-angle prefactor for data-encoding rotations. Defaults to 0.5.
            gamma_schedule (Optional[List[float]], optional): per-layer ancilla RX angles; if None, use
                [pi/24, pi/12, pi/8] repeating, capped at pi/6. Defaults to None.
            delta_crz (float, optional): ancilla->work CRZ coupling angle in [0, pi/12]. Defaults to pi/12.
            use_ancilla (bool, optional): whether to use one ancilla wire (wire 0). Defaults to True.
            seed (int, optional): deterministic seed for selection/tie-breaks. Defaults to 11.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)

        # Hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.use_ancilla: bool = bool(use_ancilla)
        self.alpha: float = float(alpha)
        self.n_block: int = int(max(2, n_block))
        self.overlap: int = int(max(1, overlap))
        self.delta_crz: float = float(max(0.0, min(delta_crz, float(np.pi / 6.0))))
        self.seed: int = int(seed)

        # Wires: reserve wire 0 as ancilla if enabled
        if self.use_ancilla and self.n_qubits >= 2:
            self.ancilla_wire: int = 0
            self.work_wires: List[int] = list(range(1, self.n_qubits))
        else:
            self.ancilla_wire = -1
            self.work_wires = list(range(self.n_qubits))
        self.Q_work: int = len(self.work_wires)

        # Depth (L)
        if depth is None:
            if self.Q_work > 0:
                self.L: int = int(max(math.ceil(self._M / max(1, 2 * self.Q_work)), 3))
            else:
                self.L = 3
        else:
            self.L = int(max(1, depth))

        # Gamma schedule per layer (repeat if needed)
        if gamma_schedule is None:
            self.gamma_choices: List[float] = [float(np.pi / 24.0), float(np.pi / 12.0), float(np.pi / 8.0)]
        else:
            # sanitize and cap
            self.gamma_choices = [float(min(abs(g), float(np.pi / 6.0))) for g in gamma_schedule]
            if len(self.gamma_choices) == 0:
                self.gamma_choices = [float(np.pi / 24.0), float(np.pi / 12.0), float(np.pi / 8.0)]

        # Blocks
        self.B: int = int(math.ceil(self._M / float(self.n_block)))
        self.block_indices: List[np.ndarray] = self._build_blocks()

        # Build projection rows and schedules
        self._prepare_design_and_schedule()

    # ------------------------ helpers: combinatorics & algebra ------------------------
    @staticmethod
    def _next_pow2(n: int) -> int:
        m = 1
        while m < n:
            m <<= 1
        return m

    @staticmethod
    def _hadamard_matrix(n: int) -> np.ndarray:
        if n < 1 or (n & (n - 1)) != 0:
            raise ValueError("Hadamard size must be a power of 2")
        H = np.array([[1.0]])
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _build_blocks(self) -> List[np.ndarray]:
        # Ensure each feature appears in at least `overlap` blocks using deterministic circular shifts
        step = max(1, self.n_block - self.n_block // self.overlap)
        blocks: List[np.ndarray] = []
        for b in range(self.B):
            start = (b * step) % self._M
            idx = [(start + k) % self._M for k in range(self.n_block)]
            blocks.append(np.array(idx, dtype=int))
        return blocks

    def _build_candidate_pool(self, T_needed: int) -> np.ndarray:
        P_dim = max(T_needed, self._M, self.Q_work * max(1, self.L) * max(1, self.B))
        P_dim = self._next_pow2(P_dim)
        H = self._hadamard_matrix(P_dim)  # shape (P_dim, P_dim)
        base_rows = H[:, : self._M]
        base_rows = base_rows / np.linalg.norm(base_rows, axis=1, keepdims=True)
        rotations = [1, 3, 7]
        variants = [base_rows] + [np.roll(base_rows, shift=k, axis=1) for k in rotations]
        pool = np.concatenate(variants, axis=0)
        return pool

    def _greedy_select_rows(self, pool: np.ndarray, T: int) -> np.ndarray:
        P = pool.shape[0]
        start = (self.seed % P)
        order = list(range(P))
        if start != 0:
            order = order[start:] + order[:start]
        selected: List[int] = []
        S: List[np.ndarray] = []
        for idx in order:
            v = pool[idx]
            if len(S) == 0:
                selected.append(idx)
                S.append(v)
            else:
                overlaps = np.dot(np.stack(S, axis=0), v)
                score = float(np.sum(overlaps ** 2))
                if score <= 1e-6 or (len(S) < T and (len(S) % 2 == 0)):
                    selected.append(idx)
                    S.append(v)
            if len(S) >= T:
                break
        if len(S) < T:
            remaining = [i for i in range(P) if i not in selected]
            while len(S) < T and remaining:
                best_i = None
                best_score = float("inf")
                for i in remaining:
                    v = pool[i]
                    overlaps = np.dot(np.stack(S, axis=0), v)
                    score = float(np.sum(overlaps ** 2))
                    if score < best_score:
                        best_score = score
                        best_i = i
                selected.append(best_i)  # type: ignore
                S.append(pool[best_i])  # type: ignore
                remaining.remove(best_i)  # type: ignore
        out = np.array(S[:T])
        out = out / np.linalg.norm(out, axis=1, keepdims=True)
        return out

    def _effective_rank_fraction(self, A: np.ndarray) -> float:
        s = np.linalg.svd(A, compute_uv=False, hermitian=False)
        if s.size == 0:
            return 0.0
        smax = float(np.max(s))
        thr = 1e-6 * smax
        r = int(np.sum(s >= thr))
        return float(r) / float(A.shape[0])

    def _round_robin_matchings(self, n: int) -> List[List[Tuple[int, int]]]:
        if n <= 1:
            return [[]]
        # ensure even by adding dummy
        dummy = None
        if n % 2 == 1:
            dummy = n
            n_eff = n + 1
        else:
            n_eff = n
        fixed = n_eff - 1
        arr = list(range(n_eff - 1))
        rounds = n_eff - 1
        matchings: List[List[Tuple[int, int]]] = []
        for _ in range(rounds):
            pairs: List[Tuple[int, int]] = []
            half = n_eff // 2
            for i in range(half - 1):
                a, b = arr[i], arr[-(i + 1)]
                if dummy is not None and (a == dummy or b == dummy):
                    continue
                if a < n and b < n:
                    pairs.append((min(a, b), max(a, b)))
            c = arr[half - 1]
            if dummy is None or (c != dummy and fixed != dummy):
                if c < n and fixed < n:
                    pairs.append((min(c, fixed), max(c, fixed)))
            # rotate arr: move last to position 1
            last = arr.pop()
            arr.insert(1, last)
            matchings.append(sorted(list(set(pairs))))
        return matchings

    @staticmethod
    def _coprimes_small(n: int) -> List[int]:
        def _gcd(a: int, b: int) -> int:
            while b:
                a, b = b, a % b
            return a
        out: List[int] = []
        a = 2
        while len(out) < 8 and a < 32:
            if _gcd(a, n) == 1:
                out.append(a)
            a += 1
        return out if out else [1]

    def _permute_matching(self, pairs: List[Tuple[int, int]], a: int, n: int) -> List[Tuple[int, int]]:
        pi = lambda i: (a * i) % n
        mapped = [(min(pi(i), pi(j)), max(pi(i), pi(j))) for (i, j) in pairs]
        return sorted(list(set(mapped)))

    def _build_entangler_schedule(self) -> List[List[Tuple[int, int]]]:
        n = self.Q_work
        if n <= 1:
            return [[] for _ in range(self.L)]
        base = self._round_robin_matchings(n)
        cop = self._coprimes_small(n)
        a1 = cop[0] if len(cop) > 0 else 1
        a2 = cop[1] if len(cop) > 1 else a1
        cycle = [a1, a2, a1]
        per_layer: List[List[Tuple[int, int]]] = []
        for l in range(self.L):
            mk = base[l % len(base)]
            a = cycle[l % len(cycle)]
            per_layer.append(self._permute_matching(mk, a=a, n=n))
        # spectral augmentation
        per_layer = self._spectral_augment(per_layer, n)
        return per_layer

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
        w = np.linalg.eigvalsh(Abar)
        w = np.sort(np.abs(w))[::-1]
        if w[0] <= 1e-12:
            return 1.0
        return float(w[1] / w[0]) if len(w) > 1 else 0.0

    def _spectral_augment(self, per_layer_edges: List[List[Tuple[int, int]]], n: int) -> List[List[Tuple[int, int]]]:
        r = self._spectral_ratio(per_layer_edges, n)
        if r <= self._spec_target or n <= 1:
            return per_layer_edges
        cop = self._coprimes_small(n)
        aug_seq = cop[: min(5, len(cop))]
        attempt = 0
        while r > self._spec_target and attempt < self._perm_aug_rounds and aug_seq:
            new_edges: List[List[Tuple[int, int]]] = []
            for l, pairs in enumerate(per_layer_edges):
                a = aug_seq[(l + attempt) % len(aug_seq)]
                new_edges.append(self._permute_matching(pairs, a=a, n=n))
            per_layer_edges = new_edges
            r = self._spectral_ratio(per_layer_edges, n)
            attempt += 1
        return per_layer_edges

    def _prepare_design_and_schedule(self) -> None:
        # rows needed: per (layer, block, work qubit) we need z1,x1,z2,x2; plus two ancilla rows per (layer, block)
        N_work_rows = 4 * max(1, self.Q_work) * self.L * self.B
        N_anc_rows = (2 * self.L * self.B) if self.use_ancilla else 0
        rows_needed = max(1, N_work_rows + N_anc_rows)

        pool = self._build_candidate_pool(T_needed=rows_needed)
        rows = self._greedy_select_rows(pool=pool, T=rows_needed)

        r_frac = self._effective_rank_fraction(rows)
        if r_frac < self._r_min:
            # deterministic remediation: enrich pool with extra rotations and reselection
            variants = [pool] + [np.roll(pool, shift=k, axis=1) for k in [2, 5, 9]]
            big_pool = np.concatenate(variants, axis=0)
            rows = self._greedy_select_rows(pool=big_pool, T=rows_needed)
            r_frac = self._effective_rank_fraction(rows)
            if r_frac < self._r_min:
                self.alpha *= 0.5
        self.row_vectors: np.ndarray = rows  # shape (rows_needed, M), rows are unit-norm

        # index maps into row_vectors
        self.idx_z1 = np.zeros((self.L, self.B, max(1, self.Q_work)), dtype=int)
        self.idx_x1 = np.zeros_like(self.idx_z1)
        self.idx_z2 = np.zeros_like(self.idx_z1)
        self.idx_x2 = np.zeros_like(self.idx_z1)
        self.idx_anc_a = np.zeros((self.L, self.B), dtype=int)
        self.idx_anc_b = np.zeros((self.L, self.B), dtype=int)

        t = 0
        for l in range(self.L):
            for b in range(self.B):
                for qi in range(max(1, self.Q_work)):
                    self.idx_z1[l, b, qi] = t; t += 1
                    self.idx_x1[l, b, qi] = t; t += 1
                    self.idx_z2[l, b, qi] = t; t += 1
                    self.idx_x2[l, b, qi] = t; t += 1
                if self.use_ancilla:
                    self.idx_anc_a[l, b] = t; t += 1
                    self.idx_anc_b[l, b] = t; t += 1

        # entangler schedule per layer on work qubits
        self.entangler_edges: List[List[Tuple[int, int]]] = self._build_entangler_schedule()

    # -------------------------- angles from projections --------------------------
    def _angle_from_block(self, row: np.ndarray, x_t: np.ndarray, idx_block: np.ndarray) -> float:
        # use only block indices, normalized by sqrt(block size)
        if idx_block.size == 0:
            return 0.0
        contrib = float(np.dot(row[idx_block], x_t[idx_block]))
        return self.alpha * (contrib / math.sqrt(float(idx_block.size)))

    # ------------------------------- circuit -------------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # sanitize input
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._M:
            if x.shape[0] > self._M:
                x = x[: self._M]
            else:
                # pad with 0.5 so that centered value is 0 on padded dims
                pad = self._M - x.shape[0]
                x = np.pad(x, (0, pad), mode="constant", constant_values=0.5)
        x_t = x - 0.5

        # prepare initial equal superposition on work qubits
        for w in self.work_wires:
            qml.Hadamard(wires=w)
        if self.use_ancilla:
            A = self.ancilla_wire
        else:
            A = None  # type: ignore

        # layered, block-factorized encoding
        for l in range(self.L):
            gamma_l = self.gamma_choices[l % len(self.gamma_choices)]
            gamma_l = float(min(abs(gamma_l), float(np.pi / 6.0)))

            for b in range(self.B):
                idx_b = self.block_indices[b]
                # Micro-head 1: ALTZX by block parity
                alt = (b % 2 == 0)
                for qi, w in enumerate(self.work_wires):
                    z1 = self._angle_from_block(self.row_vectors[self.idx_z1[l, b, qi]], x_t, idx_b)
                    x1 = self._angle_from_block(self.row_vectors[self.idx_x1[l, b, qi]], x_t, idx_b)
                    z2 = self._angle_from_block(self.row_vectors[self.idx_z2[l, b, qi]], x_t, idx_b)
                    x2 = self._angle_from_block(self.row_vectors[self.idx_x2[l, b, qi]], x_t, idx_b)
                    if alt:
                        qml.RX(phi=x1, wires=w)
                        qml.RZ(phi=z1, wires=w)
                        qml.RX(phi=x2, wires=w)
                    else:
                        qml.RZ(phi=z1, wires=w)
                        qml.RX(phi=x1, wires=w)
                        qml.RZ(phi=z2, wires=w)

                # work-work entanglers for this layer
                for (i, j) in self.entangler_edges[l]:
                    wi = self.work_wires[i]
                    wj = self.work_wires[j]
                    qml.CZ(wires=[wi, wj])

                # Ancilla mixer (per block) and ancilla->work CRZ couplings
                if self.use_ancilla:
                    a_ang = self._angle_from_block(self.row_vectors[self.idx_anc_a[l, b]], x_t, idx_b)
                    b_ang = self._angle_from_block(self.row_vectors[self.idx_anc_b[l, b]], x_t, idx_b)
                    qml.RZ(phi=a_ang, wires=A)
                    qml.RX(phi=gamma_l, wires=A)
                    qml.RZ(phi=b_ang, wires=A)
                    if self.delta_crz > 0.0:
                        for w in self.work_wires:
                            qml.CRZ(phi=self.delta_crz, wires=[A, w])

                # Micro-head 2: complementary order to enhance non-commutation
                for qi, w in enumerate(self.work_wires):
                    z1 = self._angle_from_block(self.row_vectors[self.idx_z1[l, b, qi]], x_t, idx_b)
                    x1 = self._angle_from_block(self.row_vectors[self.idx_x1[l, b, qi]], x_t, idx_b)
                    z2 = self._angle_from_block(self.row_vectors[self.idx_z2[l, b, qi]], x_t, idx_b)
                    x2 = self._angle_from_block(self.row_vectors[self.idx_x2[l, b, qi]], x_t, idx_b)
                    if alt:
                        qml.RZ(phi=z1, wires=w)
                        qml.RX(phi=x1, wires=w)
                        qml.RZ(phi=z2, wires=w)
                    else:
                        qml.RX(phi=x1, wires=w)
                        qml.RZ(phi=z1, wires=w)
                        qml.RX(phi=x2, wires=w)

        # no measurements (handled by downstream components)