import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, List, Optional, Tuple
import pennylane as qml


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map class.

    Args:
        BaseFeatureMap (_type_): base feature map class

    Example:
    """

    def __init__(
        self,
        n_qubits: int,
        k: Optional[int] = None,
        bank_size: int = 32,
        use_entanglers: bool = True,
    ) -> None:
        """Initialize the Seed feature map class.

        Args:
            n_qubits (int): number of qubits (uses Q = n_qubits - 1 work qubits and 1 ancilla)
            k (Optional[int], optional): support span in block units; if None, select deterministically via pilot. Defaults to None.
            bank_size (int, optional): number of candidate Walsh vectors per support used by the slot matcher. Defaults to 32.
            use_entanglers (bool, optional): whether to apply CZ ring entanglers with deterministic permutations. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.Q: int = max(1, n_qubits - 1)  # work qubits
        self.anc_wire: int = n_qubits - 1
        self.work_wires: List[int] = list(range(self.Q))
        self.use_entanglers: bool = use_entanglers

        # problem/data constants
        self.D: int = 80  # PCA-compressed input dimension
        self.block_size: int = 10
        self.num_blocks: int = self.D // self.block_size  # 8

        # layer count as in the design: L = ceil( D / (2Q) )
        self.L: int = max(1, int(math.ceil(self.D / (2 * self.Q))))

        # fixed deterministic constants (policy)
        self._rng_seed: int = 42
        self._pr_multiplier: float = 1.10
        self._cond_multiplier: float = 2.0
        self._fro_thresh: float = 0.02
        self._alpha_candidates: List[float] = [1.0, 2.0, 4.0]

        # rotation strength schedules (deterministic per layer)
        self.eta_list: List[float] = [ (math.pi / 4 if (l % 2 == 0) else math.pi / 3) for l in range(self.L) ]
        self.gamma_list: List[float] = [ (math.pi / 4 if (l % 2 == 0) else math.pi / 3) for l in range(self.L) ]

        # ancilla small scales (repeat deterministic pattern)
        _delta_cycle = [math.pi/16, math.pi/12, math.pi/10, math.pi/8, 0.0]
        self.delta_list: List[float] = [_delta_cycle[l % len(_delta_cycle)] for l in range(self.L)]

        # prepare candidate maps for k in {1,2}, then select deterministically
        self.bank_size: int = int(max(2, bank_size))
        cand_ks = [1, 2]
        self._candidate_slot_specs: Dict[int, List[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]] = {}
        self._candidate_supports: Dict[int, List[np.ndarray]] = {}

        for kk in cand_ks:
            supports = self._build_supports(kk)
            self._candidate_supports[kk] = supports
            self._candidate_slot_specs[kk] = self._build_slot_specs(supports)

        # deterministic automatic k selection if not provided
        if k is None:
            self.k: int = self._auto_select_k(cand_ks)
        else:
            self.k: int = 1 if k <= 1 else 2

        # finalize supports and slot specs
        self.supports: List[np.ndarray] = self._candidate_supports[self.k]
        # slot_specs: list over layers; each item is list over qubits; each entry stores tuple of three (idxs, w_x1), (idxs, w_z), (idxs, w_x2)
        self.slot_specs: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = self._candidate_slot_specs[self.k]

        # entangler permutations and edge pairs
        self.permutations: List[List[int]] = self._select_permutations()
        self.entangler_pairs: List[List[Tuple[int, int]]] = self._build_entangler_pairs(self.permutations)

        # default ancilla mixer directions (deterministic DCT); may be replaced by dense Walsh if pilot demands
        self.w_vectors: List[np.ndarray] = [self._dct_basis_vector(k=l % self.D, N=self.D) for l in range(self.L)]
        self.alpha: float = 1.0  # will be set by ancilla pilot
        # run deterministic ancilla amplification pilot (with possible dense Walsh fallback)
        self._pilot_ancilla_amplification()

    # ================================ helpers: classical preprocessing ================================
    def _next_pow2(self, n: int) -> int:
        p = 1
        while p < n:
            p <<= 1
        return p

    def _hadamard(self, m: int) -> np.ndarray:
        # Sylvester construction, m must be power of 2
        H = np.array([[1.0]])
        size = 1
        while size < m:
            H = np.block([[H, H], [H, -H]])
            size *= 2
        return H

    def _walsh_bank(self, support_len: int, bank_size: int) -> np.ndarray:
        # build Walsh bank by taking columns from H_M and truncating to first support_len rows
        M = max(2, self._next_pow2(max(support_len, bank_size)))
        H = self._hadamard(M)
        # Use first bank_size non-constant columns deterministically
        cols = []
        start_col = 1  # skip all-ones column to avoid trivial bias
        for c in range(start_col, min(start_col + bank_size, M)):
            v = H[:support_len, c].astype(float)
            # normalize to 1/sqrt(|S|) with entries in {±1}/sqrt(|S|)
            v = np.sign(v)
            v[v == 0] = 1.0
            v = v / math.sqrt(float(support_len))
            cols.append(v)
        # if bank smaller than requested (M too small), repeat deterministically
        while len(cols) < bank_size:
            cols.extend(cols[: max(0, bank_size - len(cols))])
        return np.stack(cols[:bank_size], axis=0)

    def _build_supports(self, k: int) -> List[np.ndarray]:
        # partition into 8 blocks of 10
        blocks = [np.arange(t * self.block_size, (t + 1) * self.block_size, dtype=int) for t in range(self.num_blocks)]
        if k <= 1:
            # 8 supports of size 10
            supports = blocks
            # deterministically order to map heads: H0: B0,B1,B4,B5, H1: B2,B3,B6,B7
            order = [0, 1, 4, 5, 2, 3, 6, 7]
            supports = [supports[i] for i in order]
        else:
            # 4 supports of size 20: S0=B0∪B4, S1=B1∪B5, S2=B2∪B6, S3=B3∪B7
            supports = [
                np.concatenate([blocks[0], blocks[4]]),
                np.concatenate([blocks[1], blocks[5]]),
                np.concatenate([blocks[2], blocks[6]]),
                np.concatenate([blocks[3], blocks[7]]),
            ]
        return supports

    def _build_slot_specs(
        self, supports: List[np.ndarray]
    ) -> List[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        # Build candidate banks for each support
        bank_per_support: List[np.ndarray] = [self._walsh_bank(len(S), self.bank_size) for S in supports]

        # assign two (k=2) or four (k=1) supports per "head" deterministically
        if len(supports) == 4:
            head0_support_ids = [0, 1]
            head1_support_ids = [2, 3]
        else:  # len=8
            head0_support_ids = [0, 1, 2, 3]  # B0,B1,B4,B5 reordered
            head1_support_ids = [4, 5, 6, 7]  # B2,B3,B6,B7 reordered

        # map qubits to heads: first half -> head0, second half -> head1
        split = self.Q // 2
        qubit_head = [0 if q < split else 1 for q in range(self.Q)]

        # per support usage counters for trivial slot matcher (load balancing)
        usage = {(sid, ax): np.zeros(self.bank_size, dtype=int) for sid in range(len(supports)) for ax in range(3)}

        slot_specs: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
        for l in range(self.L):
            layer_specs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for q in range(self.Q):
                head = qubit_head[q]
                if head == 0:
                    sup_cycle = head0_support_ids
                else:
                    sup_cycle = head1_support_ids

                # axis offsets to alternate supports across axes
                sup_id_x1 = sup_cycle[(l + 0) % len(sup_cycle)]
                sup_id_z = sup_cycle[(l + 1) % len(sup_cycle)]
                sup_id_x2 = sup_cycle[(l + 2) % len(sup_cycle)]

                # trivial matcher: choose least-used bank vector deterministically
                def pick_vec(sid: int, axis: int) -> int:
                    counts = usage[(sid, axis)]
                    j = int(np.argmin(counts))
                    usage[(sid, axis)][j] += 1
                    return j

                bx = pick_vec(sup_id_x1, 0)
                bz = pick_vec(sup_id_z, 1)
                bx2 = pick_vec(sup_id_x2, 2)

                # materialize full-length sparse vectors for fast dot at runtime
                def make_full_vec(sid: int, bidx: int) -> np.ndarray:
                    full = np.zeros(self.D, dtype=float)
                    S = supports[sid]
                    v = bank_per_support[sid][bidx]
                    full[S] = v  # already normalized by 1/sqrt(|S|)
                    return full

                vx_full = make_full_vec(sup_id_x1, bx)
                vz_full = make_full_vec(sup_id_z, bz)
                vx2_full = make_full_vec(sup_id_x2, bx2)

                layer_specs.append((vx_full, vz_full, vx2_full))
            slot_specs.append(layer_specs)
        return slot_specs

    def _gram_metrics(self, K: np.ndarray) -> Tuple[float, float]:
        # regularize
        eps = 1e-6 * float(np.mean(np.diag(K)) + 1e-12)
        Kreg = K + eps * np.eye(K.shape[0])
        w = np.linalg.eigvalsh(Kreg)
        tr = float(np.sum(w))
        pr = (tr * tr) / float(np.sum(w * w) + 1e-12)
        cond = float((np.max(w) + 1e-12) / (np.min(w) + 1e-12))
        return pr, cond

    def _features_micro(self, X: np.ndarray, slot_specs: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]) -> np.ndarray:
        # build feature vectors by concatenating [eta_l * <v_x1, xt>, gamma_l * <v_z, xt>, eta_l * <v_x2, xt>] over (l,q)
        N = X.shape[0]
        xt = (X - 0.5) / 2.0
        feats = []
        for l in range(self.L):
            eta = self.eta_list[l]
            gam = self.gamma_list[l]
            # shapes: Q x D
            for q in range(self.Q):
                vx, vz, vx2 = slot_specs[l][q]
                fx = xt @ vx
                fz = xt @ vz
                fx2 = xt @ vx2
                # ensure column vectors for concatenation along axis=1
                feats.append((eta * fx)[:, None])
                feats.append((gam * fz)[:, None])
                feats.append((eta * fx2)[:, None])
        return np.concatenate(feats, axis=1)  # N x (3*Q*L)

    def _auto_select_k(self, cand_ks: List[int]) -> int:
        # deterministic pilot set
        rng = np.random.default_rng(self._rng_seed)
        N = 256
        X = rng.random((N, self.D), dtype=float)

        k1 = 1
        k2 = 2
        F1 = self._features_micro(X, self._candidate_slot_specs[k1])
        F2 = self._features_micro(X, self._candidate_slot_specs[k2])
        K1 = F1 @ F1.T
        K2 = F2 @ F2.T
        pr1, c1 = self._gram_metrics(K1)
        pr2, c2 = self._gram_metrics(K2)

        # rule: choose k=2 iff PR2 >= 1.10*PR1 and cond2 <= 2.0*cond1
        choose2 = (pr2 >= self._pr_multiplier * pr1) and (c2 <= self._cond_multiplier * c1)
        return (2 if choose2 else 1)

    def _select_permutations(self) -> List[List[int]]:
        # candidate permutation set P: identity, bit-reversal, perfect-shuffle, rotations by r in 1..Q-1
        Q = self.Q
        if Q <= 1:
            return [list(range(Q)) for _ in range(self.L)]

        def identity() -> List[int]:
            return list(range(Q))

        def bitrev() -> List[int]:
            return list(reversed(range(Q)))

        def pshuffle() -> List[int]:
            evens = list(range(0, Q, 2))
            odds = list(range(1, Q, 2))
            return evens + odds

        def rot(r: int) -> List[int]:
            return [((i + r) % Q) for i in range(Q)]

        P: List[List[int]] = [identity(), bitrev(), pshuffle()] + [rot(r) for r in range(1, Q)]

        R = min(self.L, 6)
        # balance CZ usage across all unordered qubit pairs
        base_edges = [(i, (i + 1) % Q) for i in range(Q)]
        # map edges to canonical (min,max)
        def canon(e: Tuple[int, int]) -> Tuple[int, int]:
            a, b = e
            return (a, b) if a < b else (b, a)

        # include all unordered pairs to avoid missing keys after permutation
        all_edges = [(i, j) for i in range(Q) for j in range(i + 1, Q)]
        edge_idx: Dict[Tuple[int, int], int] = {edge: idx for idx, edge in enumerate(all_edges)}
        counts = np.zeros(len(edge_idx), dtype=int)

        chosen: List[List[int]] = []
        for l in range(R):
            best_pi: Optional[List[int]] = None
            best_var: float = float("inf")
            for pi in P:
                temp = counts.copy()
                # apply ring with permutation pi
                for (i, j) in base_edges:
                    u = pi[i]
                    v = pi[j]
                    temp[edge_idx[canon((u, v))]] += 1
                var = float(np.var(temp))
                if var < best_var or (math.isclose(var, best_var) and (best_pi is not None and tuple(pi) < tuple(best_pi))):
                    best_var = var
                    best_pi = pi
            chosen.append(list(best_pi))  # type: ignore[arg-type]
            # update counts
            for (i, j) in base_edges:
                u = best_pi[i]  # type: ignore[index]
                v = best_pi[j]
                counts[edge_idx[canon((u, v))]] += 1
        # remaining layers use identity
        while len(chosen) < self.L:
            chosen.append(list(range(Q)))
        return chosen

    def _build_entangler_pairs(self, perms: List[List[int]]) -> List[List[Tuple[int, int]]]:
        pairs_per_layer: List[List[Tuple[int, int]]] = []
        Q = self.Q
        if Q <= 1:
            return [[] for _ in range(self.L)]
        base_ring = [(i, (i + 1) % Q) for i in range(Q)]
        for l in range(self.L):
            pi = perms[l]
            pairs: List[Tuple[int, int]] = []
            for (i, j) in base_ring:
                wi = self.work_wires[pi[i]]
                wj = self.work_wires[pi[j]]
                if wi != wj:
                    pairs.append((min(wi, wj), max(wi, wj)))
            # deduplicate to avoid double CZs
            uniq = sorted(set(pairs))
            pairs_per_layer.append(uniq)
        return pairs_per_layer

    def _dct_basis_vector(self, k: int, N: int) -> np.ndarray:
        # DCT-II basis (orthogonal, up to scaling). Normalize to unit L2.
        j = np.arange(N, dtype=float)
        v = np.cos(math.pi / N * (j + 0.5) * float(k))
        # make nontrivial and deterministic: if k==0, flip sign on second half
        if k == 0:
            v[N // 2 :] *= -1.0
        v = v / (np.linalg.norm(v) + 1e-12)
        return v

    def _walsh_full_vector(self, col: int, N: int) -> np.ndarray:
        M = self._next_pow2(N)
        H = self._hadamard(M)
        c = 1 + (col % (M - 1))  # skip all-ones
        v = H[:N, c].astype(float)
        v = np.sign(v)
        v[v == 0] = 1.0
        v = v / (np.linalg.norm(v) + 1e-12)
        return v

    def _pilot_ancilla_amplification(self) -> None:
        rng = np.random.default_rng(self._rng_seed)
        N = 200
        X = rng.random((N, self.D), dtype=float)
        # base micro features
        F_base = self._features_micro(X, self.slot_specs)
        K_base = F_base @ F_base.T

        # helper to compute K_total including ancilla features for a given alpha and w_vectors
        def K_with_anc(alpha: float, wlist: List[np.ndarray]) -> np.ndarray:
            xt = (X - 0.5) / 2.0
            anc_feats = []
            for l in range(self.L):
                w = wlist[l]
                proj = xt @ (w / (np.linalg.norm(w) + 1e-12))
                anc_angle = alpha * self.delta_list[l] * proj
                anc_feats.append(anc_angle)
            G = np.stack(anc_feats, axis=1)  # N x L
            F_tot = np.concatenate([F_base, G], axis=1)
            return F_tot @ F_tot.T

        def fro_diff(Ka: np.ndarray, Kb: np.ndarray) -> float:
            num = np.linalg.norm(Ka - Kb)
            den = np.linalg.norm(Kb) + 1e-12
            return float(num / den)

        # try default DCT w_vectors with alpha candidates
        best_alpha = self._alpha_candidates[0]
        best_fd = -1.0
        accepted = False
        for a in self._alpha_candidates:
            Ka = K_with_anc(a, self.w_vectors)
            fd = fro_diff(Ka, K_base)
            if fd >= self._fro_thresh:
                self.alpha = a
                accepted = True
                break
            if fd > best_fd:
                best_fd = fd
                best_alpha = a
        if not accepted:
            # fallback: dense Walsh columns for w_vectors
            walsh_ws = [self._walsh_full_vector(col=1 + l, N=self.D) for l in range(self.L)]
            Ka = K_with_anc(1.0, walsh_ws)
            fd = fro_diff(Ka, K_base)
            if fd >= self._fro_thresh:
                self.w_vectors = walsh_ws
                self.alpha = 1.0
            else:
                # keep DCT but pick alpha with maximal FroDiff deterministically
                self.alpha = best_alpha
                # leave self.w_vectors as is

    # ================================ circuit ================================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # classical preprocessing
        xt = (x - 0.5) / 2.0

        # initial layer: put work qubits into superposition; ancilla to |+>
        for w in self.work_wires:
            qml.Hadamard(wires=w)
        qml.Hadamard(wires=self.anc_wire)

        # pass 1: L micro-block layers with entanglers
        for l in range(self.L):
            eta = self.eta_list[l]
            gam = self.gamma_list[l]
            # single-qubit micro-blocks
            for q, w in enumerate(self.work_wires):
                vx, vz, vx2 = self.slot_specs[l][q]
                th_x1 = float(eta * np.dot(vx, xt))
                th_z = float(gam * np.dot(vz, xt))
                th_x2 = float(eta * np.dot(vx2, xt))
                qml.RX(phi=th_x1, wires=w)
                qml.RZ(phi=th_z, wires=w)
                qml.RX(phi=th_x2, wires=w)
            # entanglers
            if self.use_entanglers:
                for (i, j) in self.entangler_pairs[l]:
                    qml.CZ(wires=[i, j])

        # ancilla mixer stack M_A(x; alpha): for each layer do H-RZ-H with scaled projection
        for l in range(self.L):
            w = self.w_vectors[l]
            proj = float(np.dot(w / (np.linalg.norm(w) + 1e-12), xt))
            angle = float(self.alpha * self.delta_list[l] * proj)
            qml.Hadamard(wires=self.anc_wire)
            qml.RZ(phi=angle, wires=self.anc_wire)
            qml.Hadamard(wires=self.anc_wire)

        # pass 2: repeat same micro-block layers with entanglers (deterministic reuse)
        for l in range(self.L):
            eta = self.eta_list[l]
            gam = self.gamma_list[l]
            for q, w in enumerate(self.work_wires):
                vx, vz, vx2 = self.slot_specs[l][q]
                th_x1 = float(eta * np.dot(vx, xt))
                th_z = float(gam * np.dot(vz, xt))
                th_x2 = float(eta * np.dot(vx2, xt))
                qml.RX(phi=th_x1, wires=w)
                qml.RZ(phi=th_z, wires=w)
                qml.RX(phi=th_x2, wires=w)
            if self.use_entanglers:
                for (i, j) in self.entangler_pairs[l]:
                    qml.CZ(wires=[i, j])
