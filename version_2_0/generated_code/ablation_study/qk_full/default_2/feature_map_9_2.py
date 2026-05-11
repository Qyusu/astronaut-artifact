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
        use_entanglers: bool = True,
        eta_even: float = math.pi / 3,
        eta_odd: float = math.pi / 4,
        gamma_even: float = math.pi / 3,
        gamma_odd: float = math.pi / 4,
    ) -> None:
        """Initialize the Seed feature map class.

        Args:
            n_qubits (int): number of qubits
            use_entanglers (bool, optional): apply CZ ring per layer. Defaults to True.
            eta_even (float, optional): RX strength on even layers. Defaults to pi/3.
            eta_odd (float, optional): RX strength on odd layers. Defaults to pi/4.
            gamma_even (float, optional): RZ strength on even layers. Defaults to pi/3.
            gamma_odd (float, optional): RZ strength on odd layers. Defaults to pi/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.use_entanglers: bool = use_entanglers

        # wire layout: Q work + 1 ancilla
        self.Q: int = max(1, n_qubits - 1)
        self.work_wires: List[int] = list(range(self.Q))
        self.anc_wire: int = n_qubits - 1

        # data dimensionality
        self.D: int = 80

        # layers per design: L = ceil(D / (2Q))
        self.L: int = max(1, int(math.ceil(self.D / (2 * self.Q))))

        # rotation strengths per layer (alternating schedule)
        self.eta_list: List[float] = [eta_even if (l % 2 == 0) else eta_odd for l in range(self.L)]
        self.gamma_list: List[float] = [gamma_even if (l % 2 == 0) else gamma_odd for l in range(self.L)]

        # ancilla base deltas (deterministic cycle)
        _delta_cycle = [math.pi / 16, math.pi / 12, math.pi / 10, math.pi / 8, 0.0]
        self.delta_list: List[float] = [_delta_cycle[l % len(_delta_cycle)] for l in range(self.L)]

        # deterministic constants and seeds
        self._rng_seed: int = 42
        self._tau_sparse: float = 1e-2
        self._singleton_overlap_thresh = {"p50": 0.15, "p75": 0.30, "pmax": 0.60}

        # build orthonormal bank Qdict (80 rows, orthonormal) with deterministic fallbacks
        self.Qdict: np.ndarray = self._build_qdict_with_fallback()

        # precompute slot specs (three per microblock: x1, z, x2) using pairing cost incl. singleton priorities
        self.slot_specs: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = self._assign_slots()

        # entangler pairs per layer (CZ ring)
        self.entangler_pairs: List[List[Tuple[int, int]]] = self._build_entangler_pairs()

        # choose ancilla projection vectors w_l from least-used rows of Qdict
        self.w_vectors: List[np.ndarray] = self._choose_ancilla_vectors()

        # deterministic s* selection by pilot; fallback to s=0 if gain <5%
        self.s_star: float = self._select_s_star()

    # ---------------------------- Dictionary construction ----------------------------
    def _hadamard(self, m: int) -> np.ndarray:
        H = np.array([[1.0]])
        size = 1
        while size < m:
            H = np.block([[H, H], [H, -H]])
            size *= 2
        return H

    def _dct_matrix(self, n: int) -> np.ndarray:
        j = np.arange(n, dtype=float)
        M = np.zeros((n, n), dtype=float)
        for k in range(n):
            v = np.cos(math.pi / n * (j + 0.5) * float(k))
            if k == 0:
                v = v / math.sqrt(n)
            else:
                v = v * math.sqrt(2.0 / n)
            M[:, k] = v
        return M  # orthonormal columns and rows

    def _candidate_pool(self) -> np.ndarray:
        # DCT rows
        DCT = self._dct_matrix(self.D).T  # shape (80,80)
        # Walsh rows (from 128, take first 80x80 principal block)
        H = self._hadamard(128)
        W = H[: self.D, : self.D] / math.sqrt(128) * math.sqrt(128 / self.D)
        # Circulant rows from a deterministic seed vector
        rng = np.random.default_rng(self._rng_seed)
        base = rng.normal(0.0, 1.0, size=(self.D,))
        circ = []
        for k in range(self.D // 2):
            circ.append(np.roll(base, k))
        CIRC = np.stack(circ, axis=0)
        # Gaussian rows
        GAU = rng.normal(0.0, 1.0, size=(self.D, self.D))
        # stack
        D = np.concatenate([DCT, W, CIRC, GAU], axis=0)
        # row-normalize
        D = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)
        return D

    def _orthonormal_from_pool(self, D: np.ndarray) -> np.ndarray:
        # QR on D^T to get 80 orthonormal columns; rows are orthonormal as well
        Q, _ = np.linalg.qr(D.T, mode="reduced")  # Q: (80,80)
        return Q.T  # rows (80,80)

    def _block_qdict(self, block_size: int = 10) -> np.ndarray:
        # 8 blocks of size 10, each block uses DCT(10) rows embedded
        qrows: List[np.ndarray] = []
        B = self.D // block_size
        DCT10 = self._dct_matrix(block_size)
        for b in range(B):
            for r in range(block_size):
                v = np.zeros(self.D, dtype=float)
                v[b * block_size : (b + 1) * block_size] = DCT10[r, :]
                qrows.append(v)
        Qdict = np.stack(qrows, axis=0)
        # rows are orthonormal due to disjoint support and orthonormal rows per block
        return Qdict

    def _build_qdict_with_fallback(self) -> np.ndarray:
        D = self._candidate_pool()
        Qdict = self._orthonormal_from_pool(D)
        C = np.abs(Qdict)
        p50 = float(np.percentile(C, 50))
        p75 = float(np.percentile(C, 75))
        pmax = float(np.max(C))
        if not (p50 <= self._singleton_overlap_thresh["p50"] and p75 <= self._singleton_overlap_thresh["p75"] and pmax <= self._singleton_overlap_thresh["pmax"]):
            # sparsity-driven block fallback
            Qdict = self._block_qdict(block_size=10)
            # accept if median L0 <= 20
            L0 = (np.abs(Qdict) > self._tau_sparse).sum(axis=1)
            if float(np.median(L0)) > 20:
                # try smaller block size 8
                Qdict = self._block_qdict(block_size=8)
        return Qdict

    # ---------------------------- Slot assignment with singleton-aware cost ----------------------------
    def _singleton_indices(self) -> Tuple[List[int], List[int]]:
        # deterministic Latin-like schedules for RZ and RX
        seq_rz = list(range(self.D))
        s = 33  # gcd(33,80)=1
        seq_rx = [((j + s) % self.D) for j in seq_rz]
        return seq_rz, seq_rx

    def _assign_slots(self) -> List[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        # bank = rows of Qdict (80 vectors)
        bank = self.Qdict.copy()
        bank_size = bank.shape[0]
        total_slots = 3 * self.Q * self.L
        cap = int(math.ceil(total_slots / bank_size))
        usage = np.zeros(bank_size, dtype=int)

        # helper: priorities p_l and q_l for singletons at slot (l,q)
        seq_rz, seq_rx = self._singleton_indices()
        def priority_vec(idx: int) -> np.ndarray:
            v = np.zeros(self.D, dtype=float)
            v[idx] = 1.0
            return v

        # cost weights
        alpha = 1.0
        beta = 0.5
        gamma = 0.5

        # accumulate specs per layer
        slot_specs: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
        for l in range(self.L):
            layer_specs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for q_i in range(self.Q):
                # singleton indices for this slot
                idx_z = seq_rz[(l * self.Q + q_i) % self.D]
                idx_x = seq_rx[(l * self.Q + q_i) % self.D]
                p_l = priority_vec(idx_x)
                q_l = priority_vec(idx_z)

                chosen: List[int] = []
                # select v_x1
                best_j = None
                best_score = float("inf")
                for j in range(bank_size):
                    if usage[j] >= cap:
                        continue
                    v = bank[j]
                    score = beta * float(np.sum(p_l * np.abs(v))) + 0.01 * usage[j]
                    if score < best_score or (math.isclose(score, best_score) and (best_j is not None and j < best_j)):
                        best_score = score
                        best_j = j
                jx1 = int(best_j if best_j is not None else 0)
                chosen.append(jx1)

                # select u_z
                best_j = None
                best_score = float("inf")
                vx1 = bank[jx1]
                for j in range(bank_size):
                    if usage[j] >= cap or j in chosen:
                        continue
                    u = bank[j]
                    score = (
                        alpha * float(abs(np.dot(u, vx1)))
                        + gamma * float(np.sum(q_l * np.abs(u)))
                        + 0.01 * usage[j]
                    )
                    if score < best_score or (math.isclose(score, best_score) and (best_j is not None and j < best_j)):
                        best_score = score
                        best_j = j
                jz = int(best_j if best_j is not None else (0 if 0 not in chosen else 1))
                chosen.append(jz)

                # select v_x2
                best_j = None
                best_score = float("inf")
                vz = bank[jz]
                for j in range(bank_size):
                    if usage[j] >= cap or j in chosen:
                        continue
                    v2 = bank[j]
                    score = (
                        alpha * (abs(np.dot(v2, vx1)) + abs(np.dot(v2, vz)))
                        + beta * float(np.sum(p_l * np.abs(v2)))
                        + 0.01 * usage[j]
                    )
                    if score < best_score or (math.isclose(score, best_score) and (best_j is not None and j < best_j)):
                        best_score = score
                        best_j = j
                jx2 = int(best_j if best_j is not None else (0 if 0 not in chosen else 1 if 1 not in chosen else 2))

                # update usage
                usage[jx1] += 1
                usage[jz] += 1
                usage[jx2] += 1

                layer_specs.append((bank[jx1].copy(), bank[jz].copy(), bank[jx2].copy()))
            slot_specs.append(layer_specs)
        return slot_specs

    # ---------------------------- Entanglers ----------------------------
    def _build_entangler_pairs(self) -> List[List[Tuple[int, int]]]:
        pairs_per_layer: List[List[Tuple[int, int]]] = []
        if self.Q <= 1:
            return [[] for _ in range(self.L)]
        ring = [(i, (i + 1) % self.Q) for i in range(self.Q)]
        for _ in range(self.L):
            pairs = []
            for (i, j) in ring:
                wi, wj = self.work_wires[i], self.work_wires[j]
                pairs.append((min(wi, wj), max(wi, wj)))
            pairs_per_layer.append(sorted(set(pairs)))
        return pairs_per_layer

    # ---------------------------- Ancilla selection and s* pilot ----------------------------
    def _choose_ancilla_vectors(self) -> List[np.ndarray]:
        # pick rows with least usage in slot_specs
        usage = np.zeros(self.Qdict.shape[0], dtype=int)
        idx_map: Dict[bytes, int] = {}
        for r in range(self.Qdict.shape[0]):
            idx_map[self.Qdict[r].tobytes()] = r
        for l in range(self.L):
            for q in range(self.Q):
                vx, vz, vx2 = self.slot_specs[l][q]
                for v in (vx, vz, vx2):
                    ridx = idx_map.get(v.tobytes(), None)
                    if ridx is not None:
                        usage[ridx] += 1
        order = list(np.argsort(usage))
        ws: List[np.ndarray] = []
        for l in range(self.L):
            ws.append(self.Qdict[order[l % len(order)]].copy())
        return ws

    def _features_micro(self, X: np.ndarray) -> np.ndarray:
        # build micro-block feature matrix for a batch X (N x D)
        xt = X - 0.5
        feats = []
        for l in range(self.L):
            eta = self.eta_list[l]
            gam = self.gamma_list[l]
            for q in range(self.Q):
                vx, vz, vx2 = self.slot_specs[l][q]
                feats.append(eta * (xt @ vx))
                feats.append(gam * (xt @ vz))
                feats.append(eta * (xt @ vx2))
        return np.stack(feats, axis=1)  # N x (3QL)

    def _features_with_anc(self, X: np.ndarray, s: float) -> np.ndarray:
        F = self._features_micro(X)
        xt = X - 0.5
        anc_cols = []
        for l in range(self.L):
            w = self.w_vectors[l]
            denom = float(np.sum(np.abs(w)) + 1e-12)  # L1 per spec
            anc_cols.append(s * self.delta_list[l] * (xt @ (w / denom)))
        G = np.stack(anc_cols, axis=1)  # N x L
        return np.concatenate([F, G], axis=1)

    def _effective_rank(self, K: np.ndarray) -> float:
        w = np.linalg.eigvalsh((K + K.T) * 0.5)
        w = np.clip(w, 0.0, None)
        if float(np.sum(w)) <= 1e-20:
            return 0.0
        p = w / float(np.sum(w))
        H = float(-np.sum(p * (np.log(p + 1e-12))))
        return float(np.exp(H))

    def _select_s_star(self) -> float:
        rng = np.random.default_rng(self._rng_seed)
        Xp = rng.random((200, self.D), dtype=float)
        F0 = self._features_micro(Xp)
        K0 = F0 @ F0.T
        er0 = self._effective_rank(K0)
        s_grid = [0.5, 1.0, 1.5]
        chosen = 0.0
        for s in s_grid:
            F = self._features_with_anc(Xp, s)
            K = F @ F.T
            er = self._effective_rank(K)
            if er >= 1.05 * er0:
                chosen = s
                break
        return chosen

    # ---------------------------- Circuit ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # preprocess
        xt = x - 0.5

        # initialize |+> on work and ancilla
        for w in self.work_wires:
            qml.Hadamard(wires=w)
        qml.Hadamard(wires=self.anc_wire)

        # pass 1: L layers of micro-blocks + ring CZ
        for l in range(self.L):
            eta = self.eta_list[l]
            gam = self.gamma_list[l]
            for q_i, w in enumerate(self.work_wires):
                vx, vz, vx2 = self.slot_specs[l][q_i]
                th_x1 = float(eta * np.dot(vx, xt))
                th_z = float(gam * np.dot(vz, xt))
                th_x2 = float(eta * np.dot(vx2, xt))
                qml.RX(phi=th_x1, wires=w)
                qml.RZ(phi=th_z, wires=w)
                qml.RX(phi=th_x2, wires=w)
            if self.use_entanglers and self.Q > 1:
                for (i, j) in self.entangler_pairs[l]:
                    qml.CZ(wires=[i, j])

        # ancilla mixer stack with s*
        if self.s_star > 0.0:
            for l in range(self.L):
                w = self.w_vectors[l]
                denom = float(np.sum(np.abs(w)) + 1e-12)
                angle = float(self.s_star * self.delta_list[l] * np.dot(w / denom, xt))
                qml.Hadamard(wires=self.anc_wire)
                qml.RZ(phi=angle, wires=self.anc_wire)
                qml.Hadamard(wires=self.anc_wire)

        # pass 2: repeat micro-blocks + ring CZ
        for l in range(self.L):
            eta = self.eta_list[l]
            gam = self.gamma_list[l]
            for q_i, w in enumerate(self.work_wires):
                vx, vz, vx2 = self.slot_specs[l][q_i]
                th_x1 = float(eta * np.dot(vx, xt))
                th_z = float(gam * np.dot(vz, xt))
                th_x2 = float(eta * np.dot(vx2, xt))
                qml.RX(phi=th_x1, wires=w)
                qml.RZ(phi=th_z, wires=w)
                qml.RX(phi=th_x2, wires=w)
            if self.use_entanglers and self.Q > 1:
                for (i, j) in self.entangler_pairs[l]:
                    qml.CZ(wires=[i, j])
