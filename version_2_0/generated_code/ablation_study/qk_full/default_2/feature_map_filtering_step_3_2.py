import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import math
import pennylane as qml


class WHSQFMFeatureMap(BaseFeatureMap):
    """WHS-QFM: Walsh-Hadamard Superposed Multi-Scale Feature Map

    Coherent superposition over Walsh heads via ancilla-controlled encoders.
    Each head uses micro-blocks Rx–Rz–Rx with angles as sparse, normalized linear
    forms taken from distinct Walsh rows, plus phased dyadic entanglement.

    Args:
        n_qubits (int): total number of qubits available.
        m_ancilla (Optional[int], default=None): number of ancillas controlling heads.
            If None, selected adaptively (2 if n_qubits>=6, else 1 if n_qubits>=3, else 0),
            and always clipped to [0, n_qubits-1]. Heads K = 2**m_ancilla.
        fanin (int, default=5): number of features per sparse subset (>=1).
        reps (int, default=1): repetition multiplier of base coverage layers.
            Total layers per head = L_base * reps, with L_base = ceil(80 / (2Q)).
        amplitude_scale (float, default=1.0): global multiplicative factor for all angles.
        seed (Optional[int], default=23): RNG seed for deterministic construction.

    Notes:
        - Input x is expected to be shape (80,), values in [0,1]. If size <80, zero-padded; if >80, truncated.
        - No measurements are performed; this only prepares the encoded state.
    """

    def __init__(
        self,
        n_qubits: int,
        m_ancilla: Optional[int] = None,
        fanin: int = 5,
        reps: int = 1,
        amplitude_scale: float = 1.0,
        seed: Optional[int] = 23,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.seed: int = int(23 if seed is None else seed)
        self.fanin: int = max(1, int(fanin))
        self.reps: int = max(1, int(reps))
        self.amplitude_scale: float = float(amplitude_scale)

        # Ancilla/work split
        if m_ancilla is None:
            if n_qubits >= 6:
                m_guess = 2
            elif n_qubits >= 3:
                m_guess = 1
            else:
                m_guess = 0
        else:
            m_guess = int(m_ancilla)
        self.m_ancilla: int = int(np.clip(m_guess, 0, max(0, n_qubits - 1)))
        self.Q: int = max(1, n_qubits - self.m_ancilla)  # work qubits
        self.K: int = 1 << self.m_ancilla  # number of heads

        # Coverage-driven layer count (each layer provides 2*Q slots for Rz and Rx)
        self.L_base: int = int(math.ceil(80 / (2 * self.Q)))
        self.total_layers: int = self.L_base * self.reps

        # Walsh dimensions
        self.N: int = 1 << int(math.ceil(math.log2(80)))  # 128 for 80 features
        self._nbits: int = int(math.log2(self.N))

        # Angle scale sets per head (fixed, non-trainable)
        self._gamma_set: List[float] = [math.pi, math.pi / math.sqrt(2.0)]
        self._eta_set: List[float] = [math.pi / 2.0, 3.0 * math.pi / 5.0]
        self._eta2_set: List[float] = [3.0 * math.pi / 5.0, math.pi / 2.0]

        # RNG
        rng = np.random.default_rng(self.seed)

        # Per-head column Rademacher (D_k on the right) and row permutations Π_k
        self._rho_cols: List[np.ndarray] = [rng.choice([-1, 1], size=self.N, replace=True).astype(int) for _ in range(self.K)]
        self._perm_rows: List[np.ndarray] = [rng.permutation(self.N).astype(int) for _ in range(self.K)]

        # Per-head scales
        self.gamma_k: List[float] = [self.amplitude_scale * self._gamma_set[k % len(self._gamma_set)] for k in range(self.K)]
        self.eta_k: List[float] = [self.amplitude_scale * self._eta_set[(k + 1) % len(self._eta_set)] for k in range(self.K)]
        self.eta2_k: List[float] = [self.amplitude_scale * self._eta2_set[k % len(self._eta2_set)] for k in range(self.K)]

        # Precompute indices and subsets for all heads/layers/qubits
        self._precompute_structures(rng=rng)

    # ===================== Precomputation =====================
    def _precompute_structures(self, rng: np.random.Generator) -> None:
        # Containers
        K, L, Q = self.K, self.total_layers, self.Q
        self.rows_z: List[List[List[int]]] = [[[0 for _ in range(Q)] for _ in range(L)] for _ in range(K)]
        self.rows_x1: List[List[List[int]]] = [[[0 for _ in range(Q)] for _ in range(L)] for _ in range(K)]
        self.rows_x2: List[List[List[int]]] = [[[0 for _ in range(Q)] for _ in range(L)] for _ in range(K)]
        self.sub_z: List[List[List[np.ndarray]]] = [[[None for _ in range(Q)] for _ in range(L)] for _ in range(K)]
        self.sub_x1: List[List[List[np.ndarray]]] = [[[None for _ in range(Q)] for _ in range(L)] for _ in range(K)]
        self.sub_x2: List[List[List[np.ndarray]]] = [[[None for _ in range(Q)] for _ in range(L)] for _ in range(K)]

        # Feature coverage iterators for Rz and first Rx stream
        total_slots = K * L * Q
        rz_primary_iter = self._primary_feature_iterator(total_slots=total_slots, feature_count=80, offset=0)
        rx1_primary_iter = self._primary_feature_iterator(total_slots=total_slots, feature_count=80, offset=17)

        # Head-specific feature permutations for diversity in subset augmentation
        head_feat_perm: List[np.ndarray] = [rng.permutation(80).astype(int) for _ in range(K)]

        for k in range(K):
            perm = self._perm_rows[k]
            for ell in range(L):
                for q in range(Q):
                    base = (13 * q + 37 * ell + 71 * k) % self.N
                    # Distinct row choices per axis (post-permutation)
                    r0 = perm[(base + 0) % self.N]
                    r1 = perm[(base + 23) % self.N]
                    r2 = perm[(base + 59) % self.N]
                    # Avoid accidental equality
                    if r1 == r0:
                        r1 = perm[(base + 24) % self.N]
                    if r2 == r0 or r2 == r1:
                        r2 = perm[(base + 60) % self.N]
                    self.rows_z[k][ell][q] = int(r0)
                    self.rows_x1[k][ell][q] = int(r1)
                    self.rows_x2[k][ell][q] = int(r2)

                    # Subsets with guaranteed coverage on Rz and Rx1
                    rz_primary = next(rz_primary_iter)
                    rx1_primary = next(rx1_primary_iter)
                    self.sub_z[k][ell][q] = self._build_subset(primary=rz_primary, fanin=self.fanin, rng=rng, head_perm=head_feat_perm[k])
                    self.sub_x1[k][ell][q] = self._build_subset(primary=rx1_primary, fanin=self.fanin, rng=rng, head_perm=head_feat_perm[k], offset=ell + q)
                    # Second Rx subset: diversified but no extra coverage constraint needed
                    self.sub_x2[k][ell][q] = self._build_subset(primary=(rx1_primary + 29) % 80, fanin=self.fanin, rng=rng, head_perm=head_feat_perm[k], offset=2 * ell + q + 11)

    def _primary_feature_iterator(self, total_slots: int, feature_count: int, offset: int = 0):
        idx = offset % feature_count
        emitted = 0
        while emitted < total_slots:
            yield idx
            idx = (idx + 1) % feature_count
            emitted += 1

    def _build_subset(self, primary: int, fanin: int, rng: np.random.Generator, head_perm: np.ndarray, offset: int = 0) -> np.ndarray:
        if fanin <= 1:
            return np.array([int(primary)], dtype=int)
        # Use head-specific permutation window with offset for diversity
        pool = [int(x) for x in head_perm if int(x) != int(primary)]
        start = (7 * offset) % len(pool)
        # take a slice, if short, wrap-around
        extra_needed = fanin - 1
        if start + extra_needed <= len(pool):
            extra = pool[start : start + extra_needed]
        else:
            wrap = (start + extra_needed) - len(pool)
            extra = pool[start:] + pool[:wrap]
        indices = np.array([int(primary)] + [int(e) for e in extra], dtype=int)
        return indices

    # ===================== Walsh utilities =====================
    @staticmethod
    def _walsh_entry(i: int, j: int) -> int:
        # Sylvester Hadamard entry: (-1)^{<i,j>_2}
        # Use bit parity of bitwise AND
        return 1 if ((i & j).bit_count() % 2 == 0) else -1

    def _row_dot_subset(self, head: int, row_idx: int, subset: np.ndarray, x_vec: np.ndarray) -> float:
        rho_col = self._rho_cols[head]
        s = 0.0
        for j in subset:
            sign = self._walsh_entry(row_idx, int(j)) * int(rho_col[int(j)])
            s += float(sign) * float(x_vec[int(j)])
        return s

    # ===================== Entanglement schedule =====================
    def _dyadic_distance(self, k: int, ell: int) -> Optional[int]:
        Q = self.Q
        if Q < 2:
            return None
        # available distances are powers of two modulo Q (<= Q//2 distinct nontrivial)
        dists: List[int] = []
        d = 1
        while d < Q:
            dists.append(d)
            d *= 2
        if len(dists) == 0:
            return None
        idx = (ell + 2 * k) % len(dists)
        return dists[idx]

    # ===================== Circuit construction =====================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit implementing WHS-QFM.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare input vector of length 80
        x_vec = np.zeros(80, dtype=float)
        x_in = np.asarray(x, dtype=float).ravel()
        if x_in.size >= 80:
            x_vec[:] = x_in[:80]
        else:
            x_vec[: x_in.size] = x_in

        ancilla_wires = list(range(self.m_ancilla))
        work_wires = list(range(self.m_ancilla, self.m_ancilla + self.Q))

        # Initialize superpositions
        for w in ancilla_wires:
            qml.Hadamard(wires=w)
        for w in work_wires:
            qml.Hadamard(wires=w)

        # Define head-specific encoder
        def make_head_encoder(head_index: int):
            gamma = self.gamma_k[head_index]
            eta1 = self.eta_k[head_index]
            eta2 = self.eta2_k[head_index]

            def encoder_fn():
                for ell in range(self.total_layers):
                    # Dyadic entanglement with head/layer phase
                    d = self._dyadic_distance(k=head_index, ell=ell)
                    if d is not None:
                        for q in range(self.Q):
                            i = q
                            j = (q + d) % self.Q
                            if i < j:
                                qml.CZ(wires=[work_wires[i], work_wires[j]])
                    # Micro-block per qubit: Rx - Rz - Rx
                    for q in range(self.Q):
                        r_z = self.rows_z[head_index][ell][q]
                        r_x1 = self.rows_x1[head_index][ell][q]
                        r_x2 = self.rows_x2[head_index][ell][q]
                        sub_z = self.sub_z[head_index][ell][q]
                        sub_x1 = self.sub_x1[head_index][ell][q]
                        sub_x2 = self.sub_x2[head_index][ell][q]

                        val_x1 = self._row_dot_subset(head=head_index, row_idx=r_x1, subset=sub_x1, x_vec=x_vec) / float(len(sub_x1))
                        val_z = self._row_dot_subset(head=head_index, row_idx=r_z, subset=sub_z, x_vec=x_vec) / float(len(sub_z))
                        val_x2 = self._row_dot_subset(head=head_index, row_idx=r_x2, subset=sub_x2, x_vec=x_vec) / float(len(sub_x2))

                        qml.RX(phi=eta1 * val_x1, wires=work_wires[q])
                        qml.RZ(phi=gamma * val_z, wires=work_wires[q])
                        qml.RX(phi=eta2 * val_x2, wires=work_wires[q])

            return encoder_fn

        # Apply encoders in superposition via ancilla controls
        if self.m_ancilla == 0:
            make_head_encoder(0)()
        else:
            for k in range(self.K):
                ctrl_bits = [(k >> b) & 1 for b in range(self.m_ancilla)]
                controlled_encoder = qml.ctrl(op=make_head_encoder(k), control=ancilla_wires, control_values=[bool(b) for b in ctrl_bits])
                controlled_encoder()
