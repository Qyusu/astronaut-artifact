import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional, Dict
import math
import pennylane as qml


class SARPQFMFeatureMap(BaseFeatureMap):
    """SARP-QFM: Symmetry-Augmented Random Projection Feature Map

    Multi-head feature map with ancilla-controlled heads representing fixed permutations
    of features. Each layer applies sparse, balanced ±1 random projections (with L1
    normalization) to generate linear angles for RZ and RX. Entanglement patterns per
    head cycle among ring, distance-2, and expander-like couplings with head-dependent
    layer offsets. All structures are deterministic given the seed and adapt to any
    number of qubits.

    Args:
        n_qubits (int): total number of qubits.
        m_ancilla (Optional[int], default=None): number of ancillas controlling heads.
            If None, chosen adaptively: 2 if n_qubits>=6, 1 if 3<=n_qubits<6, else 0.
            Always clipped to [0, n_qubits-1]. Heads |G| = 2**m_ancilla.
        fanin (int, default=5): nonzeros per sparse row (balanced ±1). Typical 3–6.
        reps (int, default=1): repetition factor of base coverage layers. Total layers
            per head = ceil(80/(2*Q)) * reps, where Q = n_qubits - m_ancilla.
        amplitude_scale (float, default=1.0): global factor on all angles.
        seed (Optional[int], default=2027): RNG seed for deterministic construction.

    Notes:
        - Input x is shape (80,) in [0,1]. Values are truncated/zero-padded to length 80.
        - No measurements are applied here; this prepares the encoded state only.
    """

    def __init__(
        self,
        n_qubits: int,
        m_ancilla: Optional[int] = None,
        fanin: int = 5,
        reps: int = 1,
        amplitude_scale: float = 1.0,
        seed: Optional[int] = 2027,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.seed: int = int(2027 if seed is None else seed)
        self.fanin: int = max(1, int(fanin))
        self.reps: int = max(1, int(reps))
        self.amplitude_scale: float = float(amplitude_scale)

        # Ancilla/work partition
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
        self.K: int = 1 << self.m_ancilla  # number of heads (permutations)

        # Coverage-driven layer count (each layer provides 2*Q slots for RZ and RX)
        self.L_base: int = int(math.ceil(80 / (2 * self.Q)))
        self.total_layers: int = self.L_base * self.reps

        # Fixed scales (head-partitioned) to widen spectral palette
        self._gamma_set: List[float] = [math.pi, math.pi / math.sqrt(2.0)]
        self._eta_set: List[float] = [math.pi / 2.0, 3.0 * math.pi / 5.0]
        self.gamma_k: List[float] = [self.amplitude_scale * self._gamma_set[k % len(self._gamma_set)] for k in range(self.K)]
        self.eta_k: List[float] = [self.amplitude_scale * self._eta_set[(k + 1) % len(self._eta_set)] for k in range(self.K)]

        # RNG for deterministic structures
        rng = np.random.default_rng(self.seed)

        # Precompute permutations for heads (on 80 features)
        self.perm_heads: List[np.ndarray] = [rng.permutation(80).astype(int) for _ in range(self.K)]

        # Build sparse rows (head-independent patterns), with low coherence and coverage
        self._build_sparse_rows_and_coverage(rng=rng)

        # Precompute expander base edges per head
        self.expander_edges: List[List[Tuple[int, int]]] = [self._build_expander_edges(Q=self.Q, head=k) for k in range(self.K)]

    # ===================== Sparse rows with coverage =====================
    def _build_sparse_rows_and_coverage(self, rng: np.random.Generator) -> None:
        L, Q = self.total_layers, self.Q
        # Containers: each entry is (indices: np.ndarray[int], signs: np.ndarray[int], l1: float)
        self.S_rows: List[List[Tuple[np.ndarray, np.ndarray, float]]] = [[None for _ in range(Q)] for _ in range(L)]
        self.T_rows: List[List[Tuple[np.ndarray, np.ndarray, float]]] = [[None for _ in range(Q)] for _ in range(L)]

        # Global coherence control across both axes
        prev_rows: List[Dict[int, int]] = []  # each as dict feature->sign
        mu_cap: int = 2  # cap absolute inner product
        max_tries: int = 60

        total_slots = L * Q
        rz_primary_iter = self._primary_feature_iterator(total_slots=total_slots, feature_count=80, offset=0)
        rx_primary_iter = self._primary_feature_iterator(total_slots=total_slots, feature_count=80, offset=19)

        for ell in range(L):
            for q in range(Q):
                rz_primary = next(rz_primary_iter)
                self.S_rows[ell][q] = self._sample_balanced_row(
                    primary=rz_primary,
                    fanin=self.fanin,
                    prev_rows=prev_rows,
                    mu_cap=mu_cap,
                    max_tries=max_tries,
                    rng=rng,
                )
                prev_rows.append({int(i): int(s) for i, s in zip(self.S_rows[ell][q][0], self.S_rows[ell][q][1])})

                rx_primary = next(rx_primary_iter)
                self.T_rows[ell][q] = self._sample_balanced_row(
                    primary=rx_primary,
                    fanin=self.fanin,
                    prev_rows=prev_rows,
                    mu_cap=mu_cap,
                    max_tries=max_tries,
                    rng=rng,
                )
                prev_rows.append({int(i): int(s) for i, s in zip(self.T_rows[ell][q][0], self.T_rows[ell][q][1])})

    def _primary_feature_iterator(self, total_slots: int, feature_count: int, offset: int = 0):
        idx = offset % feature_count
        emitted = 0
        while emitted < total_slots:
            yield idx
            idx = (idx + 1) % feature_count
            emitted += 1

    def _sample_balanced_row(
        self,
        primary: int,
        fanin: int,
        prev_rows: List[Dict[int, int]],
        mu_cap: int,
        max_tries: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        feature_dim = 80
        best_choice = None
        best_worst_ip = None

        # Helper to compute worst-case inner product with existing rows
        def worst_inner(indices: np.ndarray, signs: np.ndarray) -> int:
            row_dict = {int(i): int(s) for i, s in zip(indices, signs)}
            worst = 0
            for prv in prev_rows:
                s = 0
                # overlap keys
                for j in row_dict.keys() & prv.keys():
                    s += row_dict[j] * prv[j]
                a = abs(s)
                if a > worst:
                    worst = a
                    if worst > mu_cap:
                        break
            return worst

        for _ in range(max_tries):
            # Choose structure (indices)
            if fanin > 1:
                pool = np.arange(feature_dim)
                pool = pool[pool != int(primary)]
                rng.shuffle(pool)
                extra = pool[: fanin - 1]
                indices = np.concatenate([[int(primary)], extra.astype(int)])
            else:
                indices = np.array([int(primary)], dtype=int)

            # Build balanced signs
            F = int(indices.size)
            npos = (F + 1) // 2  # ensure balance (difference <=1)
            nneg = F - npos
            # Try several balanced assignments and pick with smallest worst IP
            local_best_signs = None
            local_best_ip = None
            for _t in range(12):
                choice = np.zeros(F, dtype=int)
                pos_positions = rng.choice(F, size=npos, replace=False)
                choice[pos_positions] = 1
                choice[choice == 0] = -1
                wip = worst_inner(indices, choice)
                if (local_best_ip is None) or (wip < local_best_ip):
                    local_best_ip = wip
                    local_best_signs = choice.copy()
                if wip <= mu_cap:
                    break

            worst_ip = local_best_ip if local_best_ip is not None else worst_inner(indices, np.ones(F, dtype=int))
            if (best_worst_ip is None) or (worst_ip < best_worst_ip):
                best_worst_ip = worst_ip
                best_choice = (indices.copy(), local_best_signs.copy() if local_best_signs is not None else np.ones(F, dtype=int))
            if worst_ip <= mu_cap:
                break

        # Finalize
        if best_choice is None:
            best_choice = (np.array([int(primary)], dtype=int), np.array([1], dtype=int))
        idxs, sgns = best_choice
        l1 = float(max(1, idxs.size))
        return idxs.astype(int), sgns.astype(int), l1

    # ===================== Entanglement patterns =====================
    def _edges_ring(self, Q: int) -> List[Tuple[int, int]]:
        if Q < 2:
            return []
        return [(i, (i + 1) % Q) for i in range(Q)]

    def _edges_distance(self, Q: int, d: int) -> List[Tuple[int, int]]:
        if Q < 2:
            return []
        edges = []
        for i in range(Q):
            j = (i + d) % Q
            if i < j:
                edges.append((i, j))
        return edges

    def _build_expander_edges(self, Q: int, head: int) -> List[Tuple[int, int]]:
        if Q < 2:
            return []
        # Degree-2 pseudorandom expander via affine maps with head-dependent params
        # Choose 'a' coprime with Q and 'b' != 0
        a_candidates = [3, 5, 7, 9, 11, 13]
        a = next((aa for aa in a_candidates if math.gcd(aa + head, Q) == 1), 3)
        b = (2 * head + 1) % Q or 1
        edges_set = set()
        for i in range(Q):
            j1 = (a * i + b) % Q
            j2 = (a * i + 2 * b) % Q
            if i != j1:
                e = (min(i, j1), max(i, j1))
                edges_set.add(e)
            if i != j2:
                e = (min(i, j2), max(i, j2))
                edges_set.add(e)
        return sorted(list(edges_set))

    # ===================== Circuit =====================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit implementing SARP-QFM.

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

        # Initialize superposition
        for w in ancilla_wires:
            qml.Hadamard(wires=w)
        for w in work_wires:
            qml.Hadamard(wires=w)

        # Head-specific encoder
        def make_head_encoder(head_index: int):
            perm = self.perm_heads[head_index]
            gamma = self.gamma_k[head_index]
            eta = self.eta_k[head_index]
            ring_edges = self._edges_ring(self.Q)
            base_expander = self.expander_edges[head_index]

            def encoder_fn():
                for ell in range(self.total_layers):
                    # Select entangler pattern with head-dependent phase
                    patt = (head_index + ell) % 3
                    if patt == 0:
                        edges = ring_edges
                    elif patt == 1:
                        edges = self._edges_distance(self.Q, d=2)
                    else:
                        # rotate expander node labels by offset for diversity
                        off = (head_index + 2 * ell) % max(1, self.Q)
                        edges = [((u + off) % self.Q, (v + off) % self.Q) for (u, v) in base_expander]
                    for (i, j) in edges:
                        if i != j:
                            qml.CZ(wires=[work_wires[i], work_wires[j]])

                    # Single-qubit encodings: RZ then RX (linear angles with L1 normalization)
                    for q in range(self.Q):
                        idx_z, sgn_z, l1_z = self.S_rows[ell][q]
                        idx_x, sgn_x, l1_x = self.T_rows[ell][q]
                        # Apply head permutation to feature indices
                        perm_idx_z = perm[idx_z]
                        perm_idx_x = perm[idx_x]
                        val_z = float(np.dot(sgn_z, x_vec[perm_idx_z]) / l1_z)
                        val_x = float(np.dot(sgn_x, x_vec[perm_idx_x]) / l1_x)
                        qml.RZ(phi=gamma * val_z, wires=work_wires[q])
                        qml.RX(phi=eta * val_x, wires=work_wires[q])

            return encoder_fn

        # Apply encoders in coherent superposition via ancilla controls
        if self.m_ancilla == 0:
            make_head_encoder(0)()
        else:
            for k in range(self.K):
                ctrl_bits = [(k >> b) & 1 for b in range(self.m_ancilla)]
                controlled_encoder = qml.ctrl(op=make_head_encoder(k), control=ancilla_wires, control_values=[bool(b) for b in ctrl_bits])
                controlled_encoder()
