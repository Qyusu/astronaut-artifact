import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Dict, Optional
import math
import pennylane as qml


class OMHFDQFMFeatureMap(BaseFeatureMap):
    """OMH-FD-QFM: Orthogonal Multi-Head Random Sketch with Frequency Dithering.

    This feature map creates a coherent superposition over multiple heads using ancilla
    controls. Each head applies layer-wise sparse linear forms of the data to RX/RZ
    rotations with L1 normalization and frequency dithering. Layers interleave four
    data-independent entanglement patterns to expand n-body interactions.

    The construction adapts to any number of available qubits by partitioning into
    ancilla and work wires. For stability and device independence, all structures are
    fixed by the provided seed and do not depend on the data x beyond linear forms.

    Args:
        n_qubits (int): total number of qubits available on the device.
        m_ancilla (Optional[int], default=None): number of ancilla qubits to index heads.
            If None, it is set adaptively as:
                - 2 if n_qubits >= 6
                - 1 if 3 <= n_qubits < 6
                - 0 if n_qubits < 3
            and always clipped to [0, n_qubits-1]. Heads M = 2**m_ancilla.
        fanin (int, default=4): number of nonzeros per sparse row in the sketch
            (including the guaranteed primary feature). Typical range [3, 6].
        reps (int, default=2): repetition multiplier of the base layer count for
            extra depth. Total layers per head = L * reps, where
            L = ceil(80 / (2 * Q)) and Q = n_qubits - m_ancilla.
        amplitude_scale (float, default=1.0): global multiplicative scale applied to
            all rotation angles after normalization.
        seed (Optional[int], default=1337): RNG seed for reproducible, deterministic
            construction of sketches and schedules.

    Notes:
        - Input x is expected to have shape (80,) with entries in [0, 1]. Values outside
          this shape are truncated or zero-padded to length 80.
        - No measurements are performed here; this is a pure state preparation map.
    """

    def __init__(
        self,
        n_qubits: int,
        m_ancilla: Optional[int] = None,
        fanin: int = 4,
        reps: int = 2,
        amplitude_scale: float = 1.0,
        seed: Optional[int] = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.seed: int = int(1337 if seed is None else seed)
        self.fanin: int = max(1, int(fanin))
        self.reps: int = max(1, int(reps))
        self.amplitude_scale: float = float(amplitude_scale)

        # Determine ancilla/work partition
        if m_ancilla is None:
            if n_qubits >= 6:
                m_guess = 2
            elif n_qubits >= 3:
                m_guess = 1
            else:
                m_guess = 0
        else:
            m_guess = int(m_ancilla)
        # Ensure at least one work qubit
        self.m_ancilla: int = int(np.clip(m_guess, 0, max(0, n_qubits - 1)))
        self.Q: int = max(1, n_qubits - self.m_ancilla)
        self.M: int = 1 << self.m_ancilla  # number of heads

        # Base layers to guarantee coverage: each layer provides 2*Q slots (RZ and RX)
        self.L_base: int = int(math.ceil(80 / (2 * self.Q)))
        self.total_layers: int = self.L_base * self.reps

        # Precompute dithering scales (fixed, incommensurate set)
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self._scale_set: List[float] = [
            math.pi,
            math.pi / math.sqrt(2.0),
            math.pi / phi,
            3.0 * math.pi / 5.0,
        ]

        # Precompute per-head, per-layer scales for RX/RZ
        self.gamma_z: List[List[float]] = [
            [self.amplitude_scale * self._scale_set[(k + 2 * ell) % len(self._scale_set)] for ell in range(self.total_layers)]
            for k in range(self.M)
        ]
        self.eta_x: List[List[float]] = [
            [self.amplitude_scale * self._scale_set[(k + 2 * ell + 1) % len(self._scale_set)] for ell in range(self.total_layers)]
            for k in range(self.M)
        ]

        # Build sparse sketches with orthogonality control and guaranteed coverage
        rng = np.random.default_rng(self.seed)
        self._build_sketches_and_schedule(rng=rng)

    # =============== Sketch and schedule construction ===============
    def _build_sketches_and_schedule(self, rng: np.random.Generator) -> None:
        # Containers for sparse rows: each item is (indices: np.ndarray[int], signs: np.ndarray[int], l1norm: float)
        # Dimensions: [M][total_layers][Q]
        self.S_rows: List[List[List[Tuple[np.ndarray, np.ndarray, float]]]] = [
            [[None for _ in range(self.Q)] for _ in range(self.total_layers)] for _ in range(self.M)
        ]
        self.T_rows: List[List[List[Tuple[np.ndarray, np.ndarray, float]]]] = [
            [[None for _ in range(self.Q)] for _ in range(self.total_layers)] for _ in range(self.M)
        ]

        # Global pools to enforce low coherence across all heads and axes
        prev_rows: List[Dict[int, int]] = []  # list of dicts feature->sign
        mu_cap: int = 2  # low coherence threshold |<r_i, r_j>| <= mu_cap
        max_tries: int = 50

        # Guaranteed coverage via primary indices cycling for RZ and RX streams (global across heads)
        feature_count: int = 80
        rz_primary_iter = self._primary_feature_iterator(total_slots=self.M * self.total_layers * self.Q, feature_count=feature_count)
        rx_primary_iter = self._primary_feature_iterator(total_slots=self.M * self.total_layers * self.Q, feature_count=feature_count, offset=17)

        # Build rows
        for k in range(self.M):
            for ell in range(self.total_layers):
                for q in range(self.Q):
                    # RZ row with guaranteed primary
                    rz_primary = next(rz_primary_iter)
                    rz_row = self._sample_row_with_primary(
                        primary=rz_primary, fanin=self.fanin, prev_rows=prev_rows, mu_cap=mu_cap, max_tries=max_tries, rng=rng
                    )
                    self.S_rows[k][ell][q] = rz_row
                    prev_rows.append({idx: int(sign) for idx, sign in zip(rz_row[0], rz_row[1])})

                    # RX row with guaranteed primary
                    rx_primary = next(rx_primary_iter)
                    rx_row = self._sample_row_with_primary(
                        primary=rx_primary, fanin=self.fanin, prev_rows=prev_rows, mu_cap=mu_cap, max_tries=max_tries, rng=rng
                    )
                    self.T_rows[k][ell][q] = rx_row
                    prev_rows.append({idx: int(sign) for idx, sign in zip(rx_row[0], rx_row[1])})

    def _primary_feature_iterator(self, total_slots: int, feature_count: int, offset: int = 0):
        # Yields primary indices cycling through [0..feature_count-1] with a fixed offset
        idx = offset % feature_count
        emitted = 0
        while emitted < total_slots:
            yield idx
            idx = (idx + 1) % feature_count
            emitted += 1

    def _sample_row_with_primary(
        self,
        primary: int,
        fanin: int,
        prev_rows: List[Dict[int, int]],
        mu_cap: int,
        max_tries: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        # Build a sparse ±1 vector that includes `primary` and has at most mu_cap
        # inner product with any previous row. Rejection sampling with limited retries.
        feature_dim = 80
        best_choice = None
        best_inner = None

        for _ in range(max_tries):
            # choose fanin-1 other features (distinct and excluding primary)
            if fanin > 1:
                candidates = np.arange(feature_dim)
                candidates = candidates[candidates != primary]
                rng.shuffle(candidates)
                extra = candidates[: fanin - 1]
                indices = np.concatenate([[primary], extra])
            else:
                indices = np.array([primary], dtype=int)
            # random ±1 signs
            signs = rng.choice([-1, 1], size=indices.shape[0]).astype(int)
            row_dict = {int(i): int(s) for i, s in zip(indices, signs)}
            # compute worst-case inner product across prev_rows
            worst_ip = 0
            for prv in prev_rows:
                # overlap keys
                s = 0
                for j in row_dict.keys() & prv.keys():
                    s += row_dict[j] * prv[j]
                worst_ip = max(worst_ip, abs(s))
                if worst_ip > mu_cap:
                    break
            if best_inner is None or worst_ip < best_inner:
                best_inner = worst_ip
                best_choice = (indices.copy(), signs.copy())
            if worst_ip <= mu_cap:
                break

        assert best_choice is not None
        indices, signs = best_choice
        l1norm = float(max(1, indices.shape[0]))
        return indices.astype(int), signs.astype(int), l1norm

    # =============== Entanglement schedule utilities ===============
    def _edges_ring(self, Q: int) -> List[Tuple[int, int]]:
        if Q < 2:
            return []
        return [(i, (i + 1) % Q) for i in range(Q)]

    def _edges_distance(self, Q: int, d: int) -> List[Tuple[int, int]]:
        if Q < 2 or d % Q == 0:
            return []
        edges = []
        for i in range(Q):
            j = (i + d) % Q
            if i < j:
                edges.append((i, j))
        return edges

    def _edges_matching(self, Q: int, offset: int) -> List[Tuple[int, int]]:
        # 1-factorization for even Q, near-perfect for odd Q
        if Q < 2:
            return []
        if Q % 2 == 1:
            # pair neighbors with rotation by offset, last qubit idle
            order = list(range(Q))
            rot = offset % Q
            order = order[rot:] + order[:rot]
            edges = []
            for i in range(0, Q - 1, 2):
                a, b = order[i], order[i + 1]
                edges.append((min(a, b), max(a, b)))
            # unique pairs
            edges = list(dict.fromkeys(edges))
            return edges
        else:
            # round-robin tournament method
            n = Q
            rot = offset % (n - 1) if n > 2 else 0
            left = list(range(n // 2))
            right = list(range(n - 1, n // 2 - 1, -1))
            # rotate to get different perfect matching
            def rotate_once(lft, rgt):
                return [lft[0]] + [lft[-1]] + lft[1:-1], [rgt[1:]] + [[rgt[0]]]

            # perform rot rotations
            lft = left.copy()
            rgt = right.copy()
            for _ in range(rot):
                lft = [lft[0]] + [rgt[0]] + lft[1:-1]
                rgt = rgt[1:] + [lft[-1]]
            edges = []
            for a, b in zip(lft, rgt):
                edges.append((min(a, b), max(a, b)))
            edges = list(dict.fromkeys(edges))
            return edges

    def _coprime_chord(self, Q: int) -> int:
        if Q <= 3:
            return 1
        for d in [3, 5, 7, 9, 11]:
            if math.gcd(d, Q) == 1 and d % Q not in (0, 1, 2):
                return d
        # fallback
        for d in range(3, max(4, Q)):
            if math.gcd(d, Q) == 1:
                return d
        return 3

    def _entangler_edges(self, Q: int, pattern_id: int, offset: int) -> List[Tuple[int, int]]:
        pid = pattern_id % 4
        if pid == 0:
            return self._edges_ring(Q)
        elif pid == 1:
            return self._edges_distance(Q, d=2)
        elif pid == 2:
            return self._edges_matching(Q, offset=offset)
        else:
            d = self._coprime_chord(Q)
            return self._edges_distance(Q, d=d)

    # =============== Encoding routine ===============
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the OMH-FD-QFM feature map.
        The input data is decomposed into 80 PCA features, normalized to [0, 1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare data vector of length 80
        x_vec = np.zeros(80, dtype=float)
        x_in = np.asarray(x, dtype=float).ravel()
        if x_in.size >= 80:
            x_vec[:] = x_in[:80]
        else:
            x_vec[: x_in.size] = x_in

        ancilla_wires = list(range(self.m_ancilla))
        work_wires = list(range(self.m_ancilla, self.m_ancilla + self.Q))

        # Initial superpositions on ancillas and work qubits
        for w in ancilla_wires:
            qml.Hadamard(wires=w)
        for w in work_wires:
            qml.Hadamard(wires=w)

        # Define the per-head encoder as a quantum function to be controlled
        def make_head_encoder(head_index: int):
            def encoder_fn():
                # Apply total_layers of [entangler -> single-qubit RX/RZ] blocks
                for ell in range(self.total_layers):
                    # Entanglement schedule pattern interleaved and phased by head/layer
                    pattern_id = (head_index + ell) % 4
                    match_offset = (head_index + 2 * ell) % max(1, (self.Q - 1)) if self.Q > 1 else 0
                    edges = self._entangler_edges(self.Q, pattern_id=pattern_id, offset=match_offset)
                    for (i, j) in edges:
                        # Use a non-controlled two-qubit entangler to allow ancilla control via qml.ctrl
                        qml.IsingZZ(np.pi / 2, wires=[work_wires[i], work_wires[j]])
                    # Axis rotations using precomputed sketches and scales
                    for q in range(self.Q):
                        idx_z, sgn_z, norm_z = self.S_rows[head_index][ell][q]
                        idx_x, sgn_x, norm_x = self.T_rows[head_index][ell][q]
                        # angles (linear in x)
                        phi_z = self.gamma_z[head_index][ell] * float(np.dot(sgn_z, x_vec[idx_z]) / norm_z)
                        phi_x = self.eta_x[head_index][ell] * float(np.dot(sgn_x, x_vec[idx_x]) / norm_x)
                        # Apply rotations: RZ then RX
                        qml.RZ(phi=phi_z, wires=work_wires[q])
                        qml.RX(phi=phi_x, wires=work_wires[q])
            return encoder_fn

        # Apply controlled encoders for each head (superposition over ancilla basis states)
        if self.m_ancilla == 0:
            # Single head, no controls required
            make_head_encoder(0)()
        else:
            for k in range(self.M):
                ctrl_bits = [(k >> b) & 1 for b in range(self.m_ancilla)]
                controlled_encoder = qml.ctrl(make_head_encoder(k), control=ancilla_wires, control_values=ctrl_bits)
                controlled_encoder()
