import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Set, Dict, Optional
import pennylane as qml


class PairDecAIEEchoCZ2PH128(BaseFeatureMap):
    """PAIR-DEC AIE-Echo CZ2: Pair-Aware Decoupled Axis-Interleaved Echo with Degree-2 CZ and Paley-128.

    - Linear, non-trainable angles; sign-balanced sparse uploads using Paley-128 rows
    - Pair-aware Z anti-correlation aligned with degree-2 commuting entangler
    - Axis decoupling with rotating RX/RY masks across heads and layers
    - Echo ordering: Half A (RZ then RX/RY) -> CZs -> Half B (RX/RY then RZ)
    - Qubit-agnostic; uses all 80 PCA features; no measurements here
    """

    _INPUT_DIM: int = 80
    _PALEY_SIZE: int = 128

    def __init__(
        self,
        n_qubits: int,
        *,
        m: int = 6,  # sparse fan-in per slot (even)
        heads: int = 1,  # coherent heads (structural; default 1)
        num_layers: Optional[int] = None,  # if None, ceil(80/(2Q))
        gamma: float = math.pi,  # Z-scale per layer
        eta: float = math.pi / 2,  # X/Y-scale per layer
        shared_subset_size: Optional[int] = None,  # size s of pair-shared Z subset; if None, floor(m/3)
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.m: int = int(m if m > 0 and m % 2 == 0 else 6)
        self.heads: int = int(heads if heads >= 1 else 1)
        Q = max(1, self.n_qubits)
        self.num_layers: int = int(math.ceil(self._INPUT_DIM / (2 * Q))) if num_layers is None else int(max(1, num_layers))
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        # pair-shared subset size s with safeguard to keep capacity
        default_s = max(1, self.m // 3)
        # At degree <=2 per qubit, ensure 2*s <= m to leave room; adjust if needed
        self.shared_subset_size: int = int(min(default_s if shared_subset_size is None else shared_subset_size, self.m // 2))

        # Precompute Paley/Sylvester-Hadamard rows and remove DC column by skipping col 0
        self._F: np.ndarray = self._build_sylvester_hadamard(self._PALEY_SIZE)[:, 1 : 1 + self._INPUT_DIM]

        # Latin strides coprime with 80
        self._latin_strides: List[int] = [a for a in range(1, self._INPUT_DIM) if math.gcd(a, self._INPUT_DIM) == 1]
        self._row_step: int = 17  # coprime with 128

        # Base m-sequence mask (length 127), 1->RX, 0->RY
        self._mseq_bits: List[int] = self._msequence_127()

    def feature_map(self, x: np.ndarray) -> None:
        """Build the PAIR-DEC AIE-Echo CZ2 feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._INPUT_DIM:
            if x.shape[0] < self._INPUT_DIM:
                pad = np.zeros(self._INPUT_DIM - x.shape[0], dtype=float)
                x = np.concatenate([x, pad], axis=0)
            else:
                y = np.zeros(self._INPUT_DIM, dtype=float)
                for i, v in enumerate(x):
                    y[i % self._INPUT_DIM] += float(v)
                x = np.clip(y, 0.0, 1.0)

        Q = self.n_qubits
        L = self.num_layers
        H = self.heads  # default 1; heads>1 retained structurally but not using ancillas

        half_gamma = 0.5 * self.gamma
        half_eta = 0.5 * self.eta

        # Deterministic per-call ledgers
        row_ptr = 1
        stride_ptr = 0

        def next_row() -> int:
            nonlocal row_ptr
            r = row_ptr
            row_ptr = (row_ptr + self._row_step) % self._PALEY_SIZE
            if row_ptr == 0:
                row_ptr = 1
            return r

        def next_stride() -> int:
            nonlocal stride_ptr
            s = self._latin_strides[stride_ptr % len(self._latin_strides)]
            stride_ptr += 1
            return s

        base_axis_mask = [self._mseq_bits[i % len(self._mseq_bits)] for i in range(Q)]

        for l in range(L):
            pi = self._logical_permutation(Q=Q, layer=l)

            # Entangler pairs (aligned with pi)
            pairs = self._entangler_pairs(pi=pi, Q=Q, offset_ring=l % 2, offset_d2=(l + 1) % 2)

            for h in range(H):
                # Rotating axis mask across heads and layers
                axis_mask_hl = [base_axis_mask[(q + h + l) % len(base_axis_mask)] for q in range(Q)]

                # ---------------- Half A encoders ----------------
                # Rows/strides per qubit for Z and chi (independent)
                rows_Z_A: Dict[int, int] = {}
                rows_chi_A: Dict[int, int] = {}
                strides_Z_A: Dict[int, int] = {}
                strides_chi_A: Dict[int, int] = {}
                starts_Z_A: Dict[int, int] = {}
                starts_chi_A: Dict[int, int] = {}

                for q in range(Q):
                    wire = pi[q]
                    rows_Z_A[wire] = next_row()
                    rows_chi_A[wire] = next_row()
                    strides_Z_A[wire] = next_stride()
                    strides_chi_A[wire] = next_stride()
                    starts_Z_A[wire] = (q + h + 3 * l) % self._INPUT_DIM
                    starts_chi_A[wire] = (2 * q + h + l) % self._INPUT_DIM

                # Pair-aware Z selection for Half A
                plus_Z_A: Dict[int, Set[int]] = {w: set() for w in pi}
                minus_Z_A: Dict[int, Set[int]] = {w: set() for w in pi}
                used_Z_A: Dict[int, Set[int]] = {w: set() for w in pi}

                s_pair = self.shared_subset_size
                for (i, j) in pairs:
                    if s_pair <= 0:
                        continue
                    row_i = self._F[rows_Z_A[i]]
                    row_j = self._F[rows_Z_A[j]]
                    stride_ij = next_stride()
                    start_ij = (i + j + h + 5 * l) % self._INPUT_DIM
                    idx = start_ij % self._INPUT_DIM
                    picked = 0
                    steps = 0
                    while picked < s_pair and steps < 3 * self._INPUT_DIM:
                        if idx not in used_Z_A[i] and idx not in used_Z_A[j]:
                            sgn_i = int(row_i[idx])
                            sgn_j = int(row_j[idx])
                            if sgn_i * sgn_j < 0:
                                # Opposite signs enable anti-correlation
                                if sgn_i > 0:
                                    if len(plus_Z_A[i]) < self.m // 2 and len(minus_Z_A[j]) < self.m // 2:
                                        plus_Z_A[i].add(idx)
                                        minus_Z_A[j].add(idx)
                                        used_Z_A[i].add(idx)
                                        used_Z_A[j].add(idx)
                                        picked += 1
                                else:
                                    if len(minus_Z_A[i]) < self.m // 2 and len(plus_Z_A[j]) < self.m // 2:
                                        minus_Z_A[i].add(idx)
                                        plus_Z_A[j].add(idx)
                                        used_Z_A[i].add(idx)
                                        used_Z_A[j].add(idx)
                                        picked += 1
                        idx = (idx + stride_ij) % self._INPUT_DIM
                        steps += 1

                # Fill remaining Z capacity per qubit for Half A
                for w in pi:
                    need_plus = (self.m // 2) - len(plus_Z_A[w])
                    need_minus = (self.m // 2) - len(minus_Z_A[w])
                    add_plus, add_minus = self._fill_balanced_to_capacity(
                        F_row=self._F[rows_Z_A[w]],
                        need_plus=need_plus,
                        need_minus=need_minus,
                        stride=strides_Z_A[w],
                        start=starts_Z_A[w],
                        forbidden=used_Z_A[w],
                    )
                    plus_Z_A[w].update(add_plus)
                    minus_Z_A[w].update(add_minus)
                    used_Z_A[w].update(add_plus)
                    used_Z_A[w].update(add_minus)

                # Chi (RX/RY) selection for Half A (no pair coupling)
                plus_chi_A: Dict[int, Set[int]] = {}
                minus_chi_A: Dict[int, Set[int]] = {}
                used_chi_A: Dict[int, Set[int]] = {}
                for w in pi:
                    pset, nset = self._latin_balanced_indices(
                        F_row=self._F[rows_chi_A[w]],
                        m_half=self.m // 2,
                        stride=strides_chi_A[w],
                        start=starts_chi_A[w],
                        forbidden=set(),
                    )
                    plus_chi_A[w] = pset
                    minus_chi_A[w] = nset
                    used_chi_A[w] = set().union(pset).union(nset)

                # Apply Half A rotations
                for q in range(Q):
                    w = pi[q]
                    theta_A = half_gamma * self._balanced_dot(x=x, plus=plus_Z_A[w], minus=minus_Z_A[w]) / float(self.m)
                    phi_A = half_eta * self._balanced_dot(x=x, plus=plus_chi_A[w], minus=minus_chi_A[w]) / float(self.m)
                    qml.RZ(phi=theta_A, wires=w)
                    if axis_mask_hl[q] == 1:
                        qml.RX(phi=phi_A, wires=w)
                    else:
                        qml.RY(phi=phi_A, wires=w)

                # Entangler CZs (degree-2 commuting)
                if Q >= 2:
                    for (i, j) in pairs:
                        qml.CZ(wires=(i, j))

                # ---------------- Half B encoders ----------------
                rows_Z_B: Dict[int, int] = {}
                rows_chi_B: Dict[int, int] = {}
                strides_Z_B: Dict[int, int] = {}
                strides_chi_B: Dict[int, int] = {}
                starts_Z_B: Dict[int, int] = {}
                starts_chi_B: Dict[int, int] = {}

                for q in range(Q):
                    w = pi[q]
                    rows_Z_B[w] = next_row()
                    rows_chi_B[w] = next_row()
                    strides_Z_B[w] = next_stride()
                    strides_chi_B[w] = next_stride()
                    starts_Z_B[w] = (q + h + 7 * l) % self._INPUT_DIM
                    starts_chi_B[w] = (3 * q + 2 * h + l) % self._INPUT_DIM

                plus_Z_B: Dict[int, Set[int]] = {w: set() for w in pi}
                minus_Z_B: Dict[int, Set[int]] = {w: set() for w in pi}
                used_Z_B: Dict[int, Set[int]] = {w: set() for w in pi}

                for (i, j) in pairs:
                    if s_pair <= 0:
                        continue
                    row_i = self._F[rows_Z_B[i]]
                    row_j = self._F[rows_Z_B[j]]
                    stride_ij = next_stride()
                    start_ij = (2 * i + j + h + 11 * l) % self._INPUT_DIM
                    idx = start_ij % self._INPUT_DIM
                    picked = 0
                    steps = 0
                    while picked < s_pair and steps < 3 * self._INPUT_DIM:
                        if (
                            idx not in used_Z_B[i]
                            and idx not in used_Z_B[j]
                            and idx not in used_Z_A[i]
                            and idx not in used_Z_A[j]
                        ):
                            sgn_i = int(row_i[idx])
                            sgn_j = int(row_j[idx])
                            if sgn_i * sgn_j < 0:
                                if sgn_i > 0:
                                    if len(plus_Z_B[i]) < self.m // 2 and len(minus_Z_B[j]) < self.m // 2:
                                        plus_Z_B[i].add(idx)
                                        minus_Z_B[j].add(idx)
                                        used_Z_B[i].add(idx)
                                        used_Z_B[j].add(idx)
                                        picked += 1
                                else:
                                    if len(minus_Z_B[i]) < self.m // 2 and len(plus_Z_B[j]) < self.m // 2:
                                        minus_Z_B[i].add(idx)
                                        plus_Z_B[j].add(idx)
                                        used_Z_B[i].add(idx)
                                        used_Z_B[j].add(idx)
                                        picked += 1
                        idx = (idx + stride_ij) % self._INPUT_DIM
                        steps += 1

                # Fill remaining Z capacity per qubit for Half B (disjoint from Half A)
                for w in pi:
                    forbidden_B = set().union(used_Z_B[w]).union(used_Z_A[w])
                    need_plus = (self.m // 2) - len(plus_Z_B[w])
                    need_minus = (self.m // 2) - len(minus_Z_B[w])
                    add_plus, add_minus = self._fill_balanced_to_capacity(
                        F_row=self._F[rows_Z_B[w]],
                        need_plus=need_plus,
                        need_minus=need_minus,
                        stride=strides_Z_B[w],
                        start=starts_Z_B[w],
                        forbidden=forbidden_B,
                    )
                    plus_Z_B[w].update(add_plus)
                    minus_Z_B[w].update(add_minus)
                    used_Z_B[w].update(add_plus)
                    used_Z_B[w].update(add_minus)

                # Chi for Half B disjoint from Half A per qubit
                plus_chi_B: Dict[int, Set[int]] = {}
                minus_chi_B: Dict[int, Set[int]] = {}
                for w in pi:
                    forb = used_chi_A[w]
                    pset, nset = self._latin_balanced_indices(
                        F_row=self._F[rows_chi_B[w]],
                        m_half=self.m // 2,
                        stride=strides_chi_B[w],
                        start=starts_chi_B[w],
                        forbidden=forb,
                    )
                    plus_chi_B[w] = pset
                    minus_chi_B[w] = nset

                # Apply Half B rotations
                for q in range(Q):
                    w = pi[q]
                    phi_B = half_eta * self._balanced_dot(x=x, plus=plus_chi_B[w], minus=minus_chi_B[w]) / float(self.m)
                    if axis_mask_hl[q] == 1:
                        qml.RX(phi=phi_B, wires=w)
                    else:
                        qml.RY(phi=phi_B, wires=w)
                    theta_B = half_gamma * self._balanced_dot(x=x, plus=plus_Z_B[w], minus=minus_Z_B[w]) / float(self.m)
                    qml.RZ(phi=theta_B, wires=w)

    # ------------------------ Helpers ------------------------

    def _build_sylvester_hadamard(self, n: int) -> np.ndarray:
        """Construct Sylvester-Hadamard matrix H_n with entries in {+1,-1}."""
        assert n > 0 and (n & (n - 1) == 0), "n must be power of two"
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _msequence_127(self) -> List[int]:
        """Deterministic length-127 m-sequence (LFSR) bits in {0,1}."""
        seq: List[int] = []
        state = 0x7F
        for _ in range(127):
            newbit = ((state >> 6) ^ (state >> 5)) & 1  # taps x^7 + x^6 + 1
            state = ((state << 1) & 0x7F) | newbit
            seq.append(state & 1)
        return seq

    def _logical_permutation(self, Q: int, layer: int) -> List[int]:
        """Cycle simple permutations to align uploads with entangler endpoints."""
        if Q <= 1:
            return list(range(Q))
        patterns = ("shift", "bitrev", "shuffle", "identity")
        p = patterns[layer % len(patterns)]
        if p == "identity":
            return list(range(Q))
        if p == "shift":
            s = layer % Q
            base = list(range(Q))
            return base[s:] + base[:s]
        if p == "bitrev":
            k = int(math.ceil(math.log2(Q)))
            n = 1 << k
            def bit_reverse(v: int, bits: int) -> int:
                r = 0
                for _ in range(bits):
                    r = (r << 1) | (v & 1)
                    v >>= 1
                return r
            perm: List[int] = []
            for v in range(n):
                rv = bit_reverse(v, k)
                if rv < Q:
                    perm.append(rv)
                if len(perm) == Q:
                    break
            return perm
        if p == "shuffle":
            perm: List[int] = [0] * Q
            half = (Q + 1) // 2
            idx = 0
            for i in range(half):
                perm[idx] = i
                idx += 1
                if i + half < Q:
                    perm[idx] = i + half
                    idx += 1
            return perm
        return list(range(Q))

    def _entangler_pairs(self, pi: List[int], Q: int, offset_ring: int, offset_d2: int) -> List[Tuple[int, int]]:
        """Degree-2 commuting entangler (ring + distance-2) on logical order pi."""
        pairs: Set[Tuple[int, int]] = set()
        # Ring
        for k in range(0, Q, 2):
            i_idx = (k + offset_ring) % Q
            j_idx = (i_idx + 1) % Q
            i = pi[i_idx]
            j = pi[j_idx]
            if i != j:
                a, b = (i, j) if i < j else (j, i)
                pairs.add((a, b))
        # Distance-2
        for k in range(0, Q, 2):
            i_idx = (k + offset_d2) % Q
            j_idx = (i_idx + 2) % Q
            i = pi[i_idx]
            j = pi[j_idx]
            if i != j:
                a, b = (i, j) if i < j else (j, i)
                pairs.add((a, b))
        return sorted(list(pairs))

    def _latin_balanced_indices(
        self,
        F_row: np.ndarray,
        m_half: int,
        stride: int,
        start: int,
        forbidden: Set[int],
    ) -> Tuple[Set[int], Set[int]]:
        """Pick |I^+|=|I^-|=m_half indices with Latin stride, disjoint from forbidden."""
        n = self._INPUT_DIM
        plus: Set[int] = set()
        minus: Set[int] = set()
        idx = start % n
        steps = 0
        while (len(plus) < m_half or len(minus) < m_half) and steps < 4 * n:
            if idx not in forbidden:
                sgn = int(F_row[idx])
                if sgn > 0 and len(plus) < m_half:
                    plus.add(idx)
                elif sgn < 0 and len(minus) < m_half:
                    minus.add(idx)
            idx = (idx + stride) % n
            steps += 1
        if len(plus) < m_half or len(minus) < m_half:
            for j in range(n):
                if j in forbidden:
                    continue
                sgn = int(F_row[j])
                if sgn > 0 and len(plus) < m_half:
                    plus.add(j)
                elif sgn < 0 and len(minus) < m_half:
                    minus.add(j)
                if len(plus) == m_half and len(minus) == m_half:
                    break
        return plus, minus

    def _fill_balanced_to_capacity(
        self,
        F_row: np.ndarray,
        need_plus: int,
        need_minus: int,
        stride: int,
        start: int,
        forbidden: Set[int],
    ) -> Tuple[Set[int], Set[int]]:
        """Fill additional indices to meet remaining plus/minus capacities with stride, avoiding forbidden."""
        n = self._INPUT_DIM
        plus: Set[int] = set()
        minus: Set[int] = set()
        idx = start % n
        steps = 0
        while (len(plus) < need_plus or len(minus) < need_minus) and steps < 4 * n:
            if idx not in forbidden:
                sgn = int(F_row[idx])
                if sgn > 0 and len(plus) < need_plus:
                    plus.add(idx)
                elif sgn < 0 and len(minus) < need_minus:
                    minus.add(idx)
            idx = (idx + stride) % n
            steps += 1
        if len(plus) < need_plus or len(minus) < need_minus:
            for j in range(n):
                if j in forbidden:
                    continue
                sgn = int(F_row[j])
                if sgn > 0 and len(plus) < need_plus:
                    plus.add(j)
                elif sgn < 0 and len(minus) < need_minus:
                    minus.add(j)
                if len(plus) == need_plus and len(minus) == need_minus:
                    break
        return plus, minus

    def _balanced_dot(self, x: np.ndarray, plus: Set[int], minus: Set[int]) -> float:
        """Compute <w, x> where w_i in {+1, -1, 0}."""
        s_plus = float(np.sum(x[list(plus)]) if plus else 0.0)
        s_minus = float(np.sum(x[list(minus)]) if minus else 0.0)
        return s_plus - s_minus
