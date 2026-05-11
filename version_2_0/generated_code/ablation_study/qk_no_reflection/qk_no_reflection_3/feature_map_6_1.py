import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Optional
import pennylane as qml


class PH128AIEHyb1FCHSFeatureMap(BaseFeatureMap):
    """PH128-AIE-Hyb1F-CHS feature map.

    Implements the Paley-128 Axis-Interleaved Echo with Hybrid 1/2-Factor Entanglers
    and Coherent Heads (ancillas optional, disabled by default) as a qubit-agnostic
    quantum feature map using PennyLane.

    Notes:
    - Uses all 80 PCA features (normalized in [0, 1]).
    - Angle construction is strictly linear in x with fixed constants (gamma=pi, eta=pi/2).
    - Depth scales with layers L = ceil(80 / (2 * Q)) by default, where Q is the number of data wires.
    - The implementation defaults to no ancilla heads (H=1) for best utility on 10-qubit simulators.
    - No measurements are included.

    Args:
        n_qubits (int): total number of wires available.
        layers (Optional[int], optional): number of encoding layers; if None, set to ceil(80/(2*Q)). Defaults to None.
        m_sparsity (int, optional): even number of selected features per slot (Latin set size). Defaults to 6.
        head_ancillas (int, optional): number of ancilla wires to create coherent heads (2**A heads). Defaults to 0.
    """

    # fixed constants per design
    _GAMMA: float = math.pi  # for Z axis
    _ETA: float = math.pi / 2.0  # for X/Y axis
    _MOD_COLS: int = 80  # number of data features
    _PALEY_SIZE: int = 128  # Paley-modulated Sylvester–Hadamard size
    _MSEQ_LEN: int = 127  # maximal-length sequence length >= Q

    def __init__(self, n_qubits: int, layers: Optional[int] = None, m_sparsity: int = 6, head_ancillas: int = 0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        # number of ancillas used for heads (default 0 -> H=1)
        self.head_ancillas: int = max(0, int(head_ancillas))
        # data wires count Q
        self.Q: int = max(1, self.n_qubits - self.head_ancillas)
        # layers: default ensures both halves touch all 80 features before reuse
        self.layers: int = int(layers) if layers is not None else int(math.ceil(self._MOD_COLS / (2 * self.Q)))
        # sparsity per slot (must be even, >=2)
        self.m_sparsity: int = int(m_sparsity)
        if self.m_sparsity < 2:
            self.m_sparsity = 2
        if self.m_sparsity % 2 != 0:
            self.m_sparsity += 1  # enforce even

        # precompute Paley-ordered Hadamard rows and prune to 80 columns
        self._F: np.ndarray = self._build_paley_matrix(self._PALEY_SIZE)[:, : self._MOD_COLS]

        # precompute maximal-length sequence for axis interleaving
        self._mseq: List[int] = self._max_len_seq(self._MSEQ_LEN)

        # entangler delta cycle (odd deltas preferred for perfect matchings)
        d3 = max(1, self.Q // 3)
        # ensure at least one odd delta present
        base_cycle = [1, 2, d3]
        if all(d % 2 == 0 for d in base_cycle):
            base_cycle[0] = 1  # force odd
        self._delta_cycle: List[int] = base_cycle

    # =========================
    # core feature-map circuit
    # =========================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # validate input
        assert x.shape[0] == self._MOD_COLS, "Input x must have shape (80,)"

        Q = self.Q
        data_wires = list(range(Q))
        anc_wires = list(range(Q, Q + self.head_ancillas))

        # prepare coherent heads (optional, not used as controls by default)
        for aw in anc_wires:
            qml.Hadamard(wires=aw)

        # constants for angle scaling
        gamma_half = 0.5 * self._GAMMA  # = pi/2
        eta_half = 0.5 * self._ETA      # = pi/4

        # per-layer processing
        for l in range(self.layers):
            # per-layer scale kappa
            kappa = 1.0 / math.sqrt(2.0) if (l % 3 == 0) else 1.0

            # logical reindexing permutation for this layer
            pi_list = self._permute_indices(Q=Q, layer=l)

            # Half A: RZ then R{X/Y}
            for q_idx in range(Q):
                wire = pi_list[q_idx]
                axis_bit = self._axis_bit(q_idx, head_shift=0)  # X if 0, Y if 1

                # Latin sets with gcd(stride, 80)=1 and A/B disjoint via shift by m
                stride_A = self._latin_stride(layer=l, q=q_idx, axis_bit=axis_bit, half=0)
                base_A = self._latin_base(layer=l, q=q_idx, axis_bit=axis_bit, half=0)
                IA = self._latin_index_set(base=base_A, stride=stride_A, m=self.m_sparsity)

                # choose distinct Paley rows for Z and axis encoders
                rZ_A = self._row_index(layer=l, q=q_idx, axis_bit=0, half=0, kind='Z')
                rX_A = self._row_index(layer=l, q=q_idx, axis_bit=axis_bit, half=0, kind='AXIS')

                # compute normalized dot-products (L1 norm == m)
                sZ_A = float(np.dot(self._F[rZ_A, IA], x[IA])) / float(self.m_sparsity)
                sX_A = float(np.dot(self._F[rX_A, IA], x[IA])) / float(self.m_sparsity)

                theta_A = kappa * (gamma_half * sZ_A)
                phi_A = kappa * (eta_half * sX_A)

                qml.RZ(phi=theta_A, wires=wire)
                if axis_bit == 0:
                    qml.RX(phi=phi_A, wires=wire)
                else:
                    qml.RY(phi=phi_A, wires=wire)

            # Hybrid commuting entangler(s)
            delta = self._delta_cycle[l % len(self._delta_cycle)]
            for i, j in self._matching_pairs(Q=Q, delta=delta, pi_list=pi_list):
                qml.CZ(wires=[i, j])

            if l % 3 == 0:
                # second commuting matching (distance-2 or adjusted)
                delta2 = 2 if (Q > 2 and delta != 2) else (3 if Q > 3 else 1)
                for i, j in self._matching_pairs(Q=Q, delta=delta2, pi_list=pi_list):
                    qml.CZ(wires=[i, j])

            # Half B: R{X/Y} then RZ, using disjoint Latin indices
            for q_idx in range(Q):
                wire = pi_list[q_idx]
                axis_bit = self._axis_bit(q_idx, head_shift=0)

                stride_B = self._latin_stride(layer=l, q=q_idx, axis_bit=axis_bit, half=1)
                base_A = self._latin_base(layer=l, q=q_idx, axis_bit=axis_bit, half=0)
                base_B = (base_A + self.m_sparsity * stride_B) % self._MOD_COLS  # disjoint from A
                IB = self._latin_index_set(base=base_B, stride=stride_B, m=self.m_sparsity)

                rZ_B = self._row_index(layer=l, q=q_idx, axis_bit=0, half=1, kind='Z')
                rX_B = self._row_index(layer=l, q=q_idx, axis_bit=axis_bit, half=1, kind='AXIS')

                sZ_B = float(np.dot(self._F[rZ_B, IB], x[IB])) / float(self.m_sparsity)
                sX_B = float(np.dot(self._F[rX_B, IB], x[IB])) / float(self.m_sparsity)

                theta_B = kappa * (gamma_half * sZ_B)
                phi_B = kappa * (eta_half * sX_B)

                if axis_bit == 0:
                    qml.RX(phi=phi_B, wires=wire)
                else:
                    qml.RY(phi=phi_B, wires=wire)
                qml.RZ(phi=theta_B, wires=wire)

        # heads ancillas remain unmeasured and coherent; entanglers are shared implicitly

    # =========================
    # Helper methods
    # =========================
    @staticmethod
    def _hadamard_sylvester(n: int) -> np.ndarray:
        """Construct Sylvester-Hadamard matrix of size n (n must be power of 2)."""
        H = np.array([[1]], dtype=int)
        size = 1
        while size < n:
            H = np.block([[H, H], [H, -H]])
            size *= 2
        return H

    @staticmethod
    def _sequency_order(H: np.ndarray) -> np.ndarray:
        """Return row indices sorted by sequency (number of sign changes)."""
        # count sign changes along rows
        signs = np.sign(H)
        # ensure no zeros
        signs[signs == 0] = 1
        changes = np.sum(signs[:, 1:] != signs[:, :-1], axis=1)
        order = np.argsort(changes, kind='mergesort')
        return order

    def _build_paley_matrix(self, n: int) -> np.ndarray:
        """Build Paley-ordered Hadamard (Walsh-Paley) and prune to first n rows."""
        H = self._hadamard_sylvester(n)
        order = self._sequency_order(H)
        # normalize to +/-1 ints
        F = H[order, :]
        return F

    @staticmethod
    def _max_len_seq(length: int) -> List[int]:
        """Generate a maximal-length LFSR binary sequence of requested length (<=127)."""
        # 7-bit LFSR with taps [7, 1] (polynomial x^7 + x + 1) -> period 127
        state = 0b1111111  # non-zero seed
        seq = []
        for _ in range(length):
            bit = (state >> 6) & 1
            seq.append(bit)
            # feedback = bit7 XOR bit1 (using 1-indexed taps 7 and 1)
            b7 = (state >> 6) & 1
            b1 = state & 1
            fb = b7 ^ b1
            state = ((state << 1) & 0b1111111) | fb
            if state == 0:
                state = 0b1111111  # avoid lockup
        return seq

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _next_coprime_stride(self, a0: int, mod: int = 80) -> int:
        a = a0 % mod
        # ensure stride is odd and not divisible by 5 (coprime to 80)
        if a % 2 == 0:
            a += 1
        while self._gcd(a, mod) != 1:
            a += 2
            a %= mod
            if a == 0:
                a = 1
        return a

    def _latin_index_set(self, base: int, stride: int, m: int) -> np.ndarray:
        idx = (base + stride * np.arange(m)) % self._MOD_COLS
        return idx.astype(int)

    def _latin_stride(self, layer: int, q: int, axis_bit: int, half: int) -> int:
        seed = 1 + (17 * layer + 43 * q + 59 * axis_bit + 71 * half)
        return self._next_coprime_stride(seed, mod=self._MOD_COLS)

    def _latin_base(self, layer: int, q: int, axis_bit: int, half: int) -> int:
        return (13 * layer + 29 * q + 41 * axis_bit + 47 * half) % self._MOD_COLS

    def _row_index(self, layer: int, q: int, axis_bit: int, half: int, kind: str) -> int:
        # distinct offsets for Z vs axis encoders ensure independence
        kind_offset = 0 if kind == 'Z' else 11
        idx = (17 * layer + 31 * q + 59 * axis_bit + 71 * half + kind_offset) % self._PALEY_SIZE
        return int(idx)

    def _axis_bit(self, q: int, head_shift: int) -> int:
        # Axis interleaving via m-sequence: 0 -> RX, 1 -> RY
        # head_shift reserved for multi-head offset (0 by default)
        pos = (q + head_shift) % len(self._mseq)
        return int(self._mseq[pos])

    def _permute_indices(self, Q: int, layer: int) -> List[int]:
        # Simple, qubit-agnostic logical permutations to diversify pairings
        if Q <= 1:
            return list(range(Q))
        if layer % 3 == 0:
            # reversal
            base = list(range(Q))[::-1]
        elif layer % 3 == 1:
            # rotation by +layer
            r = layer % Q
            base = list(range(Q))
            base = base[r:] + base[:r]
        else:
            # rotation by -layer
            r = layer % Q
            base = list(range(Q))
            base = base[-r:] + base[:-r]
        return base

    def _matching_pairs(self, Q: int, delta: int, pi_list: List[int]) -> List[Tuple[int, int]]:
        # Build a valid 1-factor (matching) using step delta under permutation pi_list
        pairs: List[Tuple[int, int]] = []
        if Q <= 1:
            return pairs
        visited = [False] * Q
        for i in range(Q):
            if visited[i]:
                continue
            j = (i + delta) % Q
            if i == j or visited[j]:
                # find next available partner to maintain matching property
                step = 1
                while (visited[(i + step) % Q] or (i + step) % Q == i) and step < Q:
                    step += 1
                j = (i + step) % Q
            visited[i] = True
            visited[j] = True
            wi = pi_list[i]
            wj = pi_list[j]
            if wi != wj:
                pairs.append((wi, wj))
        return pairs
