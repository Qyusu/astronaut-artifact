import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Optional
import pennylane as qml


class PH128AIE1FMSeqFeatureMap(BaseFeatureMap):
    """PH128-AIE-1F-MSeq feature map.

    Paley-128 Axis-Interleaved Echo with Single-Matching 1-Factorization and m-Sequence Head Masks.

    - Uses all 80 PCA features in [0,1].
    - Linear angles with fixed constants (gamma=pi, eta=pi/2); no trainable parameters.
    - Qubit-agnostic scheduling via logical reindexing and single CZ matching per layer.
    - Optional coherent heads with ancilla wires (disabled by default for 10-qubit runs).

    Args:
        n_qubits (int): total number of qubits (data + optional ancilla heads).
        layers (Optional[int]): number of encoding layers; if None, set to ceil(80/(2*Q)). Defaults to None.
        m_sparsity (int): size of Latin index set per slot (even, >=2). Defaults to 6.
        head_ancillas (int): number of ancilla wires to form 2**A coherent heads. Defaults to 0.
    """

    # fixed design constants
    _GAMMA: float = math.pi         # Z-axis amplitude
    _ETA: float = math.pi / 2.0     # X/Y-axis amplitude
    _N_FEATS: int = 80              # PCA features
    _PALEY_N: int = 128             # Paley/Sylvester size
    _MSEQ_LEN: int = 127            # m-sequence period >= typical Q

    def __init__(self, n_qubits: int, layers: Optional[int] = None, m_sparsity: int = 6, head_ancillas: int = 0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.head_ancillas: int = max(0, int(head_ancillas))
        # number of data wires Q
        self.Q: int = max(1, self.n_qubits - self.head_ancillas)
        # layers ensure both halves cover all 80 features before reuse
        self.layers: int = int(layers) if layers is not None else int(math.ceil(self._N_FEATS / (2 * self.Q)))
        # sparsity (even)
        self.m_sparsity: int = int(m_sparsity)
        if self.m_sparsity < 2:
            self.m_sparsity = 2
        if self.m_sparsity % 2 != 0:
            self.m_sparsity += 1

        # Precompute Paley-ordered Hadamard rows, prune to 80 columns
        self._F: np.ndarray = self._build_paley_matrix(self._PALEY_N)[:, : self._N_FEATS]
        # Maximal-length binary m-sequence for axis interleaving
        self._mseq: List[int] = self._max_len_seq(self._MSEQ_LEN)
        # Precompute delta schedule (coprime offsets modulo Q)
        self._delta_schedule: List[int] = self._build_delta_schedule(self.Q)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        assert x.shape[0] == self._N_FEATS, "Input x must have shape (80,)"

        Q = self.Q
        data_wires = list(range(Q))
        anc_wires = list(range(Q, Q + self.head_ancillas))
        H = 1 << self.head_ancillas  # number of heads

        # Prepare coherent heads (uniform phases by default)
        for aw in anc_wires:
            qml.Hadamard(wires=aw)

        # half-angle scales (already divided by 2)
        gamma_half = 0.5 * self._GAMMA
        eta_half = 0.5 * self._ETA

        for l in range(self.layers):
            # logical permutation pi_l
            pi_list = self._permute_indices(Q=Q, layer=l)

            # ----- Half A: RZ then R{X/Y} -----
            for h in range(H):
                ctrl_vals = self._head_control_values(h=h, A=self.head_ancillas)
                RZc = (qml.ctrl(qml.RZ, control=anc_wires, control_values=ctrl_vals) if self.head_ancillas > 0 else None)
                RXc = (qml.ctrl(qml.RX, control=anc_wires, control_values=ctrl_vals) if self.head_ancillas > 0 else None)
                RYc = (qml.ctrl(qml.RY, control=anc_wires, control_values=ctrl_vals) if self.head_ancillas > 0 else None)

                for q_idx in range(Q):
                    wire = pi_list[q_idx]
                    axis_bit = self._axis_bit(q=q_idx, head_shift=h)

                    stride_A = self._latin_stride(layer=l, q=q_idx, head=h, axis_bit=axis_bit, half=0)
                    base_A = self._latin_base(layer=l, q=q_idx, head=h, axis_bit=axis_bit, half=0)
                    IA = self._latin_index_set(base=base_A, stride=stride_A, m=self.m_sparsity)

                    rZ_A = self._row_index(layer=l, q=q_idx, head=h, axis_bit=0, half=0, kind='Z')
                    rA_A = self._row_index(layer=l, q=q_idx, head=h, axis_bit=axis_bit, half=0, kind='AXIS')

                    sZ_A = float(np.dot(self._F[rZ_A, IA], x[IA])) / float(self.m_sparsity)
                    sA_A = float(np.dot(self._F[rA_A, IA], x[IA])) / float(self.m_sparsity)

                    theta_A = gamma_half * sZ_A
                    phi_A = eta_half * sA_A

                    if self.head_ancillas > 0:
                        RZc(phi=theta_A, wires=wire)
                        if axis_bit == 0:
                            RXc(phi=phi_A, wires=wire)
                        else:
                            RYc(phi=phi_A, wires=wire)
                    else:
                        qml.RZ(phi=theta_A, wires=wire)
                        if axis_bit == 0:
                            qml.RX(phi=phi_A, wires=wire)
                        else:
                            qml.RY(phi=phi_A, wires=wire)

            # ----- Entangler: single commuting CZ matching -----
            delta = self._delta_schedule[l % len(self._delta_schedule)]
            for i, j in self._matching_pairs(Q=Q, delta=delta, pi_list=pi_list):
                qml.CZ(wires=[i, j])

            # ----- Half B: R{X/Y} then RZ (disjoint Latin set) -----
            for h in range(H):
                ctrl_vals = self._head_control_values(h=h, A=self.head_ancillas)
                RZc = (qml.ctrl(qml.RZ, control=anc_wires, control_values=ctrl_vals) if self.head_ancillas > 0 else None)
                RXc = (qml.ctrl(qml.RX, control=anc_wires, control_values=ctrl_vals) if self.head_ancillas > 0 else None)
                RYc = (qml.ctrl(qml.RY, control=anc_wires, control_values=ctrl_vals) if self.head_ancillas > 0 else None)

                for q_idx in range(Q):
                    wire = pi_list[q_idx]
                    axis_bit = self._axis_bit(q=q_idx, head_shift=h)

                    stride_B = self._latin_stride(layer=l, q=q_idx, head=h, axis_bit=axis_bit, half=1)
                    base_A = self._latin_base(layer=l, q=q_idx, head=h, axis_bit=axis_bit, half=0)
                    base_B = (base_A + self.m_sparsity * stride_B) % self._N_FEATS  # enforce I_A ∩ I_B = ∅
                    IB = self._latin_index_set(base=base_B, stride=stride_B, m=self.m_sparsity)

                    rZ_B = self._row_index(layer=l, q=q_idx, head=h, axis_bit=0, half=1, kind='Z')
                    rA_B = self._row_index(layer=l, q=q_idx, head=h, axis_bit=axis_bit, half=1, kind='AXIS')

                    sZ_B = float(np.dot(self._F[rZ_B, IB], x[IB])) / float(self.m_sparsity)
                    sA_B = float(np.dot(self._F[rA_B, IB], x[IB])) / float(self.m_sparsity)

                    theta_B = gamma_half * sZ_B
                    phi_B = eta_half * sA_B

                    if self.head_ancillas > 0:
                        if axis_bit == 0:
                            RXc(phi=phi_B, wires=wire)
                        else:
                            RYc(phi=phi_B, wires=wire)
                        RZc(phi=theta_B, wires=wire)
                    else:
                        if axis_bit == 0:
                            qml.RX(phi=phi_B, wires=wire)
                        else:
                            qml.RY(phi=phi_B, wires=wire)
                        qml.RZ(phi=theta_B, wires=wire)

        # no measurements; heads remain coherent

    # =========================
    # Helper methods
    # =========================
    @staticmethod
    def _hadamard_sylvester(n: int) -> np.ndarray:
        H = np.array([[1]], dtype=int)
        m = 1
        while m < n:
            H = np.block([[H, H], [H, -H]])
            m *= 2
        return H

    @staticmethod
    def _sequency_order(H: np.ndarray) -> np.ndarray:
        S = np.sign(H)
        S[S == 0] = 1
        changes = np.sum(S[:, 1:] != S[:, :-1], axis=1)
        return np.argsort(changes, kind='mergesort')

    def _build_paley_matrix(self, n: int) -> np.ndarray:
        H = self._hadamard_sylvester(n)
        order = self._sequency_order(H)
        return H[order, :]

    @staticmethod
    def _max_len_seq(length: int) -> List[int]:
        # 7-bit LFSR with taps (7,1) -> period 127
        state = 0b1111111
        seq: List[int] = []
        for _ in range(length):
            bit_out = (state >> 6) & 1
            seq.append(bit_out)
            b7 = (state >> 6) & 1
            b1 = state & 1
            fb = b7 ^ b1
            state = ((state << 1) & 0b1111111) | fb
            if state == 0:
                state = 0b1111111
        return seq

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _next_coprime_stride(self, seed: int, mod: int = 80) -> int:
        a = seed % mod
        if a % 2 == 0:
            a += 1
        a %= mod
        if a == 0:
            a = 1
        while self._gcd(a, mod) != 1:
            a = (a + 2) % mod
            if a == 0:
                a = 1
        return a

    def _latin_index_set(self, base: int, stride: int, m: int) -> np.ndarray:
        idx = (base + stride * np.arange(m)) % self._N_FEATS
        return idx.astype(int)

    def _latin_stride(self, layer: int, q: int, head: int, axis_bit: int, half: int) -> int:
        seed = 1 + (17 * layer + 43 * q + 19 * head + 59 * axis_bit + 71 * half)
        return self._next_coprime_stride(seed=seed, mod=self._N_FEATS)

    def _latin_base(self, layer: int, q: int, head: int, axis_bit: int, half: int) -> int:
        return (13 * layer + 29 * q + 23 * head + 41 * axis_bit + 47 * half) % self._N_FEATS

    def _row_index(self, layer: int, q: int, head: int, axis_bit: int, half: int, kind: str) -> int:
        kind_offset = 0 if kind == 'Z' else 11
        idx = (17 * layer + 31 * q + 19 * head + 59 * axis_bit + 71 * half + kind_offset) % self._PALEY_N
        return int(idx)

    def _axis_bit(self, q: int, head_shift: int) -> int:
        pos = (q + head_shift) % len(self._mseq)
        return int(self._mseq[pos])  # 0 -> X, 1 -> Y

    def _permute_indices(self, Q: int, layer: int) -> List[int]:
        if Q <= 1:
            return list(range(Q))
        mode = layer % 3
        if mode == 0:
            # rotation by layer
            r = layer % Q
            base = list(range(Q))
            return base[r:] + base[:r]
        elif mode == 1:
            # reversal
            return list(range(Q))[::-1]
        else:
            # perfect shuffle-like mapping
            perm = list(range(Q))
            if Q > 2:
                mapped = []
                for i in range(Q - 1):
                    mapped.append((2 * i) % (Q - 1))
                mapped.append(Q - 1)
                perm = [perm[i] for i in mapped]
            return perm

    def _build_delta_schedule(self, Q: int) -> List[int]:
        if Q <= 2:
            return [1]
        units = [d for d in range(1, Q) if self._gcd(d, Q) == 1]
        # prefer small, coprime offsets
        units.sort()
        return units if units else [1]

    def _matching_pairs(self, Q: int, delta: int, pi_list: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if Q <= 1:
            return pairs
        visited = [False] * Q
        max_pairs = Q // 2
        k = 0
        built = 0
        while built < max_pairs and k < max_pairs:
            i_idx = 2 * k
            if visited[i_idx]:
                k += 1
                continue
            j_idx = (i_idx + delta) % Q
            # avoid self-pair and collisions
            step = 0
            while (j_idx == i_idx or visited[j_idx]) and step < Q:
                j_idx = (j_idx + 1) % Q
                step += 1
            visited[i_idx] = True
            visited[j_idx] = True
            i_wire = pi_list[i_idx]
            j_wire = pi_list[j_idx]
            if i_wire != j_wire:
                pairs.append((i_wire, j_wire))
                built += 1
            k += 1
        return pairs

    @staticmethod
    def _head_control_values(h: int, A: int) -> List[bool]:
        if A <= 0:
            return []
        vals: List[bool] = []
        for b in range(A):
            vals.append(bool((h >> b) & 1))  # LSB-first mapping to anc_wires order
        return vals
