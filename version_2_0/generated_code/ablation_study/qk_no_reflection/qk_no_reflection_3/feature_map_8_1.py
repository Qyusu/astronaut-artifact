import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Set
import pennylane as qml


class CHEchoCZ2PH128Align(BaseFeatureMap):
    """CH-Echo-CZ2-PH128-Align feature map.

    Design goals:
    - Echoed linear encoders around a commuting degree-2 CZ entangler (ring + distance-2)
    - Paley/Sylvester-Hadamard based, sign-balanced sparse upload with Latin strides
    - Logical reindexing aligns upload sites with entangler endpoints
    - Qubit-agnostic and parameter-free (fixed constants); defaults target good accuracy

    Notes:
    - Uses all 80 PCA features with balanced +/- sign contributions.
    - Heads are supported as a structural option but default to a single head (no ancillas).
    - No measurements are applied here.
    """

    # Fixed input and Paley-Hadamard settings
    _INPUT_DIM: int = 80
    _PALEY_SIZE: int = 128

    def __init__(
        self,
        n_qubits: int,
        *,
        m: int = 6,  # fan-in per slot (must be even)
        heads: int = 1,  # coherent heads (default single head, no ancilla)
        num_layers: int | None = None,  # if None, L = ceil(80 / (2Q))
        gamma: float = math.pi,  # total Z-scale per layer
        eta: float = math.pi / 2,  # total secondary-axis (X/Y) scale per layer
    ) -> None:
        """Initialize the CH-Echo-CZ2-PH128-Align feature map.

        Args:
            n_qubits (int): number of qubits (data wires)
            m (int, optional): sparse fan-in per encoder slot. Defaults to 6.
            heads (int, optional): number of coherent heads (structural, default 1).
            num_layers (int | None, optional): number of layers. If None, uses ceil(80/(2Q)).
            gamma (float, optional): Z-encoder scale per layer. Defaults to pi.
            eta (float, optional): X/Y-encoder scale per layer. Defaults to pi/2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # core circuit controls
        self.m: int = int(m if m % 2 == 0 and m > 0 else 6)
        self.heads: int = int(heads if heads >= 1 else 1)

        Q = max(1, int(n_qubits))
        self.num_layers: int = int(math.ceil(self._INPUT_DIM / (2 * Q))) if num_layers is None else int(max(1, num_layers))

        self.gamma: float = float(gamma)
        self.eta: float = float(eta)

        # Precompute constant structures (deterministic)
        self._F: np.ndarray = self._build_paley_hadamard_matrix(self._PALEY_SIZE)[:, 1 : 1 + self._INPUT_DIM]
        # rows: 128, cols: 80; avoid the all-ones column by starting from column 1

        # Strides coprime with 80 (Euler phi(80)=32). Deterministic order.
        self._latin_strides: List[int] = [a for a in range(1, self._INPUT_DIM) if math.gcd(a, self._INPUT_DIM) == 1]

        # Row ledger walk (skip row 0 to avoid all-ones row usage)
        self._row_step: int = 17  # coprime with 128

        # Axis masks base via a fixed-length LFSR m-sequence (length 127), rotated per head
        self._mseq_bits: List[int] = self._msequence_127()

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the CH-Echo-CZ2-PH128-Align feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Basic checks
        if x is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._INPUT_DIM:
            # If dimensionality mismatch, fold or pad deterministically to 80
            if x.shape[0] < self._INPUT_DIM:
                pad = np.zeros(self._INPUT_DIM - x.shape[0], dtype=float)
                x = np.concatenate([x, pad], axis=0)
            else:
                # cyclic fold
                y = np.zeros(self._INPUT_DIM, dtype=float)
                for i, v in enumerate(x):
                    y[i % self._INPUT_DIM] += float(v)
                # rescale to [0,1] range if possible
                y = np.clip(y, 0.0, 1.0)
                x = y

        Q = self.n_qubits
        L = self.num_layers
        H = self.heads

        # Half-angle scales (1/2 per half encoded in definitions below)
        half_gamma = 0.5 * self.gamma
        half_eta = 0.5 * self.eta

        # Per-call deterministic ledgers
        row_ptr = 1  # start after row 0 (all ones)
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

        # Axis base mask from m-sequence: 1 -> RX, 0 -> RY
        base_axis_mask = [self._mseq_bits[i % len(self._mseq_bits)] for i in range(Q)]

        # Layers
        for l in range(L):
            # Logical reindexing pi_l to align encoders and entanglers
            pi = self._logical_permutation(Q=Q, layer=l)

            # Half A encoders for each head
            for h in range(H):
                # Head-orthogonal axis masks via rotation
                axis_mask_h = [base_axis_mask[(q + h) % len(base_axis_mask)] for q in range(Q)]

                for q in range(Q):
                    wire = pi[q]

                    # Independent Z vs chi rows and sets per half
                    row_Z_A = next_row()
                    row_chi_A = next_row()

                    stride_Z_A = next_stride()
                    stride_chi_A = next_stride()

                    # Build balanced disjoint Latin sets across halves later; for Half A, none forbidden
                    plus_A_Z, minus_A_Z = self._latin_balanced_indices(
                        F_row=self._F[row_Z_A],
                        m_half=self.m // 2,
                        stride=stride_Z_A,
                        start=(q + h + 3 * l) % self._INPUT_DIM,
                        forbidden=set(),
                    )
                    plus_A_chi, minus_A_chi = self._latin_balanced_indices(
                        F_row=self._F[row_chi_A],
                        m_half=self.m // 2,
                        stride=stride_chi_A,
                        start=(2 * q + h + l) % self._INPUT_DIM,
                        forbidden=set(),
                    )

                    # Compute angles for Half A
                    theta_A = half_gamma * self._balanced_dot(x=x, plus=plus_A_Z, minus=minus_A_Z) / float(self.m)
                    phi_A = half_eta * self._balanced_dot(x=x, plus=plus_A_chi, minus=minus_A_chi) / float(self.m)

                    # Apply encoders: RZ then primary-axis rotation (RX/RY)
                    qml.RZ(phi=theta_A, wires=wire)
                    if axis_mask_h[q] == 1:
                        qml.RX(phi=phi_A, wires=wire)
                    else:
                        qml.RY(phi=phi_A, wires=wire)

            # Degree-2 commuting entangler on logical ordering pi
            if Q >= 2:
                o_ring = l % 2
                o_d2 = (l + 1) % 2
                pairs = self._entangler_pairs(pi=pi, Q=Q, offset_ring=o_ring, offset_d2=o_d2)
                for i, j in pairs:
                    qml.CZ(wires=(i, j))

            # Half B encoders for each head
            for h in range(H):
                axis_mask_h = [base_axis_mask[(q + h) % len(base_axis_mask)] for q in range(Q)]

                for q in range(Q):
                    wire = pi[q]

                    # Build Half A sets again to enforce disjointness for Half B
                    row_Z_A = next_row()
                    row_chi_A = next_row()
                    stride_Z_A = next_stride()
                    stride_chi_A = next_stride()
                    plus_A_Z, minus_A_Z = self._latin_balanced_indices(
                        F_row=self._F[row_Z_A],
                        m_half=self.m // 2,
                        stride=stride_Z_A,
                        start=(q + h + 3 * l) % self._INPUT_DIM,
                        forbidden=set(),
                    )
                    plus_A_chi, minus_A_chi = self._latin_balanced_indices(
                        F_row=self._F[row_chi_A],
                        m_half=self.m // 2,
                        stride=stride_chi_A,
                        start=(2 * q + h + l) % self._INPUT_DIM,
                        forbidden=set(),
                    )

                    # For Half B, use independent rows and strides but forbid Half A picks (disjoint halves)
                    row_Z_B = next_row()
                    row_chi_B = next_row()
                    stride_Z_B = next_stride()
                    stride_chi_B = next_stride()

                    forb_Z: Set[int] = set().union(plus_A_Z).union(minus_A_Z)
                    forb_chi: Set[int] = set().union(plus_A_chi).union(minus_A_chi)

                    plus_B_Z, minus_B_Z = self._latin_balanced_indices(
                        F_row=self._F[row_Z_B],
                        m_half=self.m // 2,
                        stride=stride_Z_B,
                        start=(q + h + 5 * l) % self._INPUT_DIM,
                        forbidden=forb_Z,
                    )
                    plus_B_chi, minus_B_chi = self._latin_balanced_indices(
                        F_row=self._F[row_chi_B],
                        m_half=self.m // 2,
                        stride=stride_chi_B,
                        start=(3 * q + 2 * h + l) % self._INPUT_DIM,
                        forbidden=forb_chi,
                    )

                    # Compute angles for Half B
                    theta_B = half_gamma * self._balanced_dot(x=x, plus=plus_B_Z, minus=minus_B_Z) / float(self.m)
                    phi_B = half_eta * self._balanced_dot(x=x, plus=plus_B_chi, minus=minus_B_chi) / float(self.m)

                    # Apply encoders: primary-axis rotation then RZ
                    if axis_mask_h[q] == 1:
                        qml.RX(phi=phi_B, wires=wire)
                    else:
                        qml.RY(phi=phi_B, wires=wire)
                    qml.RZ(phi=theta_B, wires=wire)

    # ------------------------
    # Helper methods
    # ------------------------

    def _build_paley_hadamard_matrix(self, n: int) -> np.ndarray:
        """Construct a Sylvester–Hadamard matrix H_n with entries in {+1,-1}.
        This serves as the Paley-modulated base; we avoid the DC column by slicing later.
        """
        assert n > 0 and (n & (n - 1) == 0), "n must be a power of two"
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _msequence_127(self) -> List[int]:
        """Generate a deterministic length-127 m-sequence (LFSR) over GF(2).
        Polynomial: x^7 + x^6 + 1 (maximal length 127). Output bits in {0,1}.
        """
        seq: List[int] = []
        state = 0x7F  # non-zero seed for 7-bit LFSR
        for _ in range(127):
            # Fibonacci LFSR: taps at bits 6 and 5 (0-indexed)
            newbit = ((state >> 6) ^ (state >> 5)) & 1
            state = ((state << 1) & 0x7F) | newbit
            seq.append(state & 1)
        return seq

    def _logical_permutation(self, Q: int, layer: int) -> List[int]:
        """Construct logical reindexing pi_l by cycling patterns.
        Patterns: identity, cyclic shift, bit-reversal, perfect shuffle.
        """
        if Q <= 1:
            return list(range(Q))

        patterns = ["shift", "bitrev", "shuffle", "identity"]
        p = patterns[layer % len(patterns)]

        if p == "identity":
            return list(range(Q))
        if p == "shift":
            s = layer % Q
            base = list(range(Q))
            return base[s:] + base[:s]
        if p == "bitrev":
            # bit-reversal permutation up to next power of 2, keep in-range elements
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
            # perfect out-shuffle (interleave evens and odds)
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
        """Degree-2 commuting entangler: ring + distance-2 matchings on logical ordering pi.
        Returns unique pairs of physical wires.
        """
        pairs_set: Set[Tuple[int, int]] = set()

        # Ring matching
        for k in range(0, Q, 2):
            i_idx = (k + offset_ring) % Q
            j_idx = (i_idx + 1) % Q
            i = pi[i_idx]
            j = pi[j_idx]
            if i != j:
                a, b = (i, j) if i < j else (j, i)
                pairs_set.add((a, b))

        # Distance-2 matching
        for k in range(0, Q, 2):
            i_idx = (k + offset_d2) % Q
            j_idx = (i_idx + 2) % Q
            i = pi[i_idx]
            j = pi[j_idx]
            if i != j:
                a, b = (i, j) if i < j else (j, i)
                pairs_set.add((a, b))

        return sorted(list(pairs_set))

    def _latin_balanced_indices(
        self,
        F_row: np.ndarray,
        m_half: int,
        stride: int,
        start: int,
        forbidden: Set[int],
    ) -> Tuple[Set[int], Set[int]]:
        """Select balanced indices I^+ and I^- with |I^+|=|I^-|=m_half using a Latin stride.
        Ensures disjointness from `forbidden` and sign-matching from F_row in {+1,-1}.
        """
        n = self._INPUT_DIM
        plus: Set[int] = set()
        minus: Set[int] = set()

        # Collect positions by sign
        # Iterate deterministically over a cyclic stride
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

        # If still short (rare), fill by linear scan respecting sign and forbidden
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

    def _balanced_dot(self, x: np.ndarray, plus: Set[int], minus: Set[int]) -> float:
        """Compute <w, x> where w_i in {+1, -1, 0} by sparse accumulation."""
        s_plus = float(np.sum(x[list(plus)]) if plus else 0.0)
        s_minus = float(np.sum(x[list(minus)]) if minus else 0.0)
        return s_plus - s_minus
