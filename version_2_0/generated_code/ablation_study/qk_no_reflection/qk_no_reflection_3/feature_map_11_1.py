import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class HCHEchoCZ2TriPH128CorrFeatureMap(BaseFeatureMap):
    """H-CH-Echo-CZ2Tri-PH128-Corr feature map.

    Corrected coherent-head echo with degree-2 CZ tri-cycle and Paley-128 alignment.
    Implements strictly linear data angles, axis-decoupled uploads, and a qubit-agnostic
    schedule that uses all 80 PCA dimensions.

    The kernel induced by this feature map is K(x, z) = |<Phi(z) | Phi(x)>|^2.

    Args:
        n_qubits (int): number of device qubits
        layers (int, optional): echo-encoding depth. If None, set to ceil(80/(2*Qw)).
        fanin_m (int, optional): L1 fan-in per slot (even, small). Default 6.
        gamma (float, optional): Z-axis scaling. Default pi.
        eta (float, optional): X/Y-axis scaling. Default pi/2.
        ancilla_qubits (int, optional): number of ancilla head qubits. Default 0.

    Notes:
        - No trainable parameters are used.
        - The implementation is dynamic in the number of qubits and avoids measurements.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int | None = None,
        fanin_m: int = 6,
        gamma: float = math.pi,
        eta: float = math.pi / 2.0,
        ancilla_qubits: int = 0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # working/ancilla allocation
        self.ancilla_qubits: int = max(0, int(ancilla_qubits))
        if self.ancilla_qubits >= self.n_qubits:
            # ensure at least one working qubit
            self.ancilla_qubits = 0
        self.Qw: int = self.n_qubits - self.ancilla_qubits  # working data wires

        # depth (coverage discipline L = ceil(80/(2Qw)))
        self.layers: int = int(layers) if layers is not None else max(1, math.ceil(80 / max(1, 2 * self.Qw)))

        # linear angle scales and fan-in
        self.fanin_m: int = int(fanin_m)
        if self.fanin_m <= 0:
            self.fanin_m = 6
        if self.fanin_m % 2 == 1:
            self.fanin_m += 1  # enforce even for balanced +/-
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)

        # Paley-128 Walsh-Hadamard sign matrix (rows=128, cols=80)
        self._F: np.ndarray = self._paley_walsh_matrix(rows=128, cols=80)

        # strides coprime with 80 for Latin scheduling
        self._latin_strides: List[int] = [a for a in range(3, 80, 2) if math.gcd(a, 80) == 1]
        if len(self._latin_strides) == 0:
            self._latin_strides = [7]

        # permutation stride for logical reindexing (coprime with Qw)
        self._perm_stride: int = self._choose_coprime_stride(self.Qw)
        self._perm_offset_step: int = 1  # small logical offset per layer

        # m-sequence for axis mask {X,Y}
        self._axis_mask_seq: List[int] = self._m_sequence(max(2, self.Qw))  # sequence of 0/1

    # ========================
    # Core circuit definition
    # ========================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is decomposed into 80 PCA features in [0, 1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # safety
        if x is None:
            return
        x = np.asarray(x)
        if x.ndim != 1 or x.shape[0] != 80:
            raise ValueError("Input x must be shape (80,)")
        if self.Qw <= 0:
            return

        data_wires = list(range(self.Qw))
        anc_wires = list(range(self.Qw, self.n_qubits)) if self.ancilla_qubits > 0 else []

        # Hadamard priming on data wires (and ancillas if present)
        for w in data_wires:
            qml.H(wires=w)
        for w in anc_wires:
            qml.H(wires=w)

        # per-layer operations
        for l in range(self.layers):
            # logical permutation pi_l (applied consistently)
            perm = self._perm_for_layer(self.Qw, l)

            # entangler edges prepared on permuted indices
            ring_pairs = self._ring_matching(self.Qw, orientation=(l % 2))
            if self.Qw % 2 == 0:
                # even number of qubits: two 1-factors per layer
                if l % 2 == 0:
                    # prefer distance-2 like (use nearest odd coprime to approximate when needed)
                    d2 = 2
                    if math.gcd(d2, self.Qw) != 1:
                        # choose closest odd coprime offset
                        d2 = self._nearest_coprime_offset(self.Qw, target=2)
                    second_pairs = self._offset_matching(self.Qw, d=d2)
                else:
                    # far matching using low-discrepancy coprime offsets
                    far_d = self._far_offset(self.Qw, layer_index=l)
                    second_pairs = self._offset_matching(self.Qw, d=far_d)
            else:
                # odd Qw: use ring; second matching is near-perfect (may leave one idle)
                if l % 2 == 0:
                    second_pairs = self._offset_matching(self.Qw, d=2)
                else:
                    second_pairs = self._offset_matching(self.Qw, d=self._nearest_coprime_offset(self.Qw, target=self.Qw // 2 or 1))

            # Encoder Half A: per-qubit RZ then R_{chi}
            for q_log in range(self.Qw):
                w = perm[q_log]
                # independent rows/supports per axis and half
                used_Z: set[int] = set()
                used_XY: set[int] = set()
                # Latin parameters vary per slot
                a_ZA, b_ZA, r_ZA = self._slot_params(layer=l, q=q_log, axis_code=0, half_code=0)
                a_XYA, b_XYA, r_XYA = self._slot_params(layer=l, q=q_log, axis_code=1, half_code=0)
                # build linear forms with sign-balanced supports (A half)
                sZA = self._linear_form(x=x, F=self._F, row=r_ZA, m=self.fanin_m, a=a_ZA, b=b_ZA, used=used_Z)
                sXYA = self._linear_form(x=x, F=self._F, row=r_XYA, m=self.fanin_m, a=a_XYA, b=b_XYA, used=used_XY)
                theta_A = (self.gamma * 0.5) * (sZA / float(self.fanin_m))
                phi_A = (self.eta * 0.5) * (sXYA / float(self.fanin_m))
                # apply encoders in corrected half-ordering
                qml.RZ(phi=theta_A, wires=w)
                gate_cls = self._axis_gate(q_index=q_log, head_index=0)
                gate_cls(phi=phi_A, wires=w)

            # Degree-2 commuting entangler on permuted wires
            for i, j in ring_pairs:
                qml.CZ(wires=[perm[i], perm[j]])
            for i, j in second_pairs:
                # avoid double-adding same pair as ring (harmless for CZ, but keep schedule lean)
                if {i, j} not in ({u, v} for (u, v) in ring_pairs):
                    qml.CZ(wires=[perm[i], perm[j]])

            # Encoder Half B: per-qubit R_{chi} then RZ
            for q_log in range(self.Qw):
                w = perm[q_log]
                used_Z: set[int] = set()
                used_XY: set[int] = set()
                # shift offsets to keep halves disjoint
                a_ZB, b_ZB, r_ZB = self._slot_params(layer=l, q=q_log, axis_code=0, half_code=1)
                a_XYB, b_XYB, r_XYB = self._slot_params(layer=l, q=q_log, axis_code=1, half_code=1)
                sXYB = self._linear_form(x=x, F=self._F, row=r_XYB, m=self.fanin_m, a=a_XYB, b=b_XYB, used=used_XY)
                sZB = self._linear_form(x=x, F=self._F, row=r_ZB, m=self.fanin_m, a=a_ZB, b=b_ZB, used=used_Z)
                phi_B = (self.eta * 0.5) * (sXYB / float(self.fanin_m))
                theta_B = (self.gamma * 0.5) * (sZB / float(self.fanin_m))
                gate_cls = self._axis_gate(q_index=q_log, head_index=0)
                gate_cls(phi=phi_B, wires=w)
                qml.RZ(phi=theta_B, wires=w)

    # ========================
    # Helpers
    # ========================
    def _slot_params(self, layer: int, q: int, axis_code: int, half_code: int) -> Tuple[int, int, int]:
        """Deterministic Latin parameters and Paley row index for a slot.

        axis_code: 0->Z, 1->XY; half_code: 0->A, 1->B
        Returns (a, b, r)
        """
        # stride selection (coprime with 80)
        sidx = (13 * layer + 7 * q + 3 * axis_code + half_code) % len(self._latin_strides)
        a = self._latin_strides[sidx]
        # offset in [0,79]
        b = (11 * layer + 17 * q + 5 * axis_code + 2 * half_code) % 80
        # Paley row (0..127), minimize reuse by mixing indices
        r = (29 * layer + 37 * q + 19 * axis_code + 23 * half_code) % 128
        return a, b, r

    def _axis_gate(self, q_index: int, head_index: int) -> type[qml.operation.Operation]:
        """Return RX or RY class per axis mask chi_h(q)."""
        seq = self._axis_mask_seq
        Ls = len(seq)
        bit = seq[(q_index + head_index) % Ls]
        return qml.RX if bit == 0 else qml.RY

    def _linear_form(
        self,
        x: np.ndarray,
        F: np.ndarray,
        row: int,
        m: int,
        a: int,
        b: int,
        used: set,
    ) -> float:
        """Sign-balanced sparse linear form <w, x> with ||w||_1=m, w in {+1,-1,0}^80.
        Disjointly selects m/2 indices with + sign and m/2 with - sign from Paley row.
        Avoids indices present in 'used'. Returns sum_{+} x[i] - sum_{-} x[i].
        """
        half = m // 2
        plus_sum = 0.0
        minus_sum = 0.0
        cols = F.shape[1]
        # ensure deterministic, bounded search
        t = 0
        plus_needed = half
        minus_needed = half
        # Use two phase offsets to diversify
        b_plus = b
        b_minus = (b + a) % cols
        # collect plus
        while plus_needed > 0 and t < cols * 4:
            idx = (b_plus + t * a) % cols
            if idx not in used and F[row, idx] > 0:
                used.add(idx)
                plus_sum += float(x[idx])
                plus_needed -= 1
            t += 1
        # reset t for minus collection
        t = 0
        while minus_needed > 0 and t < cols * 4:
            idx = (b_minus + t * a) % cols
            if idx not in used and F[row, idx] < 0:
                used.add(idx)
                minus_sum += float(x[idx])
                minus_needed -= 1
            t += 1
        # fallback: if not enough signs available due to constraints, fill greedily ignoring sign
        t = 0
        while (plus_needed > 0 or minus_needed > 0) and t < cols * 4:
            idx = (b + t * a) % cols
            if idx not in used:
                used.add(idx)
                if plus_needed >= minus_needed:
                    plus_sum += float(x[idx])
                    plus_needed -= 1
                else:
                    minus_sum += float(x[idx])
                    minus_needed -= 1
            t += 1
        return plus_sum - minus_sum

    def _perm_for_layer(self, Q: int, l: int) -> List[int]:
        if Q <= 1:
            return [0] if Q == 1 else []
        s = self._perm_stride
        b = (l * self._perm_offset_step) % Q
        return [int((b + i * s) % Q) for i in range(Q)]

    def _ring_matching(self, Q: int, orientation: int = 0) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if Q < 2:
            return pairs
        start = orientation % 2
        for i in range(start, Q - 1, 2):
            pairs.append((i, i + 1))
        if Q % 2 == 0:
            return pairs
        # odd Q: near-perfect matching (last qubit idle)
        return pairs

    def _offset_matching(self, Q: int, d: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if Q < 2:
            return pairs
        d = d % Q if Q > 0 else 0
        if d == 0:
            d = 1
        if Q % 2 == 0 and math.gcd(d, Q) == 1:
            # perfect matching: even sources map to distinct odd targets
            for i in range(0, Q, 2):
                pairs.append((i, (i + d) % Q))
            return pairs
        # fallback near-perfect for non-coprime or odd Q
        used = set()
        for i in range(Q):
            j = (i + d) % Q
            if i in used or j in used or i == j:
                continue
            pairs.append((i, j))
            used.add(i)
            used.add(j)
        return pairs

    def _far_offset(self, Q: int, layer_index: int) -> int:
        if Q <= 2:
            return 1
        # build a small low-discrepancy set of coprime offsets (exclude 1 and Q-1 to avoid ring duplicates)
        offs = [k for k in range(2, Q) if math.gcd(k, Q) == 1 and k not in (1, Q - 1)]
        if len(offs) == 0:
            return 1
        # cycle using a primitive-like step
        idx = (layer_index * 3) % len(offs)
        return offs[idx]

    def _choose_coprime_stride(self, Q: int) -> int:
        if Q <= 1:
            return 1
        for s in [3, 5, 7, 9, 11, 13, 17, 19]:
            if math.gcd(s, Q) == 1:
                return s
        # fallback
        for s in range(2, Q):
            if math.gcd(s, Q) == 1:
                return s
        return 1

    def _nearest_coprime_offset(self, Q: int, target: int) -> int:
        if Q <= 1:
            return 1
        best = None
        best_dist = 10**9
        for k in range(1, Q):
            if math.gcd(k, Q) == 1:
                d = abs(k - target)
                if d < best_dist:
                    best_dist = d
                    best = k
        return best if best is not None else 1

    def _paley_walsh_matrix(self, rows: int = 128, cols: int = 80) -> np.ndarray:
        """Generate Paley-ordered Walsh-Hadamard rows x cols with entries in {+1, -1}."""
        n = 1
        while n < rows:
            n *= 2
        if n != rows:
            # enforce power-of-two rows; then trim if needed
            rows = n
        F = np.empty((rows, cols), dtype=int)
        for r in range(rows):
            g = r ^ (r >> 1)  # Gray code for Paley (sequency) order
            for c in range(cols):
                # parity of bitwise AND between Gray-coded row and column index
                parity = self._popcount(g & c) & 1
                F[r, c] = -1 if parity else 1
        return F[:rows, :cols]

    @staticmethod
    def _popcount(x: int) -> int:
        return int(bin(x).count("1"))

    def _m_sequence(self, length_target: int) -> List[int]:
        """Generate a maximal-length LFSR sequence mapped to {0,1} with period >= length_target.
        Uses primitive polynomials for n up to 12; falls back to simple toggling if needed.
        """
        # choose register size k with 2^k - 1 >= length_target
        k = 2
        while (2**k - 1) < max(3, length_target):
            k += 1
        taps_dict = {
            2: [2, 1],
            3: [3, 2],
            4: [4, 1],
            5: [5, 2],
            6: [6, 1],
            7: [7, 1],
            8: [8, 6, 5, 4],
            9: [9, 4],
            10: [10, 3],
            11: [11, 2],
            12: [12, 6, 4, 1],
        }
        taps = taps_dict.get(k, [k, 1])
        # LFSR initial state (nonzero)
        state = (1 << k) - 1
        period = 2**k - 1
        seq: List[int] = []
        for _ in range(period):
            # output bit (e.g., LSB)
            out = state & 1
            seq.append(out)
            # compute feedback bit as XOR of tapped bits
            fb = 0
            for t in taps:
                fb ^= (state >> (t - 1)) & 1
            state = (state >> 1) | (fb << (k - 1))
        return seq if len(seq) > 0 else [0, 1, 0]
