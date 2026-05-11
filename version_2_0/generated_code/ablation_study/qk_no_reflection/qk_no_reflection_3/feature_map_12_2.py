import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple, Optional


class CHEDDSUTriCZGrayAlignFeatureMap(BaseFeatureMap):
    """CHED-DSU-TriCZ-GrayAlign feature map.

    Coherent-Head Echo with DSU Paley-128, Gray/Shuffle alignment, and complemented axis masks.

    - Linear encoding angles with fixed constants: gamma=pi (Z), eta=pi/2 (X/Y).
    - Coherent heads prepared on ancilla qubits; per-head encoders are multi-controlled by ancillas;
      entangler is shared and uncontrolled.
    - DSU ledger: sign-balanced sparse supports from rows of a Sylvester Hadamard-128 pruned to 80 columns.
    - Echo ordering per layer: Half-A → entangler → Half-B.
    - Degree-2 CZ per layer: ring + (distance-2 on even layers, far-Δ on odd layers) with duplicate suppression.
    - π_l logical wire permutations alternate perfect shuffle, inverse shuffle, Gray-order, rotations,
      with periodic bit-reversal.
    - Complemented axis masks: Half-A uses chi_h, Half-B uses its complement.

    Args:
        n_qubits (int): total number of qubits (data + ancillas)
        ancillas (Optional[int], default=None): number of ancilla qubits for coherent heads.
            If None, a heuristic is used (prefers 2 for >=8 data-capable qubits). Ensures at least 2 data wires.
        fanin (int, default=6): DSU sparse fan-in m per slot (rounded to the nearest even >=2).
        layers (Optional[int], default=None): number of layers L. If None, L = ceil(80 / (2Q)).
    """

    # fixed encoding strengths
    _GAMMA_Z: float = np.pi
    _ETA_XY: float = np.pi / 2.0

    def __init__(self, n_qubits: int, ancillas: Optional[int] = None, fanin: int = 6, layers: Optional[int] = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # choose ancillas: prefer 2 when enough total qubits, else reduce ensuring Q >= 2
        if ancillas is None:
            if n_qubits >= 8:
                ancillas = 2
            elif n_qubits >= 6:
                ancillas = 1
            else:
                ancillas = 0
        ancillas = max(0, int(ancillas))
        while ancillas > 0 and (n_qubits - ancillas) < 2:
            ancillas -= 1
        self.n_anc: int = ancillas
        self.Q: int = n_qubits - self.n_anc

        # DSU fan-in (even, >=2)
        self.m_fan: int = int(max(2, fanin))
        if self.m_fan % 2 != 0:
            self.m_fan += 1

        # layers
        if layers is None:
            self.L: int = int(np.maximum(1, int(np.ceil(80.0 / (2.0 * max(1, self.Q))))))
        else:
            self.L = int(max(1, layers))

        # wire allocation: data first, ancillas last
        self.data_wires: List[int] = list(range(self.Q))
        self.anc_wires: List[int] = list(range(self.Q, self.n_qubits))
        self.H_heads: int = 1 << self.n_anc

        # Precompute Paley/Sylvester-like F matrix (128 x 80, entries in {+1, -1})
        self._F: np.ndarray = self._build_F_matrix()

        # Base axis mask from an m-sequence (fallback to alternating)
        self._axis_base_mask: List[int] = self._build_axis_mask(self.Q)

        # Precompute π_l permutations (Gray/Shuffle with periodic bit-reversal)
        self._pi_layers: List[List[int]] = [self._pi_for_layer(l) for l in range(self.L)]

        # Precompute DSU ledger mapping (half, axis, h, l, q) -> list of (feature_index, sign)
        self._ledger: Dict[Tuple[str, str, int, int, int], List[Tuple[int, int]]] = self._make_ledger()

        # Far entangler primitive base
        self._far_g: int = self._choose_far_base(self.Q)

    # ============================
    # Feature-map circuit
    # ============================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map. Input x in R^{80}, entries in [0,1]."""
        x = np.asarray(x, dtype=float).reshape(-1)

        # Initialize data qubits into superposition
        for w in self.data_wires:
            qml.Hadamard(wires=w)

        # Prepare coherent heads on ancillas with Hadamards (no further ancilla ops)
        if self.n_anc > 0:
            for a in self.anc_wires:
                qml.Hadamard(wires=a)

        # Per-layer echo with shared entangler
        for l in range(self.L):
            pi = self._pi_layers[l]

            # Half-A: per-head controlled encoders
            for h in range(self.H_heads):
                def half_A_block(h_idx: int = h, layer: int = l):
                    for q in range(self.Q):
                        w_phys = pi[q]
                        # R_{chi} then RZ
                        phi_A = self._angle_from_slot(half='A', axis='XY', h=h_idx, l=layer, q=q, x=x)
                        if self._axis_bit(h_idx, q) == 1:
                            qml.RX(phi=phi_A, wires=w_phys)
                        else:
                            qml.RY(phi=phi_A, wires=w_phys)
                        theta_A = self._angle_from_slot(half='A', axis='Z', h=h_idx, l=layer, q=q, x=x)
                        qml.RZ(phi=theta_A, wires=w_phys)

                if self.n_anc > 0:
                    ctrl_vals = self._head_bits(h)
                    qml.ctrl(half_A_block, control=self.anc_wires, control_values=ctrl_vals)()
                else:
                    half_A_block()

            # Shared commuting entangler
            self._apply_entangler(layer=l, pi=pi)

            # Half-B: per-head controlled encoders with complemented axis mask
            for h in range(self.H_heads):
                def half_B_block(h_idx: int = h, layer: int = l):
                    for q in range(self.Q):
                        w_phys = pi[q]
                        # RZ then R_{chi complement}
                        theta_B = self._angle_from_slot(half='B', axis='Z', h=h_idx, l=layer, q=q, x=x)
                        qml.RZ(phi=theta_B, wires=w_phys)
                        phi_B = self._angle_from_slot(half='B', axis='XY', h=h_idx, l=layer, q=q, x=x)
                        bit = self._axis_bit(h_idx, q)
                        bit_comp = 1 - bit
                        if bit_comp == 1:
                            qml.RX(phi=phi_B, wires=w_phys)
                        else:
                            qml.RY(phi=phi_B, wires=w_phys)

                if self.n_anc > 0:
                    ctrl_vals = self._head_bits(h)
                    qml.ctrl(half_B_block, control=self.anc_wires, control_values=ctrl_vals)()
                else:
                    half_B_block()

    # ============================
    # Precomputation helpers
    # ============================
    def _build_F_matrix(self) -> np.ndarray:
        """Construct a deterministic 128x80 ±1 matrix from Sylvester Hadamard-128.
        Select 80 columns via a low-discrepancy stride to reduce coherence.
        """
        H = self._sylvester_hadamard(128)
        cols: List[int] = []
        stride = 17  # coprime with 128
        c = 1
        while len(cols) < 80:
            idx = (c * stride) % 128
            if idx not in cols:
                cols.append(idx)
            c += 1
        F = H[:, cols]
        return F.astype(int)

    def _sylvester_hadamard(self, n: int) -> np.ndarray:
        assert n > 0 and ((n & (n - 1)) == 0), "Order must be power of 2"
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _build_axis_mask(self, length: int) -> List[int]:
        """Build base RX/RY mask using an m-sequence; fallback to alternating pattern."""
        if length <= 0:
            return []
        taps_table = {
            3: (3, 2),
            4: (4, 3),
            5: (5, 3),
            6: (6, 5),
            7: (7, 6),
            8: (8, 6, 5, 4),
            9: (9, 5),
            10: (10, 7),
            11: (11, 9),
            12: (12, 11, 10, 4),
            13: (13, 12, 11, 8),
            14: (14, 13, 12, 2),
            15: (15, 14),
            16: (16, 14, 13, 11),
        }
        k = 3
        while (2 ** k - 1) < length and k < 16:
            k += 1
        if k not in taps_table:
            return [(i % 2) for i in range(length)]
        taps = taps_table[k]
        state = [1] * k
        seq: List[int] = []
        period = 2 ** k - 1
        for _ in range(period):
            bit = state[-1]
            seq.append(bit)
            fb = 0
            for t in taps:
                fb ^= state[-t]
            state = [fb] + state[:-1]
        out = [seq[i % len(seq)] for i in range(length)]
        return out

    def _pi_for_layer(self, l: int) -> List[int]:
        """Compute π_l permutation over data wires using Gray/Shuffle schedule with periodic bit-reversal."""
        Q = self.Q
        base = list(range(Q))
        if Q <= 1:
            return [self.data_wires[i] for i in base]

        def riffle(lst: List[int]) -> List[int]:
            n = len(lst)
            h = n // 2
            left = lst[:h]
            right = lst[h:]
            out: List[int] = []
            for i in range(max(len(left), len(right))):
                if i < len(left):
                    out.append(left[i])
                if i < len(right):
                    out.append(right[i])
            return out

        def inv_riffle(lst: List[int]) -> List[int]:
            # inverse of riffle: de-interleave even/odd positions
            even = lst[0::2]
            odd = lst[1::2]
            return even + odd

        def gray_key(i: int) -> int:
            return i ^ (i >> 1)

        def bit_reverse_key(i: int, bits: int) -> int:
            r = 0
            for _ in range(bits):
                r = (r << 1) | (i & 1)
                i >>= 1
            return r

        # schedule: every 6th layer use bit-reversal; otherwise cycle through riffle, inv_riffle, gray-order, rotation
        if (l % 6) == 5:
            bits = int(np.ceil(np.log2(max(2, Q))))
            order = sorted(base, key=lambda i: bit_reverse_key(i, bits))
        else:
            s = l % 4
            if s == 0:
                order = riffle(base)
            elif s == 1:
                order = inv_riffle(base)
            elif s == 2:
                order = sorted(base, key=lambda i: gray_key(i))
            else:
                # layer-dependent rotation to diversify endpoints
                r = l % Q
                order = base[r:] + base[:r]
        # map logical to physical wires
        return [self.data_wires[i] for i in order]

    def _make_ledger(self) -> Dict[Tuple[str, str, int, int, int], List[Tuple[int, int]]]:
        """Create DSU ledger mapping (half, axis, h, l, q) -> list of (feature_index, sign)."""
        ledger: Dict[Tuple[str, str, int, int, int], List[Tuple[int, int]]] = {}

        def row_for(counter: int, start: int, step: int) -> int:
            return (start + step * counter) % 128

        startZ, stepZ = 23, 37  # both coprime with 128
        startX, stepX = 59, 41
        cntZ = 0
        cntX = 0

        used_feat: Dict[Tuple[int, int, int, str], set] = {}

        for h in range(self.H_heads):
            for l in range(self.L):
                for q in range(self.Q):
                    for axis in ('Z', 'XY'):
                        key_base = (h, l, q, axis)
                        used_feat[key_base] = set()
                        for half in ('A', 'B'):
                            if axis == 'Z':
                                r = row_for(cntZ, startZ, stepZ)
                                cntZ += 1
                            else:
                                r = row_for(cntX, startX, stepX)
                                cntX += 1
                            row = self._F[r]
                            plus_pos = [i for i in range(80) if row[i] > 0]
                            minus_pos = [i for i in range(80) if row[i] < 0]

                            slot_id = (
                                ((h * self.L + l) * self.Q + q) * 2 + (0 if axis == 'Z' else 1)
                            )
                            stride = self._coprime_stride(slot_id)

                            picks_plus = self._latin_pick(
                                pool=plus_pos,
                                need=self.m_fan // 2,
                                stride=stride,
                                offset=(7 * slot_id + 3) % max(1, len(plus_pos)),
                                forbidden=used_feat[key_base],
                            )
                            picks_minus = self._latin_pick(
                                pool=minus_pos,
                                need=self.m_fan // 2,
                                stride=stride,
                                offset=(11 * slot_id + 5) % max(1, len(minus_pos)),
                                forbidden=used_feat[key_base],
                            )

                            if half == 'A':
                                used_feat[key_base].update(picks_plus)
                                used_feat[key_base].update(picks_minus)

                            weights: List[Tuple[int, int]] = []
                            for idx in picks_plus:
                                weights.append((int(idx), +1))
                            for idx in picks_minus:
                                weights.append((int(idx), -1))
                            ledger[(half, axis, h, l, q)] = weights
        return ledger

    def _coprime_stride(self, slot_id: int) -> int:
        """Choose stride a with gcd(a,80)=1 deterministically from slot_id."""
        a = (slot_id * 9 + 1) % 80
        if a == 0:
            a = 1
        while np.gcd(a, 80) != 1:
            a = (a + 1) % 80
            if a == 0:
                a = 1
        return int(a)

    def _latin_pick(self, pool: List[int], need: int, stride: int, offset: int, forbidden: set) -> List[int]:
        """Pick 'need' distinct indices from pool using stride, skipping forbidden; fallback to fill."""
        if need <= 0 or len(pool) == 0:
            return []
        picks: List[int] = []
        n = len(pool)
        pos = offset % n
        visited = 0
        while len(picks) < need and visited < 2 * n:
            cand = pool[pos]
            if cand not in forbidden and cand not in picks:
                picks.append(cand)
            pos = (pos + stride) % n
            visited += 1
        if len(picks) < need:
            for cand in pool:
                if cand not in forbidden and cand not in picks:
                    picks.append(cand)
                if len(picks) >= need:
                    break
        return picks[:need]

    def _choose_far_base(self, Q: int) -> int:
        """Choose base g for far-Δ orbit. Use primitive root for prime Q; otherwise a small coprime base."""
        if Q < 3:
            return 1
        if self._is_prime(Q):
            phi = Q - 1
            factors = self._prime_factors(phi)
            for g in range(2, Q):
                if all(pow(g, phi // p, Q) != 1 for p in factors):
                    return g
        for g in [3, 5, 7, 11, 13, 17, 19]:
            if np.gcd(g, Q) == 1:
                return g
        return 1

    def _is_prime(self, n: int) -> bool:
        if n <= 1:
            return False
        if n <= 3:
            return True
        if n % 2 == 0 or n % 3 == 0:
            return False
        i = 5
        while i * i <= n:
            if n % i == 0 or n % (i + 2) == 0:
                return False
            i += 6
        return True

    def _prime_factors(self, n: int) -> List[int]:
        factors: List[int] = []
        d = 2
        m = n
        while d * d <= m:
            if m % d == 0:
                factors.append(d)
                while m % d == 0:
                    m //= d
            d += 1
        if m > 1:
            factors.append(m)
        return factors

    # ============================
    # Angle, axis, entangler helpers
    # ============================
    def _angle_from_slot(self, half: str, axis: str, h: int, l: int, q: int, x: np.ndarray) -> float:
        """Compute rotation angle for a given slot using precomputed weights with L1 normalization."""
        weights = self._ledger[(half, axis, h, l, q)]
        if not weights:
            return 0.0
        s = 0.0
        for idx, sign in weights:
            s += float(sign) * float(x[idx])
        s /= float(self.m_fan)
        if axis == 'Z':
            return (self._GAMMA_Z / 2.0) * s
        else:
            return (self._ETA_XY / 2.0) * s

    def _axis_bit(self, h: int, q: int) -> int:
        """Head-orthogonal axis mask bit χ_h(q) = χ_0((q + h) mod Q)."""
        if self.Q == 0:
            return 0
        return int(self._axis_base_mask[(q + h) % self.Q])

    def _apply_entangler(self, layer: int, pi: List[int]) -> None:
        """Apply degree-2 commuting CZ entangler: ring + (d2 or far-Δ), with duplicate suppression."""
        Q = self.Q
        if Q < 2:
            return
        pairs_set = set()
        # ring matching (disjoint), orientation flips with layer parity
        start_ring = layer % 2
        for i in range(start_ring, Q, 2):
            j = (i + 1) % Q
            a, b = sorted((i, j))
            pairs_set.add((a, b))
        # second matching
        start2 = (layer + 1) % 2
        if layer % 2 == 0:
            delta = 2 % Q
        else:
            k = layer + 1
            delta = pow(max(1, self._far_g), k, Q)
            bad = {0 % Q, 1 % Q, 2 % Q, (-1) % Q, (-2) % Q}
            tries = 0
            while delta in bad and tries < Q:
                k += 1
                delta = pow(max(1, self._far_g), k, Q)
                tries += 1
            if delta == 0:
                delta = 3 % Q
        for i in range(start2, Q, 2):
            j = (i + delta) % Q
            if i == j:
                continue
            a, b = sorted((i, j))
            pairs_set.add((a, b))
        # apply CZs on physical wires via pi mapping
        for i, j in sorted(pairs_set):
            qml.CZ(wires=[pi[i], pi[j]])

    # ============================
    # Utilities
    # ============================
    def _head_bits(self, h: int) -> List[bool]:
        """Boolean control pattern for head index h over ancilla wires (LSB-first)."""
        return [bool((h >> k) & 1) for k in range(self.n_anc)]
