import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple, Dict, Set


class HCHEchoCZ2TriPH128DSUPlusFeatureMap(BaseFeatureMap):
    """H-CH-Echo-CZ2Tri-PH128-DSU+ feature map.

    Coherent heads with corrected echo, degree-2 CZ tri-cycle, and constructive uniformization (DSU+).
    - Strictly linear data angles with fixed scales (gamma=pi, eta=pi/2)
    - Paley-128 sign-balanced uploads with DSU+ schedules and axis decoupling
    - Corrected echo halves (A/B) and aligned permutation across encoders and entanglers
    - Degree-2 commuting CZ union per layer (ring + distance-2 / far)

    Args:
        n_qubits (int): number of qubits on the device (total = data + ancilla)
        layers (int | None): circuit depth; if None, L = ceil(80 / (2*Qw))
        fanin_m (int): L1 fan-in per slot (even). Default 6.
        gamma (float): Z-angle scaling (default pi)
        eta (float): X/RY-angle scaling (default pi/2)
        ancilla_qubits (int): number of ancilla head qubits used for coherent head control. Default 0.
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

        # allocate ancilla coherently if requested
        self.ancilla_qubits: int = max(0, int(ancilla_qubits))
        if self.ancilla_qubits >= self.n_qubits:
            self.ancilla_qubits = 0
        self.Qw: int = self.n_qubits - self.ancilla_qubits  # working data wires

        # coverage discipline: L = ceil(80/(2Qw)) if not set
        self.layers: int = int(layers) if layers is not None else max(1, math.ceil(80 / max(1, 2 * self.Qw)))

        # encoding scales and fan-in
        self.fanin_m: int = int(fanin_m)
        if self.fanin_m <= 0:
            self.fanin_m = 6
        if self.fanin_m % 2 == 1:
            self.fanin_m += 1  # enforce even
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)

        # Paley-128 Walsh-Hadamard sign matrix (rows=128, cols=80)
        self._F: np.ndarray = self._paley_walsh_matrix(rows=128, cols=80)

        # Latin strides coprime with 80 (avoid 2,5 multiples)
        self._latin_strides: List[int] = [a for a in range(1, 80, 2) if math.gcd(a, 80) == 1]
        if not self._latin_strides:
            self._latin_strides = [7]

        # logical permutation parameters (coprime with Qw)
        self._perm_stride: int = self._choose_coprime_stride(self.Qw)
        self._perm_offset_step: int = 1

        # m-sequence axis mask mapped to {RX, RY}
        self._axis_mask_seq: List[int] = self._m_sequence(max(2, self.Qw))

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data, decomposed into 80 PCA features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            return
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.shape[0] != 80:
            raise ValueError("Input x must be shape (80,)")
        if self.Qw <= 0:
            return

        data_wires = list(range(self.Qw))
        anc_wires = list(range(self.Qw, self.n_qubits)) if self.ancilla_qubits > 0 else []

        # Hadamard priming
        for w in data_wires:
            qml.H(wires=w)
        for w in anc_wires:
            qml.H(wires=w)

        # DSU+ usage counters per axis and sign
        counts_Z_plus: List[int] = [0] * 80
        counts_Z_minus: List[int] = [0] * 80
        counts_XY_plus: List[int] = [0] * 80
        counts_XY_minus: List[int] = [0] * 80
        # slot-wise A/B disjointness storages
        used_A_Z: Dict[Tuple[int, int], Set[int]] = {}
        used_A_XY: Dict[Tuple[int, int], Set[int]] = {}

        for l in range(self.layers):
            perm = self._perm_for_layer(self.Qw, l)

            # entangler edge sets on logical indices
            ring_pairs = self._ring_matching(self.Qw, orientation=(l % 2))
            if self.Qw % 2 == 0:
                if l % 2 == 0:
                    # distance-2 (or nearest coprime to 2) matching
                    d2 = 2 if math.gcd(2, self.Qw) == 1 else self._nearest_coprime_offset(self.Qw, target=2)
                    second_pairs = self._offset_matching(self.Qw, d=d2)
                else:
                    # far coprime offset sequence
                    far_d = self._far_offset(self.Qw, layer_index=l)
                    second_pairs = self._offset_matching(self.Qw, d=far_d)
            else:
                # odd Qw fallback
                second_pairs = self._offset_matching(self.Qw, d=2 if l % 2 == 0 else self._nearest_coprime_offset(self.Qw, target=max(1, self.Qw // 2)))

            # choose ancilla control for this layer (shared entangler remains uncontrolled)
            ctrl = anc_wires[l % self.ancilla_qubits] if self.ancilla_qubits > 0 else None

            # Half A: RZ then R_{chi}
            for q_log in range(self.Qw):
                w = perm[q_log]
                # independent rows/supports for Z and XY within the half
                a_ZA, b_ZA, r_ZA = self._slot_params(layer=l, q=q_log, axis_code=0, half_code=0)
                a_XYA, b_XYA, r_XYA = self._slot_params(layer=l, q=q_log, axis_code=1, half_code=0)
                # prevent overlap between Z and XY for this wire/half
                used_slot_halfA: Set[int] = set()
                # DSU+ balanced sparse linear forms
                sZA, selZA = self._linear_form_dsuplus(
                    x=x,
                    F=self._F,
                    row=r_ZA,
                    m=self.fanin_m,
                    a=a_ZA,
                    b=b_ZA,
                    counts_plus=counts_Z_plus,
                    counts_minus=counts_Z_minus,
                    used_slot=used_slot_halfA,
                    exclude=None,
                )
                used_slot_halfA.update(selZA)
                sXYA, selXYA = self._linear_form_dsuplus(
                    x=x,
                    F=self._F,
                    row=r_XYA,
                    m=self.fanin_m,
                    a=a_XYA,
                    b=b_XYA,
                    counts_plus=counts_XY_plus,
                    counts_minus=counts_XY_minus,
                    used_slot=used_slot_halfA,
                    exclude=None,
                )
                used_slot_halfA.update(selXYA)
                # store A-half selections to enforce A/B disjointness per slot
                used_A_Z[(l, q_log)] = set(selZA)
                used_A_XY[(l, q_log)] = set(selXYA)

                theta_A = (self.gamma * 0.5) * (sZA / float(self.fanin_m))
                phi_A = (self.eta * 0.5) * (sXYA / float(self.fanin_m))

                # apply encoders (controlled by ancilla if provided)
                if ctrl is None:
                    qml.RZ(phi=theta_A, wires=w)
                else:
                    qml.CRZ(phi=theta_A, wires=[ctrl, w])
                axis_gate = self._axis_gate(q_index=q_log, head_index=0)
                if axis_gate is qml.RX:
                    if ctrl is None:
                        qml.RX(phi=phi_A, wires=w)
                    else:
                        qml.CRX(phi=phi_A, wires=[ctrl, w])
                else:
                    if ctrl is None:
                        qml.RY(phi=phi_A, wires=w)
                    else:
                        qml.CRY(phi=phi_A, wires=[ctrl, w])

            # commuting entangler (degree-2 union)
            for i, j in ring_pairs:
                qml.CZ(wires=[perm[i], perm[j]])
            # avoid duplicate pairs
            ring_set = {tuple(sorted(p)) for p in ring_pairs}
            for i, j in second_pairs:
                if tuple(sorted((i, j))) not in ring_set:
                    qml.CZ(wires=[perm[i], perm[j]])

            # Half B: R_{chi} then RZ, disjoint from Half A per-slot
            for q_log in range(self.Qw):
                w = perm[q_log]
                a_ZB, b_ZB, r_ZB = self._slot_params(layer=l, q=q_log, axis_code=0, half_code=1)
                a_XYB, b_XYB, r_XYB = self._slot_params(layer=l, q=q_log, axis_code=1, half_code=1)
                used_slot_halfB: Set[int] = set()
                # enforce A/B disjointness per slot
                exclZ = used_A_Z.get((l, q_log), set())
                exclXY = used_A_XY.get((l, q_log), set())

                sXYB, _ = self._linear_form_dsuplus(
                    x=x,
                    F=self._F,
                    row=r_XYB,
                    m=self.fanin_m,
                    a=a_XYB,
                    b=b_XYB,
                    counts_plus=counts_XY_plus,
                    counts_minus=counts_XY_minus,
                    used_slot=used_slot_halfB,
                    exclude=exclXY,
                )
                used_slot_halfB.update(exclXY)
                sZB, _ = self._linear_form_dsuplus(
                    x=x,
                    F=self._F,
                    row=r_ZB,
                    m=self.fanin_m,
                    a=a_ZB,
                    b=b_ZB,
                    counts_plus=counts_Z_plus,
                    counts_minus=counts_Z_minus,
                    used_slot=used_slot_halfB,
                    exclude=exclZ,
                )

                phi_B = (self.eta * 0.5) * (sXYB / float(self.fanin_m))
                theta_B = (self.gamma * 0.5) * (sZB / float(self.fanin_m))

                axis_gate = self._axis_gate(q_index=q_log, head_index=0)
                if axis_gate is qml.RX:
                    if ctrl is None:
                        qml.RX(phi=phi_B, wires=w)
                    else:
                        qml.CRX(phi=phi_B, wires=[ctrl, w])
                else:
                    if ctrl is None:
                        qml.RY(phi=phi_B, wires=w)
                    else:
                        qml.CRY(phi=phi_B, wires=[ctrl, w])
                if ctrl is None:
                    qml.RZ(phi=theta_B, wires=w)
                else:
                    qml.CRZ(phi=theta_B, wires=[ctrl, w])

    # ========================
    # Helper methods
    # ========================
    def _slot_params(self, layer: int, q: int, axis_code: int, half_code: int) -> Tuple[int, int, int]:
        """Deterministic Latin parameters and Paley row for a slot.
        axis_code: 0->Z, 1->XY; half_code: 0->A, 1->B. Returns (a, b, r).
        """
        sidx = (13 * layer + 7 * q + 3 * axis_code + half_code) % len(self._latin_strides)
        a = self._latin_strides[sidx]
        b = (11 * layer + 17 * q + 5 * axis_code + 2 * half_code) % 80
        r = (29 * layer + 37 * q + 19 * axis_code + 23 * half_code) % 128
        return a, b, r

    def _axis_gate(self, q_index: int, head_index: int) -> type[qml.operation.Operation]:
        seq = self._axis_mask_seq
        bit = seq[(q_index + head_index) % len(seq)]
        return qml.RX if bit == 0 else qml.RY

    def _linear_form_dsuplus(
        self,
        x: np.ndarray,
        F: np.ndarray,
        row: int,
        m: int,
        a: int,
        b: int,
        counts_plus: List[int],
        counts_minus: List[int],
        used_slot: Set[int],
        exclude: Set[int] | None,
    ) -> Tuple[float, List[int]]:
        """Construct DSU+ sparse linear form <w, x> with ||w||_1=m using Paley row signs.
        - Select m/2 indices from + entries, and m/2 from - entries.
        - Prefer indices with minimal current usage counts (uniformization).
        - Avoid indices in 'used_slot' and in 'exclude' (for A/B disjointness per slot).
        Returns (sum_{+}x[i] - sum_{-}x[i], selected_indices_union).
        """
        plus_needed = m // 2
        minus_needed = m // 2
        cols = F.shape[1]
        selected: List[int] = []
        excl = exclude if exclude is not None else set()

        def pick_indices(sign: int, k: int) -> List[int]:
            chosen: List[int] = []
            # iterate in Latin order and greedily pick minimal-count candidates
            t = 0
            # to avoid O(80^2) sorting repeatedly, collect a small candidate window per sweep
            max_sweeps = 3
            while len(chosen) < k and t < cols * max_sweeps:
                idx = (b + t * a) % cols
                if idx not in used_slot and idx not in excl and ((F[row, idx] > 0) if sign > 0 else (F[row, idx] < 0)):
                    chosen.append(idx)
                t += 1
                if t % cols == 0 and len(chosen) < k:
                    # refine by keeping k best (lowest usage) so far
                    cc = counts_plus if sign > 0 else counts_minus
                    chosen.sort(key=lambda i: (cc[i], i))
                    chosen = chosen[:k]
            # final selection: lowest usage counts
            cc = counts_plus if sign > 0 else counts_minus
            chosen.sort(key=lambda i: (cc[i], i))
            return chosen[:k]

        plus_idxs = pick_indices(+1, plus_needed)
        minus_idxs = pick_indices(-1, minus_needed)

        # If insufficient, relax exclude and slot for completion
        if len(plus_idxs) < plus_needed:
            need = plus_needed - len(plus_idxs)
            extras = self._fallback_fill(sign=+1, need=need, F=F, row=row, a=a, b=b, cols=cols, used_slot=used_slot)
            plus_idxs += extras
        if len(minus_idxs) < minus_needed:
            need = minus_needed - len(minus_idxs)
            extras = self._fallback_fill(sign=-1, need=need, F=F, row=row, a=a, b=b, cols=cols, used_slot=used_slot)
            minus_idxs += extras

        s_plus = float(np.sum(x[plus_idxs])) if plus_idxs else 0.0
        s_minus = float(np.sum(x[minus_idxs])) if minus_idxs else 0.0

        # update counts and used sets
        for i in plus_idxs:
            counts_plus[i] += 1
            used_slot.add(i)
            selected.append(i)
        for i in minus_idxs:
            counts_minus[i] += 1
            used_slot.add(i)
            selected.append(i)

        return s_plus - s_minus, selected

    def _fallback_fill(
        self,
        sign: int,
        need: int,
        F: np.ndarray,
        row: int,
        a: int,
        b: int,
        cols: int,
        used_slot: Set[int],
    ) -> List[int]:
        picks: List[int] = []
        t = 0
        while len(picks) < need and t < cols * 2:
            idx = (b + t * a) % cols
            if idx not in used_slot and ((F[row, idx] > 0) if sign > 0 else (F[row, idx] < 0)):
                picks.append(idx)
                used_slot.add(idx)
            t += 1
        # if still missing, ignore sign
        t = 0
        while len(picks) < need and t < cols * 2:
            idx = (b + t * a) % cols
            if idx not in used_slot:
                picks.append(idx)
                used_slot.add(idx)
            t += 1
        return picks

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
        # odd Q leaves one idle; even Q forms a perfect matching
        return pairs

    def _offset_matching(self, Q: int, d: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if Q < 2:
            return pairs
        d = d % Q if Q > 0 else 1
        if d == 0:
            d = 1
        if Q % 2 == 0 and math.gcd(d, Q) == 1:
            # perfect matching: pair even i with (i + d)
            for i in range(0, Q, 2):
                pairs.append((i, (i + d) % Q))
            return pairs
        # near-perfect fallback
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
        # low-discrepancy sequence of coprime offsets (exclude 1 and Q-1)
        offs = [k for k in range(2, Q) if math.gcd(k, Q) == 1 and k not in (1, Q - 1)]
        if not offs:
            return 1
        return offs[(3 * layer_index) % len(offs)]

    def _choose_coprime_stride(self, Q: int) -> int:
        if Q <= 1:
            return 1
        for s in [3, 5, 7, 9, 11, 13, 17, 19, 21, 23]:
            if math.gcd(s, Q) == 1:
                return s
        for s in range(2, Q):
            if math.gcd(s, Q) == 1:
                return s
        return 1

    def _nearest_coprime_offset(self, Q: int, target: int) -> int:
        """Return the nearest offset in [1, Q-1] that is coprime to Q, near 'target'."""
        if Q <= 1:
            return 1
        t = target % Q
        if t == 0:
            t = 1
        if 0 < t < Q and math.gcd(t, Q) == 1:
            return t
        for delta in range(1, Q):
            c1 = (t + delta) % Q
            if c1 == 0:
                c1 = 1
            if 0 < c1 < Q and math.gcd(c1, Q) == 1:
                return c1
            c2 = (t - delta) % Q
            if c2 == 0:
                c2 = 1
            if 0 < c2 < Q and math.gcd(c2, Q) == 1:
                return c2
        return 1

    def _paley_walsh_matrix(self, rows: int = 128, cols: int = 80) -> np.ndarray:
        """Paley-ordered Walsh-Hadamard matrix with entries in {+1, -1}, shape (rows, cols)."""
        # ensure power-of-two rows for Walsh construction, then trim
        n = 1
        while n < rows:
            n <<= 1
        rows_eff = n
        F = np.empty((rows_eff, cols), dtype=float)
        for r in range(rows_eff):
            g = r ^ (r >> 1)  # Gray code for sequency (Paley) order
            for c in range(cols):
                parity = self._popcount(g & c) & 1
                F[r, c] = -1.0 if parity else 1.0
        return F[:rows, :cols]

    @staticmethod
    def _popcount(x: int) -> int:
        return int(bin(x).count("1"))

    def _m_sequence(self, length_target: int) -> List[int]:
        """Maximal-length LFSR sequence mapped to {0,1} with period >= length_target."""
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
        state = (1 << k) - 1
        period = 2**k - 1
        seq: List[int] = []
        for _ in range(period):
            out = state & 1
            seq.append(out)
            fb = 0
            for t in taps:
                fb ^= (state >> (t - 1)) & 1
            state = (state >> 1) | (fb << (k - 1))
        return seq if seq else [0, 1, 0]
