import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Tuple, Optional
import pennylane as qml
import math


class PLCHEDGrayAlignPlusFeatureMap(BaseFeatureMap):
    """PL-CHED-GrayAlign+ feature map.

    Paley–Legendre Coherent Echo with Gray/Shuffle πℓ and Enhanced Half/Head Decorrelation.

    - Coherent heads on m ancillas; head-conditioned encoders; shared uncontrolled entanglers.
    - Echo halves with A/B complement masks and near-orthogonal half-row pairing via bit-reversal.
    - Gray/Shuffle permutation schedule per layer, applied identically to both halves and entangler.
    - Degree-2 union of commuting CZ matchings (ring+d2 or ring+far) with duplicate suppression.
    - Linear angles with fixed strengths gamma=pi, eta=pi/2; full use of 80 PCA features.

    Args:
        n_qubits (int): total number of qubits (data + ancilla).
        depth (Optional[int]): number of layers L. If None, L=ceil(80/(2Q)).
        ancilla_count (int): number of ancilla qubits for coherent heads. Default 2 (H=4 heads).
        gamma (float): Z-axis encoding strength. Default pi.
        eta (float): X/Y-axis encoding strength. Default pi/2.
        fan_in (int): nonzero feature count per slot (even). Default 6.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        ancilla_count: int = 2,
        gamma: float = math.pi,
        eta: float = math.pi / 2.0,
        fan_in: int = 6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # layout
        self.n_qubits: int = int(n_qubits)
        anc = int(max(0, ancilla_count))
        if self.n_qubits - anc < 2:
            anc = max(0, self.n_qubits - 2)
        self.ancilla_count: int = anc
        self.H: int = 1 << self.ancilla_count  # number of coherent heads
        self.Q: int = self.n_qubits - self.ancilla_count
        self.data_wires: List[int] = list(range(self.Q))
        self.ancilla_wires: List[int] = list(range(self.Q, self.Q + self.ancilla_count))

        # hyperparameters
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        # ensure even fan_in >= 2
        self.fan_in: int = int(max(2, fan_in if fan_in % 2 == 0 else fan_in + 1))

        # default depth
        if depth is None:
            self.L: int = int(math.ceil(80.0 / max(1.0, 2.0 * self.Q)))
        else:
            self.L: int = int(max(1, depth))

        # Paley–Legendre frame F128 and prune to first 80 columns
        self._F128: np.ndarray = self._build_paley_legendre_F128()
        self._F_cols: np.ndarray = self._F128[:, :80].astype(int)

        # layer permutations (Gray/Shuffle schedule)
        self._perm_per_layer: List[List[int]] = self._build_gray_shuffle_perms(self.Q, self.L)

        # base axis mask chi_0 over {X,Y}
        self._chi_base: List[bool] = self._build_mseq_mask(self.Q)

        # DSU ledger: key = (h, l, q, axis in {"Z","CHI"}, half in {"A","B"})
        # value = (plus_indices, minus_indices, row)
        self._ledger: Dict[Tuple[int, int, int, str, str], Tuple[List[int], List[int], int]] = {}
        self._build_dsu_ledger()

    # ---------------- Paley–Legendre frame ----------------
    def _hadamard_sylvester(self, n: int) -> np.ndarray:
        assert n and ((n & (n - 1)) == 0), "Order must be power of 2"
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _build_paley_legendre_F128(self) -> np.ndarray:
        H = self._hadamard_sylvester(128)
        D = np.ones(128, dtype=int)
        p = 127
        for j in range(1, 128):
            # Legendre symbol (j/127) in {1, -1}
            val = pow(j % p, (p - 1) // 2, p)
            D[j] = 1 if val == 1 else -1
        return H * D[np.newaxis, :]

    # ---------------- Gray/Shuffle permutations ----------------
    def _bit_reverse(self, x: int, bits: int) -> int:
        r = 0
        for _ in range(bits):
            r = (r << 1) | (x & 1)
            x >>= 1
        return r

    def _perm_bitrev(self, Q: int) -> List[int]:
        if Q <= 1:
            return list(range(Q))
        bits = int(math.ceil(math.log2(max(2, Q))))
        order = list(range(Q))
        order.sort(key=lambda k: self._bit_reverse(k, bits))
        return order

    def _perm_gray(self, Q: int) -> List[int]:
        if Q <= 1:
            return list(range(Q))
        def gray(i: int) -> int:
            return i ^ (i >> 1)
        order = list(range(Q))
        order.sort(key=lambda k: gray(k))
        return order

    def _perm_perfect_shuffle(self, Q: int) -> List[int]:
        if Q <= 2:
            return list(range(Q))
        # in-shuffle variant: p(q) = (2q mod (Q-1)) for q < Q-1; p(Q-1)=Q-1
        perm = [0] * Q
        for q in range(Q - 1):
            perm[q] = (2 * q) % (Q - 1)
        perm[Q - 1] = Q - 1
        return perm

    def _perm_inv(self, perm: List[int]) -> List[int]:
        inv = [0] * len(perm)
        for i, p in enumerate(perm):
            inv[p] = i
        return inv

    def _build_gray_shuffle_perms(self, Q: int, L: int) -> List[List[int]]:
        if Q <= 0:
            return []
        perms: List[List[int]] = []
        base_gray = self._perm_gray(Q)
        base_shuffle = self._perm_perfect_shuffle(Q)
        base_invshuffle = self._perm_inv(base_shuffle)
        base_bitrev = self._perm_bitrev(Q)
        for l in range(L):
            sel = l % 5
            if sel == 0:
                # Gray order with layer-dependent rotate
                rot = l % max(1, Q)
                perm = [(base_gray[(i + rot) % Q]) for i in range(Q)]
            elif sel == 1:
                perm = list(base_shuffle)
            elif sel == 2:
                perm = list(base_invshuffle)
            elif sel == 3:
                perm = list(base_bitrev)
            else:
                # simple rotate to spread endpoints
                shift = (3 * l) % max(1, Q)
                perm = [((i + shift) % Q) for i in range(Q)]
            perms.append(perm)
        return perms

    # ---------------- Axis mask (m-seq like) ----------------
    def _build_mseq_mask(self, Q: int) -> List[bool]:
        if Q <= 0:
            return []
        # 16-bit LFSR taps [16,14,13,11] (x^16 + x^14 + x^13 + x^11 + 1)
        state = 0xACE1 & 0xFFFF
        mask: List[bool] = []
        for _ in range(Q):
            bit = ((state >> 0) ^ (state >> 2) ^ (state >> 3) ^ (state >> 5)) & 1
            state = ((state >> 1) | (bit << 15)) & 0xFFFF
            mask.append(bool(state & 1))
        # ensure balanced-ish
        if all(mask) or (not any(mask)):
            for i in range(Q):
                mask[i] = (i % 2 == 0)
        return mask

    # ---------------- DSU ledger ----------------
    def _coprime_stride(self) -> List[int]:
        # strides coprime with 80 (avoid multiples of 2 or 5)
        return [s for s in range(1, 80, 2) if s % 5 != 0]

    def _select_supports_disjoint(
        self,
        row: int,
        fan_in: int,
        seed: int,
        half_tag: str,
        avoid_plus: Optional[set] = None,
        avoid_minus: Optional[set] = None,
    ) -> Tuple[List[int], List[int]]:
        row_vals = self._F_cols[row]
        plus_pos = [i for i in range(80) if row_vals[i] > 0]
        minus_pos = [i for i in range(80) if row_vals[i] < 0]
        half = fan_in // 2
        strides = self._coprime_stride()
        stride = strides[(seed + (1 if half_tag == 'B' else 0)) % len(strides)]
        off_p = (seed * 37 + (13 if half_tag == 'B' else 0))
        off_m = (seed * 53 + (17 if half_tag == 'B' else 0))
        sel_p: List[int] = []
        sel_m: List[int] = []
        avoid_plus = avoid_plus or set()
        avoid_minus = avoid_minus or set()
        # choose with disjointness enforcement via offset scanning
        if plus_pos:
            idx = off_p % len(plus_pos)
            attempts = 0
            while len(sel_p) < half and attempts < len(plus_pos) * 2:
                cand = plus_pos[(idx + len(sel_p) * stride) % len(plus_pos)]
                if (cand not in sel_p) and (cand not in avoid_plus):
                    sel_p.append(cand)
                attempts += 1
                if len(sel_p) < half and attempts % len(plus_pos) == 0:
                    idx = (idx + 1) % len(plus_pos)
        if minus_pos:
            idx = off_m % len(minus_pos)
            attempts = 0
            while len(sel_m) < half and attempts < len(minus_pos) * 2:
                cand = minus_pos[(idx + len(sel_m) * stride) % len(minus_pos)]
                if (cand not in sel_m) and (cand not in avoid_minus):
                    sel_m.append(cand)
                attempts += 1
                if len(sel_m) < half and attempts % len(minus_pos) == 0:
                    idx = (idx + 1) % len(minus_pos)
        return sel_p, sel_m

    def _row_pair_sigma(self, rA: int) -> int:
        # sigma(r) = bitrev(r) XOR 1, for 7-bit rows (0..127)
        rB = self._bit_reverse(int(rA), 7) ^ 0x1
        return rB % 128

    def _build_dsu_ledger(self) -> None:
        if self.Q <= 0:
            return
        for h in range(self.H):
            for l in range(self.L):
                for q in range(self.Q):
                    base_seed = (h * 1103515245 + l * 2654435761 + q * 97531) & 0x7FFFFFFF

                    # Z rows: independent per half; B is sigma(A)
                    rowA_Z = (base_seed + 1315423911) % 128
                    rowB_Z = self._row_pair_sigma(rowA_Z)
                    pA_Z, mA_Z = self._select_supports_disjoint(rowA_Z, self.fan_in, base_seed ^ 0x5555, 'A')
                    # enforce disjoint supports across halves
                    avoid_p = set(pA_Z)
                    avoid_m = set(mA_Z)
                    pB_Z, mB_Z = self._select_supports_disjoint(
                        rowB_Z, self.fan_in, base_seed ^ 0xAAAA, 'B', avoid_plus=avoid_p, avoid_minus=avoid_m
                    )
                    self._ledger[(h, l, q, 'Z', 'A')] = (pA_Z, mA_Z, rowA_Z)
                    self._ledger[(h, l, q, 'Z', 'B')] = (pB_Z, mB_Z, rowB_Z)

                    # CHI rows: independent from Z; B is sigma(A)
                    rowA_C = (base_seed ^ 0x9E3779B9) % 128
                    rowB_C = self._row_pair_sigma(rowA_C)
                    pA_C, mA_C = self._select_supports_disjoint(rowA_C, self.fan_in, base_seed ^ 0xDEADBEEF, 'A')
                    avoid_p = set(pA_C)
                    avoid_m = set(mA_C)
                    pB_C, mB_C = self._select_supports_disjoint(
                        rowB_C, self.fan_in, base_seed ^ 0xA5A5A5A5, 'B', avoid_plus=avoid_p, avoid_minus=avoid_m
                    )
                    self._ledger[(h, l, q, 'CHI', 'A')] = (pA_C, mA_C, rowA_C)
                    self._ledger[(h, l, q, 'CHI', 'B')] = (pB_C, mB_C, rowB_C)

    # ---------------- Entangler edges ----------------
    def _ring_matching(self, phys: List[int], start: int) -> List[Tuple[int, int]]:
        Q = len(phys)
        if Q <= 1:
            return []
        edges: List[Tuple[int, int]] = []
        for i in range(start, Q, 2):
            a = phys[i]
            b = phys[(i + 1) % Q]
            if a != b:
                edges.append((a, b))
        return edges

    def _dist2_matching(self, phys: List[int], start: int) -> List[Tuple[int, int]]:
        Q = len(phys)
        if Q <= 2:
            return []
        edges: List[Tuple[int, int]] = []
        for i in range(start, Q, 2):
            a = phys[i]
            b = phys[(i + 2) % Q]
            if a != b:
                edges.append((a, b))
        return edges

    def _gcd(self, a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    def _primitive_like(self, Q: int) -> int:
        for g in [3, 5, 7, 11, 13, 17, 19]:
            if self._gcd(g, Q) == 1:
                return g
        for g in range(2, max(3, Q)):
            if self._gcd(g, Q) == 1:
                return g
        return 1

    def _far_matching(self, phys: List[int], delta: int) -> List[Tuple[int, int]]:
        Q = len(phys)
        if Q <= 1:
            return []
        used_wires = set()
        edges: List[Tuple[int, int]] = []
        for i in range(0, Q, 2):  # even anchors reduce duplicates
            j = (i + delta) % Q
            a, b = phys[i], phys[j]
            if a == b or a in used_wires or b in used_wires:
                continue
            used_wires.add(a)
            used_wires.add(b)
            edges.append((a, b))
        return edges

    def _layer_entangler_edges(self, l: int, perm_phys: List[int]) -> List[Tuple[int, int]]:
        Q = len(perm_phys)
        edges_set = set()
        o_ring = l % 2
        if l % 2 == 0:
            m1 = self._ring_matching(perm_phys, start=o_ring)
            m2 = self._dist2_matching(perm_phys, start=(1 - o_ring))
        else:
            g = self._primitive_like(Q)
            delta = pow(g, l + 1, Q) if Q > 0 else 1
            if delta in (0, 1, 2):
                delta = (delta + 3) % Q if Q > 3 else 1
            m1 = self._ring_matching(perm_phys, start=o_ring)
            m2 = self._far_matching(perm_phys, delta=delta)
        for (a, b) in m1 + m2:
            if a == b:
                continue
            key = tuple(sorted((a, b)))
            if key not in edges_set:
                edges_set.add(key)
        return [e for e in edges_set]

    # ---------------- Angles ----------------
    def _angle_from_supports(self, x: np.ndarray, plus_idx: List[int], minus_idx: List[int], strength: float) -> float:
        sp = float(np.sum(x[plus_idx])) if plus_idx else 0.0
        sm = float(np.sum(x[minus_idx])) if minus_idx else 0.0
        return float(strength * (sp - sm) / float(self.fan_in))

    # ---------------- Encoder halves ----------------
    def _apply_encoder_half(
        self,
        x: np.ndarray,
        h: int,
        l: int,
        half: str,
        perm_phys: List[int],
        axis_mask_head: List[bool],
    ) -> None:
        for q in range(self.Q):
            wire = perm_phys[q]
            pZ, mZ, _ = self._ledger[(h, l, q, 'Z', half)]
            pC, mC, _ = self._ledger[(h, l, q, 'CHI', half)]

            theta = self._angle_from_supports(x, pZ, mZ, strength=self.gamma / 2.0)
            phi = self._angle_from_supports(x, pC, mC, strength=self.eta / 2.0)

            use_X = axis_mask_head[q]
            if half == 'A':
                # Half A: RZ(theta/2) then Rχ(phi/2)
                qml.RZ(phi=0.5 * theta, wires=wire)
                if use_X:
                    qml.RX(phi=0.5 * phi, wires=wire)
                else:
                    qml.RY(phi=0.5 * phi, wires=wire)
            else:
                # Half B: Rχ(phi/2) then RZ(theta/2)
                if use_X:
                    qml.RX(phi=0.5 * phi, wires=wire)
                else:
                    qml.RY(phi=0.5 * phi, wires=wire)
                qml.RZ(phi=0.5 * theta, wires=wire)

    # ---------------- Main circuit ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure 80-d vector
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != 80:
            if x.shape[0] < 80:
                pad = np.zeros(80, dtype=float)
                pad[: x.shape[0]] = x
                x = pad
            else:
                x = x[:80]

        # Prepare coherent head superposition on ancillas
        for w in self.ancilla_wires:
            qml.Hadamard(wires=w)

        # Priming: H^{\otimes Q} on data qubits
        for w in self.data_wires:
            qml.Hadamard(wires=w)

        # Layers
        for l in range(self.L):
            perm = self._perm_per_layer[l]
            perm_phys = [self.data_wires[idx] for idx in perm]

            # Half A encoders (head-conditioned). Even heads start with chi_h, odd with complement.
            def make_halfA(hh: int):
                start_is_base = (hh % 2 == 0)
                if start_is_base:
                    axis_mask_head = [self._chi_base[(q + hh) % self.Q] for q in range(self.Q)]
                else:
                    axis_mask_head = [not self._chi_base[(q + hh) % self.Q] for q in range(self.Q)]

                def _encA():
                    self._apply_encoder_half(x=x, h=hh, l=l, half='A', perm_phys=perm_phys, axis_mask_head=axis_mask_head)

                return _encA

            # Half B encoders (complement of half A per head)
            def make_halfB(hh: int):
                start_is_base = (hh % 2 == 0)
                if start_is_base:
                    axis_mask_head = [not self._chi_base[(q + hh) % self.Q] for q in range(self.Q)]
                else:
                    axis_mask_head = [self._chi_base[(q + hh) % self.Q] for q in range(self.Q)]

                def _encB():
                    self._apply_encoder_half(x=x, h=hh, l=l, half='B', perm_phys=perm_phys, axis_mask_head=axis_mask_head)

                return _encB

            # Half A: apply all head-conditioned encoder blocks
            if self.ancilla_count > 0:
                for h in range(self.H):
                    encA = make_halfA(h)
                    ctrl_bits = [(h >> i) & 1 for i in range(self.ancilla_count)]
                    qml.ctrl(encA, control=self.ancilla_wires, control_values=ctrl_bits)()
            else:
                make_halfA(0)()

            # Degree-2 entangler (uncontrolled)
            edges = self._layer_entangler_edges(l, perm_phys)
            for (a, b) in edges:
                qml.CZ(wires=(a, b))

            # Half B
            if self.ancilla_count > 0:
                for h in range(self.H):
                    encB = make_halfB(h)
                    ctrl_bits = [(h >> i) & 1 for i in range(self.ancilla_count)]
                    qml.ctrl(encB, control=self.ancilla_wires, control_values=ctrl_bits)()
            else:
                make_halfB(0)()
