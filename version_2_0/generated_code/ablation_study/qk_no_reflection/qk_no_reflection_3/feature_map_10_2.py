import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil
from typing import Dict, List, Tuple, Optional


class HCH_Echo_CZ2Tri3Z_DSUFeatureMap(BaseFeatureMap):
    """H-CH-Echo-CZ2Tri+3Z(1/3)-DSU feature map.

    Hadamard-primed coherent-head echo encoding with degree-2 commuting CZ entanglers,
    sparse 3-body Z phases every third layer, and Difference-Set Uniformization (DSU)
    over Paley-modulated H_128 rows. Angles are linear in x.

    Args:
        n_qubits (int): number of qubits
        num_layers (Optional[int]): number of layers; default ceil(80/(2*Q))
        m (int): fan-in per slot (even), default 6
        num_heads (int): number of coherent heads (sequential), default 2
    """

    _GAMMA: float = np.pi        # Z-encoder global strength
    _ETA: float = np.pi / 2.0    # X/RY-encoder global strength
    _ZETA: float = np.pi / 12.0  # 3-Z phase per gadget

    def __init__(self, n_qubits: int, num_layers: Optional[int] = None, m: int = 6, num_heads: int = 2) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.Q: int = n_qubits
        self.m: int = int(m if m is not None else 6)
        if self.m % 2 != 0:
            self.m += 1
        self.H: int = int(num_heads if num_heads is not None else 2)
        self.L: int = int(num_layers if num_layers is not None else max(1, ceil(80 / (2 * max(1, self.Q)))))

        # Paley-modulated Hadamard (128 x 80)
        self._F: np.ndarray = self._build_paley_hadamard_128x80()
        self._plus_support: List[np.ndarray] = [np.where(self._F[r] > 0)[0] for r in range(128)]
        self._minus_support: List[np.ndarray] = [np.where(self._F[r] < 0)[0] for r in range(128)]

        # Logical permutations and far offsets per layer
        self._permutations: List[List[int]] = [self._layer_permutation(ell) for ell in range(self.L)]
        self._far_offsets: List[int] = [self._far_offset(ell) for ell in range(self.L)]

        # Head-specific axis masks chi_h(q) in {X, Y}
        self._axis_mask: Dict[Tuple[int, int], str] = self._build_axis_masks()

        # DSU quotas and ledger
        self._weights: Dict[Tuple[int, int, int, str, str], List[Tuple[int, int]]] = {}
        self._build_dsu_ledger()

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.Q
        for w in range(Q):
            qml.Hadamard(wires=w)

        for ell in range(self.L):
            pi = self._permutations[ell]
            d_far = self._far_offsets[ell]

            for h in range(self.H):
                # Half A: RZ(theta_A/2) then R_{chi}(phi_A/2)
                for q in range(Q):
                    wZ_A = self._weights[(h, ell, q, "Z", "A")]
                    wC_A = self._weights[(h, ell, q, "CHI", "A")]
                    thA = (self._GAMMA / 2.0) * (self._weighted_sum(wZ_A, x) / self.m)
                    phA = (self._ETA / 2.0) * (self._weighted_sum(wC_A, x) / self.m)
                    wire = pi[q]
                    qml.RZ(phi=0.5 * thA, wires=wire)
                    axis = self._axis_mask[(h, q)]
                    if axis == "X":
                        qml.RX(phi=0.5 * phA, wires=wire)
                    else:
                        qml.RY(phi=0.5 * phA, wires=wire)

                # Degree-2 commuting CZ: ring + {d2 or far}
                ring_pairs = self._matching_by_offset(offset=1, parity=(ell % 2))
                for (i, j) in ring_pairs:
                    qml.CZ(wires=[pi[i], pi[j]])
                if (ell % 2) == 0:
                    other_pairs = self._matching_by_offset(offset=2, parity=((ell + 1) % 2))
                else:
                    other_pairs = self._matching_by_offset(offset=d_far, parity=((ell + 1) % 2))
                for (i, j) in other_pairs:
                    qml.CZ(wires=[pi[i], pi[j]])

                # Sparse commuting 3-Z gadgets every third layer
                if (ell % 3) == 0 and Q >= 3:
                    triples = self._disjoint_triples(pi=pi, d_far=d_far)
                    if triples:
                        # MultiRZ(theta) implements exp(-i * theta/2 * Z...Z)
                        theta_3z = 2.0 * self._ZETA
                        for (a, b, c) in triples:
                            qml.MultiRZ(theta=theta_3z, wires=[a, b, c])

                # Half B: R_{chi}(phi_B/2) then RZ(theta_B/2)
                for q in range(Q):
                    wZ_B = self._weights[(h, ell, q, "Z", "B")]
                    wC_B = self._weights[(h, ell, q, "CHI", "B")]
                    thB = (self._GAMMA / 2.0) * (self._weighted_sum(wZ_B, x) / self.m)
                    phB = (self._ETA / 2.0) * (self._weighted_sum(wC_B, x) / self.m)
                    wire = pi[q]
                    axis = self._axis_mask[(h, q)]
                    if axis == "X":
                        qml.RX(phi=0.5 * phB, wires=wire)
                    else:
                        qml.RY(phi=0.5 * phB, wires=wire)
                    qml.RZ(phi=0.5 * thB, wires=wire)

    # ------------------------ helpers ------------------------
    def _weighted_sum(self, support: List[Tuple[int, int]], x: np.ndarray) -> float:
        s = 0.0
        for idx, sgn in support:
            s += float(sgn) * float(x[idx])
        return s

    def _build_paley_hadamard_128x80(self) -> np.ndarray:
        def hadamard(n: int) -> np.ndarray:
            H = np.array([[1]], dtype=int)
            k = 1
            while k < n:
                H = np.block([[H, H], [H, -H]])
                k *= 2
            return H
        H128 = hadamard(128)
        # Paley modulation via quadratic residues mod 127
        paley = np.ones(128, dtype=int)
        p = 127
        residues = set((r * r) % p for r in range(1, (p // 2) + 1))
        for i in range(1, 128):
            paley[i] = 1 if ((i % p) in residues) else -1
        F = (paley[:, None] * H128)[:, :80]
        return F.astype(int)

    def _build_axis_masks(self) -> Dict[Tuple[int, int], str]:
        # LFSR m-sequence over {0,1} mapped to {X,Y} per head by cyclic shifts
        Q, H = self.Q, self.H
        nbits = 1
        while (2 ** nbits - 1) < (Q + H):
            nbits += 1
        seq = self._lfsr_mseq(nbits=nbits)
        period = len(seq)
        mask: Dict[Tuple[int, int], str] = {}
        for h in range(H):
            shift = (5 * h) % period
            for q in range(Q):
                bit = seq[(q + shift) % period]
                mask[(h, q)] = "X" if bit == 0 else "Y"
        return mask

    def _lfsr_mseq(self, nbits: int) -> List[int]:
        taps = [nbits - 1, 0]
        reg = (1 << nbits) - 1
        period = (1 << nbits) - 1
        out: List[int] = []
        for _ in range(period):
            lsb = reg & 1
            out.append(lsb)
            fb = 0
            for t in taps:
                fb ^= (reg >> t) & 1
            reg >>= 1
            reg |= (fb << (nbits - 1))
        return out

    def _layer_permutation(self, ell: int) -> List[int]:
        Q = self.Q
        def gcd(a: int, b: int) -> int:
            while b:
                a, b = b, a % b
            return a
        s_candidates = [3, 5, 7, 9, 11, 13, 17]
        s = next((sc for sc in s_candidates if gcd(sc, Q) == 1), 1)
        b = (ell * (ell + 1) // 2) % Q
        return [int((s * i + b) % Q) for i in range(Q)]

    def _far_offset(self, ell: int) -> int:
        Q = self.Q
        if Q <= 3:
            return 1
        def gcd(a: int, b: int) -> int:
            while b:
                a, b = b, a % b
                
            return a
        g_candidates = [3, 5, 7, 11, 13, 17, 19]
        g = next((gc for gc in g_candidates if gcd(gc, Q) == 1), 3)
        d = pow(g, ell + 1, Q)
        bad = {0, 1, 2, Q - 1}
        if d in bad or gcd(d, Q) != 1:
            for k in range(3, Q):
                if gcd(k, Q) == 1 and (k not in bad):
                    d = k
                    break
        return int(d)

    def _matching_by_offset(self, offset: int, parity: int) -> List[Tuple[int, int]]:
        Q = self.Q
        pairs: List[Tuple[int, int]] = []
        start = parity % 2
        for t in range(Q // 2):
            i = (2 * t + start) % Q
            j = (i + offset) % Q
            pairs.append((i, j))
        return pairs

    def _disjoint_triples(self, pi: List[int], d_far: int) -> List[Tuple[int, int, int]]:
        Q = self.Q
        used = set()
        triples: List[Tuple[int, int, int]] = []
        for k in range(Q):
            i = (2 * k) % Q
            j = (2 * k + 1) % Q
            k3 = (2 * k + d_far) % Q
            a, b, c = pi[i], pi[j], pi[k3]
            if (a not in used) and (b not in used) and (c not in used) and (a != b) and (a != c) and (b != c):
                triples.append((a, b, c))
                used.update([a, b, c])
            if len(used) > Q - 3:
                break
        return triples

    # ------------------------ DSU ledger ------------------------
    def _build_dsu_ledger(self) -> None:
        # Per-axis quotas so that each feature appears U times as + and U times as - across the full map
        total_slots = self.H * self.L * self.Q * 2  # halves included
        total_plus = total_slots * (self.m // 2)
        base = total_plus // 80
        rem = total_plus - 80 * base
        order_Z = self._dsu_order(seed=7)
        order_CHI = self._dsu_order(seed=19)
        quota_plus: Dict[str, List[int]] = {
            "Z": [base + (1 if i < rem else 0) for i in range(80)],
            "CHI": [base + (1 if i < rem else 0) for i in range(80)],
        }
        # rotate remainder allocation by orders
        quota_plus["Z"] = [quota_plus["Z"][order_Z.index(j)] for j in range(80)]
        quota_plus["CHI"] = [quota_plus["CHI"][order_CHI.index(j)] for j in range(80)]
        quota_minus = {axis: q.copy() for axis, q in quota_plus.items()}
        used_plus = {"Z": [0] * 80, "CHI": [0] * 80}
        used_minus = {"Z": [0] * 80, "CHI": [0] * 80}

        A_list = self._coprime_stride_list()
        for ell in range(self.L):
            for h in range(self.H):
                for q in range(self.Q):
                    for axis_kind in ("Z", "CHI"):
                        slot_hash = (13 * h + 17 * ell + 19 * q + (23 if axis_kind == "Z" else 29))
                        a_idx = (slot_hash * 7) % len(A_list)
                        a = A_list[a_idx]
                        # independent rows per axis and half
                        rA = (11 * h + 5 * ell + 7 * q + (0 if axis_kind == "Z" else 59)) % 128
                        rB = (rA + 47) % 128
                        bA = (31 * h + 37 * ell + 41 * q + (0 if axis_kind == "Z" else 9)) % 80
                        bB = (bA + 53) % 80
                        # Half A
                        wA = self._latin_pick_dsu(
                            row=rA,
                            need_pos=self.m // 2,
                            need_neg=self.m // 2,
                            a=a,
                            b=bA,
                            avoid=set(),
                            axis_kind=axis_kind,
                            used_plus=used_plus,
                            used_minus=used_minus,
                            quota_plus=quota_plus,
                            quota_minus=quota_minus,
                        )
                        self._weights[(h, ell, q, axis_kind, "A")] = wA
                        # Half B (disjoint from A)
                        wA_set = set(idx for idx, _ in wA)
                        wB = self._latin_pick_dsu(
                            row=rB,
                            need_pos=self.m // 2,
                            need_neg=self.m // 2,
                            a=a,
                            b=bB,
                            avoid=wA_set,
                            axis_kind=axis_kind,
                            used_plus=used_plus,
                            used_minus=used_minus,
                            quota_plus=quota_plus,
                            quota_minus=quota_minus,
                        )
                        self._weights[(h, ell, q, axis_kind, "B")] = wB

    def _latin_pick_dsu(
        self,
        row: int,
        need_pos: int,
        need_neg: int,
        a: int,
        b: int,
        avoid: set,
        axis_kind: str,
        used_plus: Dict[str, List[int]],
        used_minus: Dict[str, List[int]],
        quota_plus: Dict[str, List[int]],
        quota_minus: Dict[str, List[int]],
    ) -> List[Tuple[int, int]]:
        picked: List[Tuple[int, int]] = []
        used_local = set(avoid)
        pos_pool = set(int(v) for v in self._plus_support[row].tolist())
        neg_pool = set(int(v) for v in self._minus_support[row].tolist())

        def try_pick(count: int, sign: int, pool: set, shift: int) -> None:
            nonlocal picked, used_local
            t = 0
            tried = 0
            while count > 0 and tried < 400:
                j = int((b + shift + t * a) % 80)
                if (j in pool) and (j not in used_local):
                    if sign > 0:
                        if used_plus[axis_kind][j] < quota_plus[axis_kind][j]:
                            picked.append((j, +1))
                            used_local.add(j)
                            used_plus[axis_kind][j] += 1
                            count -= 1
                    else:
                        if used_minus[axis_kind][j] < quota_minus[axis_kind][j]:
                            picked.append((j, -1))
                            used_local.add(j)
                            used_minus[axis_kind][j] += 1
                            count -= 1
                t += 1
                tried += 1
            # fallback: fill remaining using available pool respecting quotas where possible
            sweep = list(pool)
            idx = 0
            while count > 0 and idx < len(sweep):
                j = int(sweep[idx])
                if j not in used_local:
                    if sign > 0 and used_plus[axis_kind][j] < quota_plus[axis_kind][j]:
                        picked.append((j, +1))
                        used_local.add(j)
                        used_plus[axis_kind][j] += 1
                        count -= 1
                    elif sign < 0 and used_minus[axis_kind][j] < quota_minus[axis_kind][j]:
                        picked.append((j, -1))
                        used_local.add(j)
                        used_minus[axis_kind][j] += 1
                        count -= 1
                idx += 1
            # final fallback: allow slight quota overflow to guarantee fill
            idx = 0
            while count > 0 and idx < len(sweep):
                j = int(sweep[idx])
                if j not in used_local:
                    if sign > 0:
                        picked.append((j, +1))
                        used_local.add(j)
                        used_plus[axis_kind][j] += 1
                        count -= 1
                    else:
                        picked.append((j, -1))
                        used_local.add(j)
                        used_minus[axis_kind][j] += 1
                        count -= 1
                idx += 1

        # plus then minus with distinct phase shifts for Latin stepping
        try_pick(count=need_pos, sign=+1, pool=pos_pool, shift=0)
        try_pick(count=need_neg, sign=-1, pool=neg_pool, shift=37)
        return picked

    def _coprime_stride_list(self) -> List[int]:
        return [
            1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
            41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79
        ]

    def _dsu_order(self, seed: int = 7) -> List[int]:
        # Construct a cyclic order on Z_80 guided by a small difference set D
        D = [1, 3, 4, 7, 9, 10, 13, 17]
        order: List[int] = []
        seen = set()
        cur = seed % 80
        while len(order) < 80:
            if cur not in seen:
                order.append(cur)
                seen.add(cur)
            # step using cycling differences; ensure progress if collision
            for d in D:
                nxt = (cur + d) % 80
                if nxt not in seen:
                    cur = nxt
                    break
            else:
                cur = (cur + 1) % 80
        return order
