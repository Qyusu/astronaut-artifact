import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil
from typing import Dict, List, Tuple, Optional


class HCH_Echo_CZ2Tri3Z_UFFeatureMap(BaseFeatureMap):
    """H-CH-Echo-CZ2Tri+3Z-UF feature map.

    Implements Hadamard-primed, echo-ordered linear encoders with degree-2 commuting CZ
    entanglers, sparse 3-body Z gadgets, and a deterministic Uniformity-Fair schedule
    using a Paley-modulated Walsh-Hadamard (128 x 80) assignment.

    The circuit is dynamically generated for any number of qubits. Defaults are tuned for
    n_qubits=10 on a noiseless simulator.

    Args:
        n_qubits (int): number of qubits (wires)
        num_layers (Optional[int]): number of layers L; if None, set to ceil(80/(2*Q))
        m (int): fan-in (nonzero features per slot), must be even; default 6
        num_heads (int): number of coherent heads (implemented sequentially); default 2

    Notes:
        - Encodings are strictly linear in x and balanced (+/-) within each slot.
        - No measurements are applied in this feature map.
    """

    # fixed constants per design (do not expose as init args)
    _GAMMA: float = np.pi           # scaling for Z-encoders
    _ETA: float = np.pi / 2.0       # scaling for X/RY-encoders
    _ZETA: float = np.pi / 12.0     # 3-Z phase

    def __init__(self, n_qubits: int, num_layers: Optional[int] = None, m: int = 6, num_heads: int = 2) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.Q: int = n_qubits
        self.m: int = int(m if m is not None else 6)
        if self.m % 2 != 0:
            # ensure balanced +/- selections
            self.m += 1
        self.H: int = int(num_heads if num_heads is not None else 2)
        # default L = ceil(80/(2Q)), at least 1
        self.L: int = int(num_layers if num_layers is not None else max(1, ceil(80 / (2 * max(1, self.Q)))))

        # Precompute Paley-modulated H_128 (first 80 columns) and support indices
        self._F_128x80: np.ndarray = self._build_paley_hadamard_128x80()
        self._plus_support: List[np.ndarray] = [np.where(self._F_128x80[r] > 0)[0] for r in range(128)]
        self._minus_support: List[np.ndarray] = [np.where(self._F_128x80[r] < 0)[0] for r in range(128)]

        # Precompute layer permutations and far offsets
        self._permutations: List[List[int]] = [self._layer_permutation(ell) for ell in range(self.L)]
        self._far_offsets: List[int] = [self._far_offset(ell) for ell in range(self.L)]

        # Axis masks per head using an LFSR m-sequence mapped to {X, Y}
        self._axis_mask: Dict[Tuple[int, int], str] = self._build_axis_masks()

        # Ledger: precompute sparse supports (index, sign) for each slot
        # slot key: (h, ell, q, axis_kind, half) with axis_kind in {"Z", "CHI"}, half in {"A", "B"}
        self._weights: Dict[Tuple[int, int, int, str, str], List[Tuple[int, int]]] = {}
        self._build_uniformity_fair_ledger()

    # ------------------------ core public API ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0, 1].
        """
        Q = self.Q
        # Hadamard priming
        for w in range(Q):
            qml.Hadamard(wires=w)

        # layers
        for ell in range(self.L):
            pi = self._permutations[ell]
            d_far = self._far_offsets[ell]

            # per head
            for h in range(self.H):
                # Half A encoders (echo ordering): RZ(theta_A/2) then R_chi(phi_A/2)
                for q in range(Q):
                    wZ_A = self._weights[(h, ell, q, "Z", "A")]
                    wC_A = self._weights[(h, ell, q, "CHI", "A")]
                    thA = (self._GAMMA / 2.0) * (self._weighted_sum(wZ_A, x) / self.m)
                    phA = (self._ETA / 2.0) * (self._weighted_sum(wC_A, x) / self.m)
                    wire = pi[q]
                    # echo half-factor
                    qml.RZ(phi=0.5 * thA, wires=wire)
                    axis = self._axis_mask[(h, q)]
                    if axis == "X":
                        qml.RX(phi=0.5 * phA, wires=wire)
                    else:
                        qml.RY(phi=0.5 * phA, wires=wire)

                # shared entangler for this layer (degree-2 commuting CZs)
                # ring 1-factor (offset=1), alternating parity
                ring_pairs = self._matching_by_offset(offset=1, parity=(ell % 2))
                for (i, j) in ring_pairs:
                    qml.CZ(wires=[pi[i], pi[j]])

                # second 1-factor: distance-2 on even layers, far on odd layers
                if (ell % 2) == 0:
                    other_pairs = self._matching_by_offset(offset=2, parity=((ell + 1) % 2))
                else:
                    other_pairs = self._matching_by_offset(offset=d_far, parity=((ell + 1) % 2))
                for (i, j) in other_pairs:
                    qml.CZ(wires=[pi[i], pi[j]])

                # sparse commuting 3-Z gadgets on even layers (ell even)
                if (ell % 2) == 0 and Q >= 3:
                    triples = self._disjoint_triples(pi=pi, d_far=d_far)
                    if triples:
                        phi_3z = 2.0 * self._ZETA  # MultiRZ applies exp(-i phi/2 Z...)
                        for (a, b, c) in triples:
                            qml.MultiRZ(theta=phi_3z, wires=[a, b, c])

                # Half B encoders (echo ordering): R_chi(phi_B/2) then RZ(theta_B/2)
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

    # ------------------------ helper functions ------------------------
    def _weighted_sum(self, support: List[Tuple[int, int]], x: np.ndarray) -> float:
        # support: list of (index, sign), sign in {+1, -1}
        s = 0.0
        for idx, sgn in support:
            s += float(sgn) * float(x[idx])
        return s

    def _build_paley_hadamard_128x80(self) -> np.ndarray:
        # Build Sylvester-type Walsh-Hadamard H_128 with entries in {+1, -1}
        def hadamard(n: int) -> np.ndarray:
            H = np.array([[1]], dtype=int)
            k = 1
            while k < n:
                H = np.block([[H, H], [H, -H]])
                k *= 2
            return H

        H128 = hadamard(128)
        # Paley modulation via quadratic-residue signs modulo 127
        paley = np.ones(128, dtype=int)
        p = 127
        residues = set((r * r) % p for r in range(1, (p // 2) + 1))
        for i in range(1, 128):
            paley[i] = 1 if ((i % p) in residues) else -1
        F = (paley[:, None] * H128)[:, :80]
        return F.astype(int)

    def _coprime_stride_list(self) -> List[int]:
        # all a in [1, 80) with gcd(a,80)=1, small set sufficient
        return [
            1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
            41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79
        ]

    def _latin_pick(self, row: int, need_pos: int, need_neg: int, a: int, b: int, avoid: Optional[set] = None) -> List[Tuple[int, int]]:
        # Deterministic Latin scheduling to pick balanced indices from a Paley row
        if avoid is None:
            avoid = set()
        pos = self._plus_support[row]
        neg = self._minus_support[row]
        picked: List[Tuple[int, int]] = []
        used = set(avoid)

        def pick_from(pool: np.ndarray, count: int, sign: int, a: int, b: int) -> None:
            nonlocal picked, used
            # sweep candidates j = (b + t*a) % 80, accept if in pool and not used
            pool_set = set(int(v) for v in pool.tolist())
            t = 0
            tried = 0
            while count > 0 and tried < 400:  # hard cap to prevent pathological loops
                j = int((b + t * a) % 80)
                if (j in pool_set) and (j not in used):
                    picked.append((j, sign))
                    used.add(j)
                    count -= 1
                t += 1
                tried += 1

        pick_from(pos, need_pos, +1, a=a, b=b)
        pick_from(neg, need_neg, -1, a=a, b=(b + 37) % 80)  # phase-shift for minus picks
        return picked

    def _build_uniformity_fair_ledger(self) -> None:
        # Build and store supports for each slot with disjoint A/B within slot
        A_list = self._coprime_stride_list()
        # axis_kind: Z or CHI; half: A or B
        for ell in range(self.L):
            for h in range(self.H):
                for q in range(self.Q):
                    for axis_kind in ("Z", "CHI"):
                        # slot base hash for deterministic row/stride/offset selection
                        slot_hash = (13 * h + 17 * ell + 19 * q + (23 if axis_kind == "Z" else 29))
                        a_idx = (slot_hash * 7) % len(A_list)
                        a = A_list[a_idx]
                        rA = (11 * h + 5 * ell + 7 * q + (0 if axis_kind == "Z" else 3)) % 128
                        bA = (31 * h + 37 * ell + 41 * q + (0 if axis_kind == "Z" else 9)) % 80
                        # Half A
                        wA = self._latin_pick(row=rA, need_pos=self.m // 2, need_neg=self.m // 2, a=a, b=bA, avoid=None)
                        self._weights[(h, ell, q, axis_kind, "A")] = wA
                        # Half B (disjoint from A)
                        rB = (rA + 47) % 128  # independent row for B
                        bB = (bA + 53) % 80
                        wA_set = set(idx for idx, _ in wA)
                        wB = self._latin_pick(row=rB, need_pos=self.m // 2, need_neg=self.m // 2, a=a, b=bB, avoid=wA_set)
                        self._weights[(h, ell, q, axis_kind, "B")] = wB

    def _layer_permutation(self, ell: int) -> List[int]:
        # Logical permutation pi_ell(q) = (s*q + b) mod Q, shared across encoders and entanglers
        Q = self.Q
        # choose stride s coprime with Q
        def gcd(a: int, b: int) -> int:
            while b:
                a, b = b, a % b
            return a
        s_candidates = [3, 5, 7, 9, 11, 13, 17]
        s = next((sc for sc in s_candidates if gcd(sc, Q) == 1), 1)
        b = (ell * (ell + 1) // 2) % Q
        return [int((s * i + b) % Q) for i in range(Q)]

    def _far_offset(self, ell: int) -> int:
        # Low-discrepancy far offset schedule; ensure 1 <= d < Q, gcd(d,Q)=1, d != 1,2
        Q = self.Q
        if Q <= 3:
            return 1
        # base multiplier g coprime with Q
        def gcd(a: int, b: int) -> int:
            while b:
                a, b = b, a % b
            return a
        g_candidates = [3, 5, 7, 11, 13, 17, 19]
        g = next((gc for gc in g_candidates if gcd(gc, Q) == 1), 3)
        d = pow(g, ell + 1, Q)
        # fix up degenerate cases
        bad = {0, 1, 2, Q - 1}
        if d in bad or gcd(d, Q) != 1:
            # search next coprime offset
            for k in range(3, Q):
                if gcd(k, Q) == 1 and (k not in bad):
                    d = k
                    break
        return int(d)

    def _matching_by_offset(self, offset: int, parity: int) -> List[Tuple[int, int]]:
        # Perfect matching on ring: pairs (i, i+offset) with i having given parity
        Q = self.Q
        pairs: List[Tuple[int, int]] = []
        start = parity % 2
        for t in range(Q // 2):
            i = (2 * t + start) % Q
            j = (i + offset) % Q
            pairs.append((i, j))
        return pairs

    def _disjoint_triples(self, pi: List[int], d_far: int) -> List[Tuple[int, int, int]]:
        # Greedy selection of disjoint hyperedges T_ell using (2k, 2k+1, 2k + d_far)
        Q = self.Q
        used = set()
        triples: List[Tuple[int, int, int]] = []
        limit = Q  # at most Q candidates
        for k in range(limit):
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

    def _build_axis_masks(self) -> Dict[Tuple[int, int], str]:
        # Build head-specific axis masks chi_h(q) in {X, Y} via an LFSR m-sequence
        Q = self.Q
        H = self.H
        # choose nbits s.t. period >= Q + H
        nbits = 1
        while (2 ** nbits - 1) < (Q + H):
            nbits += 1
        seq = self._lfsr_mseq(nbits=nbits)
        period = len(seq)
        mask: Dict[Tuple[int, int], str] = {}
        # per head cyclic shifts
        for h in range(H):
            shift = (h * 5) % period
            for q in range(Q):
                bit = seq[(q + shift) % period]
                mask[(h, q)] = "X" if bit == 0 else "Y"
        return mask

    def _lfsr_mseq(self, nbits: int) -> List[int]:
        # Simple Galois LFSR producing a maximal(-ish) length sequence; taps chosen as (nbits, 1)
        # This yields period 2^nbits - 1 for many nbits (e.g., 4, 5, 6). Good enough as axis mask.
        taps = [nbits - 1, 0]  # zero-indexed taps (MSB and LSB)
        reg = (1 << nbits) - 1  # nonzero seed
        period = (1 << nbits) - 1
        out: List[int] = []
        for _ in range(period):
            lsb = reg & 1
            out.append(lsb)
            # feedback is XOR of tapped bits
            fb = 0
            for t in taps:
                fb ^= (reg >> t) & 1
            reg >>= 1
            reg |= (fb << (nbits - 1))
        return out
