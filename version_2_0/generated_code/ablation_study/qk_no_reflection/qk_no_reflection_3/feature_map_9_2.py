import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Sequence, Tuple, Dict


class HCHEchoCZ2TriPH128LRAMPDFeatureMap(BaseFeatureMap):
    """H-CH-Echo-CZ2Tri-PH128-LRAM+PairDecorr feature map.

    Hadamard-primed coherent heads with echo encoding, degree-2 commuting CZ unions,
    Paley-128 sign-balanced uploads, layer-rotated axis masks, and A/B row-pair decorrelation.

    Args:
        n_qubits (int): total number of qubits (ancillas + data)
        head_ancillas (int | None): number of ancilla qubits to create H=2**head_ancillas coherent heads.
            Defaults to 2 when n_qubits >= 6, 1 when n_qubits >= 4, else 0. Capped so at least 2 data qubits remain.
        features_per_slot (int): m, number of PCA features used per qubit/axis/half (must be even). Default: 6.
        far_offset (int | None): far matching offset for entangler; if None, chosen coprime to Q and near Q/3.
    """

    def __init__(
        self,
        n_qubits: int,
        head_ancillas: int | None = None,
        features_per_slot: int = 6,
        far_offset: int | None = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)

        # choose ancillas: target 2 for >=6 qubits, else keep >=2 data qubits
        if head_ancillas is None:
            if self.n_qubits >= 6:
                head_ancillas = 2
            elif self.n_qubits >= 4:
                head_ancillas = 1
            else:
                head_ancillas = 0
        head_ancillas = int(max(0, min(head_ancillas, max(0, self.n_qubits - 2))))
        self.head_ancillas: int = head_ancillas
        self._H: int = 1 << self.head_ancillas

        # data wires count
        self._Qd: int = max(2, self.n_qubits - self.head_ancillas)

        # features per slot (even)
        if features_per_slot <= 0:
            features_per_slot = 6
        if features_per_slot % 2 == 1:
            features_per_slot += 1
        self.features_per_slot: int = int(features_per_slot)

        # fixed linear scales
        self._gamma: float = float(np.pi)          # Z phase
        self._eta: float = float(np.pi / 2.0)      # X/Y rotation

        # layers for full two-axis touch before reuse
        self._L: int = int(math.ceil(80.0 / (2.0 * self._Qd)))
        if self._L < 1:
            self._L = 1

        # choose far offset coprime to Qd and near Qd/3
        self._far_offset: int = (
            self._choose_far_offset(self._Qd) if far_offset is None else int(far_offset)
        )
        if math.gcd(self._far_offset, self._Qd) != 1:
            self._far_offset = self._choose_far_offset(self._Qd)

        # Paley-modulated Hadamard matrix F in {±1}^{128 x 80}
        self._F: np.ndarray = self._paley_128_first80()

        # base maximal-length m-sequence (127) for axis masks
        self._mseq: List[int] = self._lfsr_mseq_127()

        # coprimes to 80 (odd not divisible by 5) for Latin strides
        self._coprimes80: List[int] = [a for a in range(1, 80, 2) if math.gcd(a, 80) == 1]

    # ----------------- Paley-128 and sequences -----------------
    @staticmethod
    def _hadamard_2k(n: int) -> np.ndarray:
        H = np.array([[1]], dtype=int)
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H

    @staticmethod
    def _paley_row_signs_128() -> np.ndarray:
        # Legendre symbol mod 127; index 0 set to +1
        p = 127
        residues = set((i * i) % p for i in range(1, (p // 2) + 1))
        signs = [1]
        for k in range(1, 128):
            signs.append(1 if (k % p) in residues else -1)
        return np.array(signs, dtype=int)

    def _paley_128_first80(self) -> np.ndarray:
        H = self._hadamard_2k(128)
        paley = self._paley_row_signs_128()
        F = (paley[:, None] * H[:, :80]).astype(int)
        return F

    @staticmethod
    def _lfsr_mseq_127() -> List[int]:
        # LFSR for polynomial x^7 + x^6 + 1 (length 127)
        state = [1, 1, 1, 1, 1, 1, 1]
        taps = (6, 5)
        seq = []
        for _ in range(127):
            out = state[-1]
            seq.append(out)
            fb = state[taps[0]] ^ state[taps[1]]
            state = [fb] + state[:-1]
        return seq

    # ----------------- permutations and pairings -----------------
    @staticmethod
    def _bit_reverse_order(n: int) -> List[int]:
        if n <= 1:
            return list(range(n))
        width = int(math.ceil(math.log2(n)))
        def revbits(i: int) -> int:
            r = 0
            for _ in range(width):
                r = (r << 1) | (i & 1)
                i >>= 1
            return r
        # sort indices by their bit-reversed value to get a permutation
        indices = list(range(n))
        indices.sort(key=lambda i: revbits(i))
        return indices

    @staticmethod
    def _perfect_shuffle_order(n: int) -> List[int]:
        if n <= 2:
            return list(range(n))
        return [(2 * i) % (n - 1) if i < n - 1 else n - 1 for i in range(n)]

    @staticmethod
    def _permute_indices(length: int, layer: int) -> List[int]:
        mode = layer % 3
        if mode == 0:
            # cyclic shift by layer
            s = layer % max(1, length)
            return [(i + s) % length for i in range(length)]
        elif mode == 1:
            # bit-reversal-like ordering
            return HCHEchoCZ2TriPH128LRAMPDFeatureMap._bit_reverse_order(length)
        else:
            # perfect shuffle
            return HCHEchoCZ2TriPH128LRAMPDFeatureMap._perfect_shuffle_order(length)

    @staticmethod
    def _pair_edges(indices: Sequence[int], offset: int) -> List[Tuple[int, int]]:
        n = len(indices)
        if n < 2:
            return []
        pairs = []
        used = set()
        for i in range(n):
            j = (i + offset) % n
            a, b = (indices[i], indices[j])
            if a == b:
                continue
            key = tuple(sorted((a, b)))
            if key in used:
                continue
            pairs.append((a, b))
            used.add(key)
        # reduce to a proper matching (no shared vertices)
        final = []
        seen = set()
        for a, b in pairs:
            if a in seen or b in seen:
                continue
            final.append((a, b))
            seen.add(a)
            seen.add(b)
        return final

    @staticmethod
    def _choose_far_offset(n: int) -> int:
        if n <= 2:
            return 1
        target = max(1, int(round(n / 3)))
        for d in range(n + 1):
            for cand in (target - d, target + d):
                if cand <= 0 or cand >= n:
                    continue
                if cand in (1, 2):
                    continue
                if math.gcd(cand, n) == 1:
                    return cand
        return 3 if math.gcd(3, n) == 1 else 1

    # ----------------- Paley rows and Latin supports -----------------
    @staticmethod
    def _sigma_row(row: int) -> int:
        # A/B row-pair decorrelation via XOR 64
        return int((row ^ 64) % 128)

    def _slot_row_index_base(self, h: int, layer: int, q: int, axis_code: int) -> int:
        # deterministic pseudo-random ledger mapping to 0..127 minimizing reuse
        # axis_code: 0 for Z, 1 for XY
        val = 97 * (h + 1) + 131 * (layer + 1) + 53 * (q + 1) + 17 * (axis_code + 1)
        return int(val % 128)

    def _latin_pick(
        self,
        row: int,
        sign: int,
        salt: int,
        count: int,
        avoid: set | None = None,
    ) -> List[int]:
        positions = [i for i in range(80) if int(self._F[row, i]) == int(sign)]
        if not positions:
            return []
        step = self._coprimes80[salt % len(self._coprimes80)]
        start = (salt * 7) % len(positions)
        out: List[int] = []
        k = 0
        while len(out) < count and k < 4 * len(positions):
            idx = positions[(start + k * step) % len(positions)]
            if avoid is None or idx not in avoid:
                out.append(idx)
            k += 1
        # fallback fill if needed
        if len(out) < count:
            for i in positions:
                if avoid is not None and i in avoid:
                    continue
                out.append(i)
                if len(out) >= count:
                    break
        return out[:count]

    def _slot_values_AB(
        self,
        x: np.ndarray,
        h: int,
        layer: int,
        q: int,
        axis_code: int,
    ) -> Tuple[float, float]:
        # base row for half A and paired row for half B
        rowA = self._slot_row_index_base(h=h, layer=layer, q=q, axis_code=axis_code)
        rowB = self._sigma_row(rowA)
        m = self.features_per_slot
        half = m // 2
        saltA = (h * 101 + layer * 41 + q * 13 + axis_code * 7) & 0x7FFFFFFF
        saltB = (saltA ^ 0xA5A5A5) & 0x7FFFFFFF
        # build A supports
        Iplus_A = self._latin_pick(row=rowA, sign=+1, salt=saltA + 1, count=half, avoid=None)
        Iminus_A = self._latin_pick(row=rowA, sign=-1, salt=saltA + 3, count=half, avoid=None)
        usedA = set(Iplus_A) | set(Iminus_A)
        sA = float(np.sum(x[Iplus_A]) - np.sum(x[Iminus_A])) / float(m)
        # build B supports disjoint from A
        Iplus_B = self._latin_pick(row=rowB, sign=+1, salt=saltB + 5, count=half, avoid=usedA)
        Iminus_B = self._latin_pick(row=rowB, sign=-1, salt=saltB + 7, count=half, avoid=usedA)
        sB = float(np.sum(x[Iplus_B]) - np.sum(x[Iminus_B])) / float(m)
        return sA, sB

    # ----------------- axis masks -----------------
    def _axis_mask_layer(self, Qd: int, h: int, layer: int) -> List[str]:
        # χ_{h,ℓ}(q) = χ0((q+h+ℓ) mod Q), map 1->X, 0->Y
        mask: List[str] = []
        for q in range(Qd):
            bit = self._mseq[(q + h + layer) % 127]
            mask.append('X' if bit == 1 else 'Y')
        return mask

    # ----------------- entangler -----------------
    def _entangler_layer(self, data_wires: List[int], layer: int, permuted: List[int]) -> None:
        Qd = len(data_wires)
        if Qd < 2:
            return
        wires_order = [data_wires[i] for i in permuted]
        ring_pairs_idx = self._pair_edges(list(range(Qd)), offset=1)
        if layer % 2 == 0:
            other_pairs_idx = self._pair_edges(list(range(Qd)), offset=2)
        else:
            other_pairs_idx = self._pair_edges(list(range(Qd)), offset=self._far_offset)
        for a_idx, b_idx in ring_pairs_idx:
            qml.CZ(wires=[wires_order[a_idx], wires_order[b_idx]])
        for a_idx, b_idx in other_pairs_idx:
            qml.CZ(wires=[wires_order[a_idx], wires_order[b_idx]])

    # ----------------- utility -----------------
    @staticmethod
    def _bitlist(val: int, width: int) -> List[bool]:
        return [bool((val >> i) & 1) for i in range(width)]

    # ----------------- main circuit -----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # normalize shape
        if x is None:
            x = np.zeros((80,), dtype=float)
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] < 80:
            x = np.concatenate([x, np.zeros((80 - x.shape[0],), dtype=float)], axis=0)
        elif x.shape[0] > 80:
            x = x[:80]

        wires = list(range(self.n_qubits))
        anc_wires: List[int] = wires[: self.head_ancillas]
        data_wires: List[int] = wires[self.head_ancillas :]
        Qd = len(data_wires)
        H_heads = self._H

        # prepare coherent heads
        for wa in anc_wires:
            qml.Hadamard(wires=wa)

        # Hadamard priming on data
        for wd in data_wires:
            qml.Hadamard(wires=wd)

        # precompute control bit patterns
        head_ctrl_bits: Dict[int, List[bool]] = {
            h: self._bitlist(h, self.head_ancillas) for h in range(H_heads)
        }

        # layers
        for layer in range(self._L):
            perm = self._permute_indices(Qd, layer)
            axis_masks = [self._axis_mask_layer(Qd=Qd, h=h, layer=layer) for h in range(H_heads)]

            # Half A: RZ then R_{χ}
            for h in range(H_heads):
                ctrl_vals = head_ctrl_bits[h] if self.head_ancillas > 0 else None
                for q in range(Qd):
                    w = data_wires[perm[q]]
                    # Z upload (half A value)
                    valA_Z, _ = self._slot_values_AB(x=x, h=h, layer=layer, q=q, axis_code=0)
                    thetaA = (self._gamma / 2.0) * valA_Z
                    if self.head_ancillas > 0:
                        qml.ctrl(qml.RZ, control=anc_wires, control_values=ctrl_vals)(phi=thetaA, wires=w)
                    else:
                        qml.RZ(phi=thetaA, wires=w)
                    # X/Y upload (half A value)
                    valA_XY, _ = self._slot_values_AB(x=x, h=h, layer=layer, q=q, axis_code=1)
                    phiA = (self._eta / 2.0) * valA_XY
                    axis = axis_masks[h][q]
                    if axis == 'X':
                        if self.head_ancillas > 0:
                            qml.ctrl(qml.RX, control=anc_wires, control_values=ctrl_vals)(phi=phiA, wires=w)
                        else:
                            qml.RX(phi=phiA, wires=w)
                    else:
                        if self.head_ancillas > 0:
                            qml.ctrl(qml.RY, control=anc_wires, control_values=ctrl_vals)(phi=phiA, wires=w)
                        else:
                            qml.RY(phi=phiA, wires=w)

            # Shared entangler
            self._entangler_layer(data_wires=data_wires, layer=layer, permuted=perm)

            # Half B: R_{χ} then RZ
            for h in range(H_heads):
                ctrl_vals = head_ctrl_bits[h] if self.head_ancillas > 0 else None
                for q in range(Qd):
                    w = data_wires[perm[q]]
                    axis = axis_masks[h][q]
                    # X/Y upload (half B, paired row and disjoint from A)
                    _, valB_XY = self._slot_values_AB(x=x, h=h, layer=layer, q=q, axis_code=1)
                    phiB = (self._eta / 2.0) * valB_XY
                    if axis == 'X':
                        if self.head_ancillas > 0:
                            qml.ctrl(qml.RX, control=anc_wires, control_values=ctrl_vals)(phi=phiB, wires=w)
                        else:
                            qml.RX(phi=phiB, wires=w)
                    else:
                        if self.head_ancillas > 0:
                            qml.ctrl(qml.RY, control=anc_wires, control_values=ctrl_vals)(phi=phiB, wires=w)
                        else:
                            qml.RY(phi=phiB, wires=w)
                    # Z upload (half B, paired row and disjoint from A)
                    _, valB_Z = self._slot_values_AB(x=x, h=h, layer=layer, q=q, axis_code=0)
                    thetaB = (self._gamma / 2.0) * valB_Z
                    if self.head_ancillas > 0:
                        qml.ctrl(qml.RZ, control=anc_wires, control_values=ctrl_vals)(phi=thetaB, wires=w)
                    else:
                        qml.RZ(phi=thetaB, wires=w)

        # no measurements here
