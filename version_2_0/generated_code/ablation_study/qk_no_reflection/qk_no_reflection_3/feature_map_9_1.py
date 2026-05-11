import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Sequence, Tuple


class HCHEchoCZ2TriPH128FeatureMap(BaseFeatureMap):
    """H-CH-Echo-CZ2Tri-PH128 feature map.

    Hadamard-primed, echo-style linear encoding with degree-2 commuting CZ entanglers.
    Implements Paley-128 sign-balanced weighted uploads and head-orthogonal axis masks.

    Args:
        n_qubits (int): total number of qubits (data + optional head ancillas)
        head_ancillas (int, optional): number of ancilla qubits used to coherently superpose H=2**head_ancillas heads.
            Defaults are chosen automatically based on n_qubits to keep at least 2 data qubits.
        features_per_slot (int, optional): m, number of PCA features used per qubit/axis/half (L1 normalization uses m).
            Must be an even number. Default: 6.
        far_offset (int, optional): E_far offset for entangler; if None, an expander-like coprime offset is chosen.
            Default: None.
    """

    def __init__(
        self,
        n_qubits: int,
        head_ancillas: int | None = None,
        features_per_slot: int = 6,
        far_offset: int | None = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # choose head ancillas conservatively so at least 2 data wires remain
        if head_ancillas is None:
            # prefer 2 ancillas when possible (4 heads) for Q >= 6
            if n_qubits >= 6:
                head_ancillas = 2
            elif n_qubits >= 4:
                head_ancillas = 1
            else:
                head_ancillas = 0
        head_ancillas = int(max(0, min(head_ancillas, max(0, n_qubits - 2))))
        self.head_ancillas: int = head_ancillas

        # data wires count
        self._Qd: int = max(2, n_qubits - self.head_ancillas)
        # effective heads H=2^a
        self._H: int = 1 << self.head_ancillas

        # features per slot (m) must be even
        if features_per_slot <= 0:
            features_per_slot = 6
        if features_per_slot % 2 == 1:
            features_per_slot += 1
        self.features_per_slot: int = int(features_per_slot)

        # encoding strengths
        self._gamma: float = np.pi        # Z-phase scale
        self._eta: float = np.pi / 2.0    # X/Y rotation scale

        # layers for full two-axis coverage before reuse: ceil(80/(2*Qd))
        self._L: int = int(math.ceil(80.0 / (2.0 * self._Qd)))
        if self._L < 1:
            self._L = 1

        # choose far offset coprime to Qd and ~ Qd/3
        self._far_offset: int = self._choose_far_offset(self._Qd) if far_offset is None else int(far_offset)
        if math.gcd(self._far_offset, self._Qd) != 1:
            self._far_offset = self._choose_far_offset(self._Qd)

        # Precompute Paley-modulated Hadamard F in {±1}^{128 x 80}
        self._F: np.ndarray = self._paley_128_first80()

        # Base m-sequence (maximal length 127) for axis masks
        self._mseq: List[int] = self._lfsr_mseq_127()

        # coprimes to 80 for Latin supports (odd and not divisible by 5)
        self._coprimes80: List[int] = [a for a in range(1, 80, 2) if math.gcd(a, 80) == 1]

    # ----------------- helpers -----------------
    @staticmethod
    def _hadamard_2k(n: int) -> np.ndarray:
        """Sylvester-type Walsh-Hadamard of size n (n is power of 2)."""
        H = np.array([[1]], dtype=int)
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H

    @staticmethod
    def _paley_row_signs_128() -> np.ndarray:
        """Paley modulation vector length 128 using Legendre symbol mod 127.
        First entry +1; entries 1..127 from quadratic residues modulo 127.
        """
        p = 127
        residues = set((i * i) % p for i in range(1, (p // 2) + 1))
        signs = [1]
        for k in range(1, 128):
            signs.append(1 if (k % p) in residues else -1)
        return np.array(signs, dtype=int)

    def _paley_128_first80(self) -> np.ndarray:
        H = self._hadamard_2k(128)  # ±1 matrix
        paley = self._paley_row_signs_128()
        F = (paley[:, None] * H[:, :80]).astype(int)  # 128 x 80, entries ±1
        return F

    @staticmethod
    def _lfsr_mseq_127() -> List[int]:
        """Generate a maximal-length m-sequence of length 127 using taps for x^7 + x^6 + 1.
        Returns a list of 0/1 of length 127.
        """
        # 7-bit LFSR state, nonzero seed
        state = [1, 1, 1, 1, 1, 1, 1]
        taps = (6, 5)  # zero-based index taps for x^7 + x^6 + 1
        seq = []
        for _ in range(127):
            out = state[-1]
            seq.append(out)
            fb = state[taps[0]] ^ state[taps[1]]
            state = [fb] + state[:-1]
        return seq

    @staticmethod
    def _bitlist(val: int, width: int) -> List[bool]:
        return [bool((val >> i) & 1) for i in range(width)]

    @staticmethod
    def _permute_indices(length: int, layer: int) -> List[int]:
        """Logical reindexing π_ℓ: alternate between identity, cyclic shift, and perfect shuffle."""
        if length <= 1:
            return list(range(length))
        mode = layer % 3
        if mode == 0:
            # identity
            return list(range(length))
        elif mode == 1:
            # cyclic shift by layer
            s = layer % length
            return [(i + s) % length for i in range(length)]
        else:
            # perfect shuffle: i -> (2*i) mod (n-1), last fixed
            n = length
            perm = [(2 * i) % (n - 1) if i < n - 1 else n - 1 for i in range(n)]
            return perm

    @staticmethod
    def _pair_edges(indices: Sequence[int], offset: int) -> List[Tuple[int, int]]:
        """Build a 1-factor pairing i -> i+offset (mod n) using every other start to avoid duplicate pairs."""
        n = len(indices)
        if n < 2:
            return []
        pairs = []
        used = set()
        for i in range(n):
            j = (i + offset) % n
            a, b = (indices[i], indices[j])
            key = tuple(sorted((a, b)))
            if a == b or key in used:
                continue
            pairs.append((a, b))
            used.add(key)
        # condense to a matching (no shared vertices) greedily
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
        # find nearest odd offset coprime to n and not equal to 1,2
        for d in range(n):
            for cand in (target - d, target + d):
                if cand <= 0 or cand >= n:
                    continue
                if cand in (1, 2):
                    continue
                if math.gcd(cand, n) == 1:
                    return cand
        return 3 if math.gcd(3, n) == 1 else 1

    def _slot_row_index(self, h: int, layer: int, q: int, axis_code: int, half_code: int) -> int:
        # deterministic pseudo-random ledger mapping to 0..127
        val = (37 * (h + 1) + 57 * (layer + 1) + 73 * (q + 1) + 11 * axis_code + 19 * half_code)
        return int(val % 128)

    def _latin_indices(
        self,
        row: int,
        sign: int,
        salt: int,
        count: int,
    ) -> List[int]:
        """Pick 'count' indices from positions where F[row,:] == sign, using an arithmetic progression
        with a step coprime to 80 (Latin support)."""
        positions = [i for i in range(80) if int(self._F[row, i]) == int(sign)]
        if not positions:
            return []
        step = self._coprimes80[salt % len(self._coprimes80)]
        start = (salt * 7) % len(positions)
        sel = []
        idx = start
        for _ in range(count):
            sel.append(positions[idx % len(positions)])
            idx += step
        return sel

    def _weighted_upload(self, x: np.ndarray, h: int, layer: int, q: int, axis_code: int, half_code: int) -> float:
        """Compute <w,x>/m for slot using Paley-128 sign-balanced supports."""
        row = self._slot_row_index(h=h, layer=layer, q=q, axis_code=axis_code, half_code=half_code)
        m = self.features_per_slot
        half = m // 2
        salt_plus = (h + 5 * layer + 3 * q + 2 * axis_code + 7 * half_code) & 0x7FFFFFFF
        salt_minus = (salt_plus + 11) & 0x7FFFFFFF
        I_plus = self._latin_indices(row=row, sign=+1, salt=salt_plus, count=half)
        I_minus = self._latin_indices(row=row, sign=-1, salt=salt_minus, count=half)
        # disjointness guard
        I_minus = [i for i in I_minus if i not in I_plus]
        while len(I_minus) < half:
            # backfill from remaining negative positions
            I_minus.append((I_minus[-1] + 3) % 80 if I_minus else ((salt_minus + 1) % 80))
        s_plus = float(np.sum(x[I_plus])) if len(I_plus) > 0 else 0.0
        s_minus = float(np.sum(x[I_minus])) if len(I_minus) > 0 else 0.0
        return (s_plus - s_minus) / float(m)

    def _axis_mask_for_head(self, head: int, Qd: int) -> List[str]:
        """Head-orthogonal axis mask χ_h over data qubits using cyclic shifts of m-sequence mapped to {X,Y}."""
        # shift amount derived from relatively prime stride to 127
        stride = 19
        shift = (head * stride) % 127
        mask = []
        for q in range(Qd):
            bit = self._mseq[(q + shift) % 127]
            mask.append('X' if bit == 1 else 'Y')
        return mask

    def _entangler_layer(self, data_wires: List[int], layer: int, permuted: List[int]) -> None:
        # degree-2 commuting CZ: union of ring and (d2 or far), alternating per layer
        Qd = len(data_wires)
        if Qd < 2:
            return
        # Build mapping from logical indices to actual wires via permuted order
        wires_order = [data_wires[i] for i in permuted]
        ring_pairs_idx = self._pair_edges(list(range(Qd)), offset=1)
        if layer % 2 == 0:
            other_pairs_idx = self._pair_edges(list(range(Qd)), offset=2)
        else:
            other_pairs_idx = self._pair_edges(list(range(Qd)), offset=self._far_offset)
        # Apply CZ on ring pairs
        for a_idx, b_idx in ring_pairs_idx:
            qml.CZ(wires=[wires_order[a_idx], wires_order[b_idx]])
        # Apply CZ on other matching
        for a_idx, b_idx in other_pairs_idx:
            qml.CZ(wires=[wires_order[a_idx], wires_order[b_idx]])

    # ----------------- main circuit -----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a single sample reduced to 80 PCA features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # safety: ensure x length 80
        if x is None:
            x = np.zeros((80,), dtype=float)
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] < 80:
            # pad with zeros if shorter
            pad = np.zeros((80 - x.shape[0],), dtype=float)
            x = np.concatenate([x, pad], axis=0)
        elif x.shape[0] > 80:
            x = x[:80]

        wires = list(range(self.n_qubits))
        anc_wires: List[int] = wires[: self.head_ancillas]
        data_wires: List[int] = wires[self.head_ancillas :]
        Qd = len(data_wires)
        H_heads = self._H

        # Prepare coherent head superposition on ancillas (if any)
        for w in anc_wires:
            qml.Hadamard(wires=w)

        # Hadamard priming on data register
        for w in data_wires:
            qml.Hadamard(wires=w)

        # Logical layers
        for layer in range(self._L):
            perm = self._permute_indices(Qd, layer)

            # Axis masks per head (χ_h)
            head_axis_masks = [self._axis_mask_for_head(h, Qd) for h in range(H_heads)]

            # Half A: RZ then R_{χ}
            for h in range(H_heads):
                ctrl_vals = self._bitlist(h, self.head_ancillas) if self.head_ancillas > 0 else []
                for q in range(Qd):
                    w = data_wires[perm[q]]
                    # Z-axis upload
                    valA_Z = self._weighted_upload(x=x, h=h, layer=layer, q=q, axis_code=0, half_code=0)
                    thetaA = (self._gamma / 2.0) * valA_Z
                    op = qml.RZ(phi=thetaA, wires=w)
                    if self.head_ancillas > 0:
                        qml.ctrl(op, control=anc_wires, control_values=ctrl_vals)
                    else:
                        op
                    # X/Y-axis upload
                    axis = head_axis_masks[h][q]
                    valA_XY = self._weighted_upload(x=x, h=h, layer=layer, q=q, axis_code=1, half_code=0)
                    phiA = (self._eta / 2.0) * valA_XY
                    if axis == 'X':
                        op2 = qml.RX(phi=phiA, wires=w)
                    else:
                        op2 = qml.RY(phi=phiA, wires=w)
                    if self.head_ancillas > 0:
                        qml.ctrl(op2, control=anc_wires, control_values=ctrl_vals)
                    else:
                        op2

            # Shared entangler (commuting CZ unions) applied once per layer
            self._entangler_layer(data_wires=data_wires, layer=layer, permuted=perm)

            # Half B: R_{χ} then RZ
            for h in range(H_heads):
                ctrl_vals = self._bitlist(h, self.head_ancillas) if self.head_ancillas > 0 else []
                for q in range(Qd):
                    w = data_wires[perm[q]]
                    axis = head_axis_masks[h][q]
                    valB_XY = self._weighted_upload(x=x, h=h, layer=layer, q=q, axis_code=1, half_code=1)
                    phiB = (self._eta / 2.0) * valB_XY
                    if axis == 'X':
                        op1 = qml.RX(phi=phiB, wires=w)
                    else:
                        op1 = qml.RY(phi=phiB, wires=w)
                    if self.head_ancillas > 0:
                        qml.ctrl(op1, control=anc_wires, control_values=ctrl_vals)
                    else:
                        op1
                    valB_Z = self._weighted_upload(x=x, h=h, layer=layer, q=q, axis_code=0, half_code=1)
                    thetaB = (self._gamma / 2.0) * valB_Z
                    op2 = qml.RZ(phi=thetaB, wires=w)
                    if self.head_ancillas > 0:
                        qml.ctrl(op2, control=anc_wires, control_values=ctrl_vals)
                    else:
                        op2

        # No measurements here; base class handles device execution elsewhere.
