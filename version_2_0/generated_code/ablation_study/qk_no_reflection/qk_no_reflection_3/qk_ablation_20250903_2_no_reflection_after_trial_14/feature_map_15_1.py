import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from math import gcd
from typing import Dict, List, Tuple


class PLCHEDDSUGrayTriCZFeatureMap(BaseFeatureMap):
    """PL-CHED-DSU-GrayTriCZ feature map class.

    Paley–Legendre coherent echo with DSU+ ledger, Gray/Shuffle/bit-reversal
    logical permutations, and commuting CZ entanglers. Non-trainable, linear
    encodings with global balancing. Designed to be qubit-agnostic.

    Args:
        n_qubits (int): number of data qubits (Q)
        support_size (int, optional): number of nonzero feature weights per slot (m). Must be even. Defaults to 6.
        layer_scale (int, optional): scales the default number of layers L=ceil(80/(2Q)) by this factor. Defaults to 1.
        seed (int, optional): RNG seed for deterministic ledger sampling and masks. Defaults to 7.

    Notes:
        - Uses all 80 PCA features (no compression).
        - Angle scales are fixed: gamma=pi for Z, eta=pi/2 for X/Y (per design).
        - Implements echo halves A/B with complemented X/Y axis masks.
        - Entangler per layer is ring+distance-2 (even layers) and ring+far (odd layers).
    """

    def __init__(self, n_qubits: int, support_size: int = 6, layer_scale: int = 1, seed: int = 7) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.support_size: int = int(support_size)
        self.layer_scale: int = int(layer_scale)
        self.seed: int = int(seed)

        # fixed scales (non-trainable)
        self._gamma: float = float(np.pi)       # Z scale
        self._eta: float = float(np.pi / 2.0)   # X/Y scale

        # validate support_size (even, >=2, <= available per sign ~ 40)
        if self.support_size < 2:
            self.support_size = 2
        if self.support_size % 2 == 1:
            self.support_size += 1
        if self.support_size > 20:
            # keep sparse; 20 ensures per-sign 10 selections << ~40
            self.support_size = 20

        # default number of layers so both axes cover all 80 features before reuse
        base_layers = int(math.ceil(80 / (2 * max(1, self.n_qubits))))
        self.L: int = max(1, base_layers * self.layer_scale)

        # construct Paley-Legendre frame and DSU+ ledger
        self._F80: np.ndarray = self._build_paley_legendre_80()
        self._ledger: Dict[Tuple[int, int, str, str], Dict[str, np.ndarray]] = {}
        self._build_dsu_ledger()

        # axis base mask chi_0 over Q qubits via LFSR-derived pseudo m-sequence (bools: True->RX, False->RY)
        self._chi0: List[bool] = self._build_axis_mask(self.n_qubits)

        # precompute permutation cycle functions
        self._perm_cycle = [self._perm_shuffle, self._perm_inv_shuffle, self._perm_neighbor_swap, self._perm_bit_reverse]

        # far entangler base g (coprime with Q)
        self._g_far: int = self._choose_coprime_base(self.n_qubits)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return

        # Hadamard priming on data qubits
        for q in range(Q):
            qml.Hadamard(wires=q)

        # layer-wise encoding with shared entangler and echo halves
        for ell in range(self.L):
            perm = self._perm_cycle[ell % len(self._perm_cycle)](Q)

            # Half A: RZ then Rchi (RX/RY) with chi = chi0
            for q in range(Q):
                wire = perm[q]
                # Z axis (half A)
                sup_Z = self._ledger[(ell, q, 'Z', 'A')]
                theta_A = 0.5 * self._gamma * (self._support_dot(x, sup_Z) / self.support_size)
                # apply RZ(theta_A/2)
                qml.RZ(phi=theta_A * 0.5, wires=wire)

                # X/RY axis (half A)
                sup_X = self._ledger[(ell, q, 'X', 'A')]
                phi_A = 0.5 * self._eta * (self._support_dot(x, sup_X) / self.support_size)
                # apply Rchi(phi_A/2)
                if self._chi0[q]:
                    qml.RX(phi=phi_A * 0.5, wires=wire)
                else:
                    qml.RY(phi=phi_A * 0.5, wires=wire)

            # Shared entangler (commuting CZs), aligned with same permutation
            self._apply_entangler(perm=perm, ell=ell)

            # Half B: Rchi_bar then RZ with complemented axis mask
            for q in range(Q):
                wire = perm[q]
                # X/RY axis (half B) with chi complement
                sup_XB = self._ledger[(ell, q, 'X', 'B')]
                phi_B = 0.5 * self._eta * (self._support_dot(x, sup_XB) / self.support_size)
                if not self._chi0[q]:
                    qml.RX(phi=phi_B * 0.5, wires=wire)
                else:
                    qml.RY(phi=phi_B * 0.5, wires=wire)

                # Z axis (half B)
                sup_ZB = self._ledger[(ell, q, 'Z', 'B')]
                theta_B = 0.5 * self._gamma * (self._support_dot(x, sup_ZB) / self.support_size)
                qml.RZ(phi=theta_B * 0.5, wires=wire)

    # -----------------------------
    # Internal utilities
    # -----------------------------

    def _build_paley_legendre_80(self) -> np.ndarray:
        """Build F = H_128 * Diag(D) (Paley-Legendre), then prune to first 80 columns.
        Returns:
            np.ndarray: shape (128,80) with entries in {+1,-1}
        """
        # Walsh-Hadamard H_128 (±1)
        H = np.array([[1]], dtype=int)
        while H.shape[0] < 128:
            H = np.block([[H, H], [H, -H]])
        # Legendre symbol mod 127
        p = 127
        D = np.ones(128, dtype=int)
        for j in range(1, 128):
            val = pow(j, (p - 1) // 2, p)
            D[j] = 1 if val == 1 else -1  # val==p-1 -> -1
        # Apply diagonal
        F = (H * D[np.newaxis, :]).astype(int)  # broadcast D across columns
        # take first 80 columns as features 0..79
        F80 = F[:, :80].astype(int)
        return F80

    def _build_dsu_ledger(self) -> None:
        """Build DSU+ ledger assigning rows and balanced supports per slot (ell,q,axis,half).
        Ensures disjoint A/B supports for the same (ell,q,axis) and approximate global uniformity.
        """
        rng = np.random.RandomState(self.seed)
        Q = self.n_qubits
        L = self.L
        m = self.support_size
        half_k = m // 2

        # counters for global uniformization
        total_counts = np.zeros(80, dtype=int)
        axis_total = {"Z": np.zeros(80, dtype=int), "X": np.zeros(80, dtype=int)}
        sign_counts = {
            "Z": {+1: np.zeros(80, dtype=int), -1: np.zeros(80, dtype=int)},
            "X": {+1: np.zeros(80, dtype=int), -1: np.zeros(80, dtype=int)},
        }

        # per-axis/half row pointer with staggered offsets to reduce reuse
        row_ptr = {("Z", "A"): 0, ("Z", "B"): 17, ("X", "A"): 53, ("X", "B"): 91}

        # coprime strides for 80
        coprimes = [a for a in range(1, 80) if gcd(a, 80) == 1]

        def pick_supports(row: int, sign: int, k: int, banned: set, axis: str, stride: int, start: int) -> List[int]:
            # candidates with specified sign
            cols = np.where(self._F80[row] == sign)[0].tolist()
            if not cols:
                return []
            # stride ordering
            ordered = [cols[(start + t * stride) % len(cols)] for t in range(len(cols))]
            chosen: List[int] = []
            for idx in ordered:
                if idx in banned:
                    continue
                # scoring for uniformity: total -> axis_total -> sign_counts
                score = (total_counts[idx], axis_total[axis][idx], sign_counts[axis][sign][idx], idx)
                # greedy pick the next minimal score elements
                # Build a small window to compare few candidates for efficiency
                # Here we simply accept in sequence; counts are updated incrementally outside
                chosen.append(idx)
                if len(chosen) >= k:
                    break
            # if not enough, fill remaining from any available distinct indices
            if len(chosen) < k:
                for idx in cols:
                    if idx in banned or idx in chosen:
                        continue
                    chosen.append(idx)
                    if len(chosen) >= k:
                        break
            return chosen[:k]

        for ell in range(L):
            for q in range(Q):
                for axis in ("Z", "X"):
                    # shared banned set to enforce A/B disjointness per (ell,q,axis)
                    banned_A: set = set()
                    # stride selection parameters (deterministic from seed)
                    # use different seeds for A/B and signs
                    for half in ("A", "B"):
                        row = row_ptr[(axis, half)] % 128
                        row_ptr[(axis, half)] += 1
                        # stride and start
                        stride = coprimes[(ell * 131 + q * 37 + (0 if axis == "Z" else 1) * 13 + (0 if half == "A" else 1) * 7) % len(coprimes)]
                        start = (ell * 97 + q * 29 + (0 if axis == "Z" else 1) * 41 + (0 if half == "A" else 1) * 19) % 80

                        # pick balanced supports
                        plus = pick_supports(row=row, sign=+1, k=half_k, banned=banned_A, axis=axis, stride=stride, start=start)
                        # update temporary banned to keep A/B disjoint within this (ell,q,axis)
                        banned_B = set(banned_A)
                        banned_B.update(plus)
                        minus = pick_supports(row=row, sign=-1, k=half_k, banned=banned_B, axis=axis, stride=stride, start=(start + 11) % 80)

                        # record
                        self._ledger[(ell, q, axis, half)] = {
                            "row": np.int32(row),
                            "+": np.array(plus, dtype=np.int32),
                            "-": np.array(minus, dtype=np.int32),
                        }

                        # update counts
                        for idx in plus:
                            total_counts[idx] += 1
                            axis_total[axis][idx] += 1
                            sign_counts[axis][+1][idx] += 1
                        for idx in minus:
                            total_counts[idx] += 1
                            axis_total[axis][idx] += 1
                            sign_counts[axis][-1][idx] += 1

                        # after A, set banned_A to keep A/B disjoint
                        if half == "A":
                            banned_A.update(plus)
                            banned_A.update(minus)

    def _support_dot(self, x: np.ndarray, sup: Dict[str, np.ndarray]) -> float:
        # sum(+features) - sum(-features)
        return float(np.sum(x[sup["+"]]) - np.sum(x[sup["-"]]))

    def _build_axis_mask(self, Q: int) -> List[bool]:
        """Build base axis mask chi_0 using an LFSR-derived pseudo m-sequence (True->RX, False->RY)."""
        if Q <= 0:
            return []
        # 16-bit LFSR taps (16,14,13,11) with nonzero seed, then take Q bits
        lfsr = 0xACE1 ^ (self.seed & 0xFFFF)
        def step(x: int) -> int:
            b = ((x >> 0) ^ (x >> 2) ^ (x >> 3) ^ (x >> 5)) & 1
            return ((x >> 1) | (b << 15)) & 0xFFFF
        seq = []
        val = lfsr if lfsr != 0 else 1
        for _ in range(Q):
            val = step(val)
            bit = (val & 1)
            seq.append(bool(bit))
        return seq

    # -----------------------------
    # Permutations per layer
    # -----------------------------
    def _perm_shuffle(self, Q: int) -> List[int]:
        # perfect-like shuffle: interleave two halves
        left = list(range((Q + 1) // 2))
        right = list(range((Q + 1) // 2, Q))
        out: List[int] = []
        for i in range(max(len(left), len(right))):
            if i < len(left):
                out.append(left[i])
            if i < len(right):
                out.append(right[i])
        return out

    def _perm_inv_shuffle(self, Q: int) -> List[int]:
        p = self._perm_shuffle(Q)
        inv = [0] * Q
        for i, v in enumerate(p):
            inv[v] = i
        return inv

    def _perm_neighbor_swap(self, Q: int) -> List[int]:
        # Gray-like neighbor permutation: swap adjacent pairs
        out: List[int] = []
        i = 0
        while i < Q:
            if i + 1 < Q:
                out.extend([i + 1, i])
                i += 2
            else:
                out.append(i)
                i += 1
        return out

    def _perm_bit_reverse(self, Q: int) -> List[int]:
        # permutation by sorting indices by bit-reversed value over w=ceil(log2 Q)
        if Q <= 1:
            return list(range(Q))
        w = int(math.ceil(math.log2(Q)))
        def bitrev(i: int) -> int:
            r = 0
            for _ in range(w):
                r = (r << 1) | (i & 1)
                i >>= 1
            return r
        return [i for i in sorted(range(Q), key=lambda t: bitrev(t))]

    # -----------------------------
    # Entangler
    # -----------------------------
    def _apply_entangler(self, perm: List[int], ell: int) -> None:
        Q = len(perm)
        if Q <= 1:
            return
        pairs_set = set()

        # ring edges
        for i in range(Q):
            a = perm[i]
            b = perm[(i + 1) % Q]
            if a != b:
                pairs_set.add((min(a, b), max(a, b)))

        if ell % 2 == 0:
            # distance-2
            for i in range(Q):
                a = perm[i]
                b = perm[(i + 2) % Q]
                if a != b:
                    pairs_set.add((min(a, b), max(a, b)))
        else:
            # far matching using low-discrepancy coprime orbit delta = g^ell mod Q
            delta = pow(self._g_far, ell + 1, Q) if Q > 2 else 1
            # avoid degenerate deltas
            bad = {0, 1, Q - 1}
            tries = 0
            while delta in bad and tries < 5:
                delta = (delta + 1) % Q
                tries += 1
            for i in range(Q):
                a = perm[i]
                b = perm[(i + delta) % Q]
                if a != b:
                    pairs_set.add((min(a, b), max(a, b)))

        for a, b in sorted(pairs_set):
            qml.CZ(wires=(a, b))

    def _choose_coprime_base(self, Q: int) -> int:
        if Q <= 2:
            return 1
        # pick small odd base coprime with Q
        for g in [3, 5, 7, 9, 11, 13, 17, 19]:
            if gcd(g, Q) == 1:
                return g
        # fallback
        g = 3
        while gcd(g, Q) != 1:
            g += 2
        return g
