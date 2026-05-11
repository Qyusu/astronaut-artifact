import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from math import gcd
from typing import Dict, List, Tuple


class PLCHEDDSUGrayTriCZABPairFeatureMap(BaseFeatureMap):
    """PL-CHED-DSU-GrayTriCZ-ABPair feature map.

    Paley–Legendre coherent echo with DSU+ ledger, Gray/Shuffle/bit-reversal
    permutations, commuting CZ entanglers, and A/B near-orthogonal row pairing.

    Non-trainable, linear angles using fixed scales and L1-normalization. Works
    for any number of qubits (n_qubits), with defaults tuned for Q=10.

    Args:
        n_qubits (int): number of data qubits Q.
        support_size (int, optional): per-slot nonzero weight count m (even). Defaults to 6.
        n_heads (int, optional): logical head count used to stagger axis masks across layers. Defaults to 4.
        layer_scale (int, optional): scales the base depth L = ceil(80/(2Q)). Defaults to 1.
        sigma_mode (str, optional): A/B near-orthogonal pairing mapping; one of {"xor64", "bitrev_xor1"}. Defaults to "xor64".
        seed (int, optional): RNG seed for deterministic ledger and masks. Defaults to 11.
    """

    def __init__(
        self,
        n_qubits: int,
        support_size: int = 6,
        n_heads: int = 4,
        layer_scale: int = 1,
        sigma_mode: str = "xor64",
        seed: int = 11,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.support_size: int = int(support_size)
        self.n_heads: int = max(1, int(n_heads))
        self.layer_scale: int = int(layer_scale)
        self.sigma_mode: str = str(sigma_mode)
        self.seed: int = int(seed)

        # fixed scales (non-trainable)
        self._gamma: float = float(np.pi)        # Z-axis overall scale
        self._eta: float = float(np.pi / 2.0)    # X/Y-axis overall scale

        # sanitize support_size: even, >=2, <=20 (sparse, balanced)
        if self.support_size < 2:
            self.support_size = 2
        if self.support_size % 2 == 1:
            self.support_size += 1
        if self.support_size > 20:
            self.support_size = 20

        # default depth L: two-axis coverage of 80 features before reuse
        base_layers = int(math.ceil(80 / (2 * max(1, self.n_qubits))))
        self.L: int = max(1, base_layers * self.layer_scale)

        # Paley–Legendre frame F (128 x 80, entries in {±1})
        self._F80: np.ndarray = self._build_paley_legendre_80()

        # global DSU+ ledger: key=(ell,q,axis,half) -> {row,+,-}
        self._ledger: Dict[Tuple[int, int, str, str], Dict[str, np.ndarray]] = {}
        self._build_dsu_ledger()

        # base axis mask chi_0 over Q wires via LFSR-derived pseudo m-sequence (True->RX, False->RY)
        self._chi0: List[bool] = self._build_axis_mask(self.n_qubits)

        # permutation schedule cycle
        self._perm_cycle = [
            self._perm_shuffle,
            self._perm_inv_shuffle,
            self._perm_neighbor_swap,
            self._perm_bit_reverse,
        ]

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
            # logical head index and head-specific axis masks (shifted)
            h = ell % self.n_heads
            chi_h = [(self._chi0[(q + h) % Q] if Q > 0 else True) for q in range(Q)]
            # odd heads start with complement in Half A
            start_complement = (h % 2 == 1)

            perm = self._perm_cycle[ell % len(self._perm_cycle)](Q)

            # Half A: RZ then Rchi (RX/RY) with possibly complemented mask
            for q in range(Q):
                wire = perm[q]
                # Z axis (half A)
                sup_ZA = self._ledger[(ell, q, 'Z', 'A')]
                theta_A = 0.5 * self._gamma * (self._support_dot(x, sup_ZA) / self.support_size)
                qml.RZ(phi=theta_A * 0.5, wires=wire)

                # X/RY axis (half A)
                sup_XA = self._ledger[(ell, q, 'X', 'A')]
                phi_A = 0.5 * self._eta * (self._support_dot(x, sup_XA) / self.support_size)
                use_rx = chi_h[q]
                if start_complement:
                    use_rx = not use_rx
                if use_rx:
                    qml.RX(phi=phi_A * 0.5, wires=wire)
                else:
                    qml.RY(phi=phi_A * 0.5, wires=wire)

            # Shared entangler (commuting CZs), aligned with same permutation
            self._apply_entangler(perm=perm, ell=ell)

            # Half B: Rchi_bar then RZ (mask complemented from Half A)
            for q in range(Q):
                wire = perm[q]
                # X/RY axis (half B)
                sup_XB = self._ledger[(ell, q, 'X', 'B')]
                phi_B = 0.5 * self._eta * (self._support_dot(x, sup_XB) / self.support_size)
                use_rx = chi_h[q]
                if not start_complement:
                    use_rx = not use_rx
                # Half B uses the complement of Half A mask
                if use_rx:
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
        """Build F = H_128 * Diag(D) (Paley–Legendre), then prune to first 80 columns.
        Returns:
            np.ndarray: shape (128, 80) with entries in {+1, -1}
        """
        # Walsh–Hadamard H_128 (±1)
        H = np.array([[1]], dtype=int)
        while H.shape[0] < 128:
            H = np.block([[H, H], [H, -H]])
        # Legendre symbol mod 127 (D_0=1)
        p = 127
        D = np.ones(128, dtype=int)
        for j in range(1, 128):
            val = pow(j, (p - 1) // 2, p)
            D[j] = 1 if val == 1 else -1
        # Apply diagonal modulation along columns
        F = (H * D[np.newaxis, :]).astype(int)
        # retain first 80 columns
        return F[:, :80].astype(int)

    def _sigma_row(self, r: int) -> int:
        """Near-orthogonal pairing mapping for half B rows from half A row r."""
        r = int(r) % 128
        if self.sigma_mode == "bitrev_xor1":
            # 7-bit bit-reversal then XOR 1
            w = 7
            x = r
            br = 0
            for _ in range(w):
                br = (br << 1) | (x & 1)
                x >>= 1
            return (br ^ 0x1) % 128
        # default: XOR with 64 (flips the highest Walsh bit)
        return (r ^ 0x40) % 128

    def _build_dsu_ledger(self) -> None:
        """Build DSU+ ledger with A/B near-orthogonal row pairing and balanced supports.
        Keys: (ell, q, axis in {"Z","X"}, half in {"A","B"}).
        """
        rng = np.random.RandomState(self.seed)
        Q = self.n_qubits
        L = self.L
        m = self.support_size
        half_k = m // 2

        # global uniformization counters
        total_counts = np.zeros(80, dtype=int)
        axis_total = {"Z": np.zeros(80, dtype=int), "X": np.zeros(80, dtype=int)}
        sign_counts = {
            "Z": {+1: np.zeros(80, dtype=int), -1: np.zeros(80, dtype=int)},
            "X": {+1: np.zeros(80, dtype=int), -1: np.zeros(80, dtype=int)},
        }

        # per-axis row pointers for Half A to encourage low reuse; Half B derived via sigma
        row_ptr_A = {"Z": 13, "X": 77}

        # list of coprime strides modulo 80
        coprimes = [a for a in range(1, 80) if gcd(a, 80) == 1]

        def pick_supports(row: int, sign: int, k: int, banned: set, axis: str, stride: int, start: int) -> List[int]:
            cols = np.where(self._F80[row] == sign)[0].tolist()
            if not cols:
                return []
            # stride-based ordering over candidates
            ordered = [cols[(start + t * stride) % len(cols)] for t in range(len(cols))]
            chosen: List[int] = []
            for idx in ordered:
                if idx in banned:
                    continue
                chosen.append(idx)
                if len(chosen) >= k:
                    break
            if len(chosen) < k:
                # fill remaining if necessary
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
                    # Half A row and Half B paired row
                    row_A = row_ptr_A[axis] % 128
                    row_ptr_A[axis] += 1
                    row_B = self._sigma_row(row_A)

                    # disjoint A/B supports for this (ell,q,axis)
                    banned_AB: set = set()

                    for half in ("A", "B"):
                        row = row_A if half == "A" else row_B
                        # stride and start vary with (ell,q,axis,half)
                        stride = coprimes[(ell * 131 + q * 37 + (0 if axis == "Z" else 1) * 17 + (0 if half == "A" else 1) * 7) % len(coprimes)]
                        start = (ell * 97 + q * 29 + (0 if axis == "Z" else 1) * 41 + (0 if half == "A" else 1) * 19) % 80

                        plus = pick_supports(row=row, sign=+1, k=half_k, banned=banned_AB, axis=axis, stride=stride, start=start)
                        banned_local = set(banned_AB)
                        banned_local.update(plus)
                        minus = pick_supports(row=row, sign=-1, k=half_k, banned=banned_local, axis=axis, stride=stride, start=(start + 11) % 80)

                        self._ledger[(ell, q, axis, half)] = {
                            "row": np.int32(row),
                            "+": np.array(plus, dtype=np.int32),
                            "-": np.array(minus, dtype=np.int32),
                        }

                        # update uniformization counters
                        for idx in plus:
                            total_counts[idx] += 1
                            axis_total[axis][idx] += 1
                            sign_counts[axis][+1][idx] += 1
                        for idx in minus:
                            total_counts[idx] += 1
                            axis_total[axis][idx] += 1
                            sign_counts[axis][-1][idx] += 1

                        # after half A, enforce A/B disjointness
                        if half == "A":
                            banned_AB.update(plus)
                            banned_AB.update(minus)

    def _support_dot(self, x: np.ndarray, sup: Dict[str, np.ndarray]) -> float:
        # sum over + support minus sum over - support
        return float(np.sum(x[sup["+"]]) - np.sum(x[sup["-"]]))

    def _build_axis_mask(self, Q: int) -> List[bool]:
        """Build base axis mask chi_0 using a 16-bit LFSR-derived sequence (True->RX, False->RY)."""
        if Q <= 0:
            return []
        # 16-bit LFSR taps (16,14,13,11), nonzero seed derived from self.seed
        lfsr = (0xACE1 ^ (self.seed & 0xFFFF)) & 0xFFFF
        if lfsr == 0:
            lfsr = 1
        def step(x: int) -> int:
            b = ((x >> 0) ^ (x >> 2) ^ (x >> 3) ^ (x >> 5)) & 1
            return ((x >> 1) | (b << 15)) & 0xFFFF
        seq: List[bool] = []
        val = lfsr
        for _ in range(Q):
            val = step(val)
            seq.append(bool(val & 1))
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
        # Gray-code-like neighbor permutation: swap adjacent pairs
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
            # distance-2 edges
            for i in range(Q):
                a = perm[i]
                b = perm[(i + 2) % Q]
                if a != b:
                    pairs_set.add((min(a, b), max(a, b)))
        else:
            # far matching via low-discrepancy orbit delta = g^(ell+1) mod Q
            delta = pow(self._g_far, ell + 1, Q) if Q > 2 else 1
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
        for g in [3, 5, 7, 11, 13, 17, 19, 23]:
            if gcd(g, Q) == 1:
                return g
        g = 3
        while gcd(g, Q) != 1:
            g += 2
        return g
