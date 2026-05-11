import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class TMPaMHISWFFeatureMap(BaseFeatureMap):
    """TM-PaM-HIS-WF: Tri‑Mixer Parity‑Augmented HIS with Walsh Phases and Dual Frequency Channels.

    Implements a qubit-count-agnostic feature map with multi-channel linear phase uploads and
    three distinct parity mixers (ring, butterfly, ladder), surrounded by H–CZ–H interference scaffolds.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of repeated TM-PaM-HIS-WF blocks. Defaults to 3.
    """

    # Fixed encoding coefficients (non-trainable by design)
    _ALPHA_1: float = math.pi
    _BETA: float = math.pi
    _ALPHA_2: float = math.pi / math.sqrt(2.0)
    _BETA_2: float = math.pi / ((1.0 + math.sqrt(5.0)) / 2.0)  # pi / phi

    # Input space constants
    _D: int = 80  # PCA-compressed feature dimension

    # Strides and offsets (deterministic schedules)
    _S1: int = 7
    _S2: int = 9

    def __init__(self, n_qubits: int, n_blocks: int = 3) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)

        # Precompute 8x8 Walsh-Hadamard signs for Walsh-coded deposits
        self._H8: np.ndarray = self._build_hadamard_8()

    # --------------------------- Utility: indexing schedules ---------------------------
    def _o(self, b: int) -> int:
        return (11 * b) % self._D

    def _op(self, b: int) -> int:
        return (13 * b) % self._D

    def _sigma(self, b: int, q: int) -> int:
        return (self._o(b) + q * self._S1) % self._D

    def _tau(self, b: int, q: int) -> int:
        return (self._o(b) + 23 + q * self._S1) % self._D

    def _tau2(self, b: int, q: int) -> int:
        return (self._o(b) + 37 + q * self._S1) % self._D

    def _sigma2(self, b: int, q: int) -> int:
        return (self._op(b) + q * self._S2) % self._D

    def _taup(self, b: int, q: int) -> int:
        return (self._op(b) + 41 + q * self._S2) % self._D

    def _tau3(self, b: int, q: int) -> int:
        return (self._o(b) + 59 + q * self._S1) % self._D

    def _walsh_subset_indices(self, b: int, q: int) -> List[int]:
        a = (self._op(b) + 5 + q * self._S2) % self._D
        deltas = (0, 13, 27, 54)
        return [((a + d) % self._D) for d in deltas]

    # --------------------------- Utility: Walsh-Hadamard signs ---------------------------
    @staticmethod
    def _build_hadamard_8() -> np.ndarray:
        H1 = np.array([[1]], dtype=int)
        H2 = np.block([[H1, H1], [H1, -H1]])
        H4 = np.block([[H2, H2], [H2, -H2]])
        H8 = np.block([[H4, H4], [H4, -H4]])
        return H8  # shape (8, 8), entries ±1

    def _walsh_row_first4(self, r: int) -> List[int]:
        r_mod = r % 8
        return list(self._H8[r_mod, :4].tolist())

    # --------------------------- Utility: interference scaffolds ---------------------------
    def _h_layer(self) -> None:
        for w in range(self.n_qubits):
            qml.H(wires=w)

    def _cz_brick(self, pattern: str, ring_close: bool) -> None:
        Q = self.n_qubits
        if Q < 2:
            return
        if pattern == "even":
            for i in range(0, Q - 1, 2):
                qml.CZ(wires=[i, i + 1])
        else:  # pattern == 'odd'
            for i in range(1, Q - 1, 2):
                qml.CZ(wires=[i, i + 1])
            if ring_close and Q > 2:
                qml.CZ(wires=[Q - 1, 0])

    def _scaffold_D(self, b: int, swapped: bool = False) -> None:
        # D_b alternates even/odd brick; ring closure on odd pattern
        use_even = (b % 2 == 0)
        if swapped:
            use_even = not use_even
        self._h_layer()
        self._cz_brick(pattern=("even" if use_even else "odd"), ring_close=(not use_even))
        self._h_layer()

    # --------------------------- Utility: mixers and sequences ---------------------------
    def _ring_pairs(self) -> List[Tuple[int, int]]:
        # Two-layer ring: even pairs then odd pairs with ring closure
        Q = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        if Q < 2:
            return pairs
        # even layer: (0->1), (2->3), ...
        for i in range(0, Q - 1, 2):
            pairs.append((i, i + 1))
        # odd layer: (1->2), (3->4), ..., plus ring closure (Q-1 -> 0)
        for i in range(1, Q - 1, 2):
            pairs.append((i, i + 1))
        pairs.append((Q - 1, 0))
        return pairs

    def _apply_cnot_sequence(self, pairs: List[Tuple[int, int]], dagger: bool = False) -> None:
        seq = reversed(pairs) if dagger else pairs
        for c, t in seq:
            qml.CNOT(wires=[c, t])

    def _butterfly_pairs(self) -> List[Tuple[int, int]]:
        # Log-depth butterfly over a ring with alternating direction per layer
        Q = self.n_qubits
        pairs_all: List[Tuple[int, int]] = []
        if Q < 2:
            return pairs_all
        L = int(math.ceil(math.log2(Q)))
        for ell in range(L):
            stride = 1 << ell
            seen = set()
            layer_pairs: List[Tuple[int, int]] = []
            for i in range(Q):
                j = (i + stride) % Q
                a, b = (i, j)
                key = (min(a, b), max(a, b))
                if key in seen or a == b:
                    continue
                seen.add(key)
                # Alternate direction per layer: even ell -> (min->max), odd ell -> (max->min)
                if ell % 2 == 0:
                    layer_pairs.append((key[0], key[1]))
                else:
                    layer_pairs.append((key[1], key[0]))
            pairs_all.extend(layer_pairs)
        return pairs_all

    def _ladder_pairs(self) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        if Q < 2:
            return []
        return [(i, i + 1) for i in range(Q - 1)]

    # --------------------------- Main feature map ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the TM-PaM-HIS-WF feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0, 1].
        """
        Q = self.n_qubits
        D = self._D
        # Precompute mixer sequences once
        ring_seq = self._ring_pairs()
        bfly_seq = self._butterfly_pairs()
        ladder_seq = self._ladder_pairs()

        for b in range(self.n_blocks):
            # Interference scaffold D_b
            self._scaffold_D(b=b, swapped=False)

            # Linear uploads: channel 1
            for q in range(Q):
                idx_y = self._sigma(b, q)
                idx_z = self._tau(b, q)
                qml.RY(phi=self._ALPHA_1 * float(x[idx_y % D]), wires=q)
                qml.RZ(phi=self._BETA * float(x[idx_z % D]), wires=q)

            # Parity injection 1: ring mixer compute–uncompute around linear Z
            self._apply_cnot_sequence(ring_seq, dagger=True)
            for q in range(Q):
                idx = self._tau2(b, q)
                qml.RZ(phi=self._BETA * float(x[idx % D]), wires=q)
            self._apply_cnot_sequence(ring_seq, dagger=False)

            # Linear uploads: channel 2 (incommensurate)
            for q in range(Q):
                idx_y2 = self._sigma2(b, q)
                idx_z2 = self._taup(b, q)
                qml.RY(phi=self._ALPHA_2 * float(x[idx_y2 % D]), wires=q)
                qml.RZ(phi=self._BETA_2 * float(x[idx_z2 % D]), wires=q)

            # Parity injection 2: butterfly mixer with Walsh-coded sparse sums
            self._apply_cnot_sequence(bfly_seq, dagger=True)
            for q in range(Q):
                # Compute theta^W_{b,q}
                S = self._walsh_subset_indices(b, q)  # 4 indices
                r = (3 * b + 2 * q) % 8
                signs = self._walsh_row_first4(r)
                theta = 0.0
                for k in range(4):
                    idx = S[k] % D
                    theta += float(signs[k]) * float(x[idx])
                qml.RZ(phi=self._BETA * theta, wires=q)
            self._apply_cnot_sequence(bfly_seq, dagger=False)

            # Parity injection 3: ladder mixer compute–uncompute around linear Z
            self._apply_cnot_sequence(ladder_seq, dagger=True)
            for q in range(Q):
                idx = self._tau3(b, q)
                qml.RZ(phi=self._BETA * float(x[idx % D]), wires=q)
            self._apply_cnot_sequence(ladder_seq, dagger=False)

            # Closing interference scaffold D'_b (swapped parity)
            self._scaffold_D(b=b, swapped=True)
