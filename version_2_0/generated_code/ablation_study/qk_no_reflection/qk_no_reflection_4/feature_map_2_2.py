import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class IFaRM2FFeatureMap(BaseFeatureMap):
    """IFaRM-2F: Interleaved Frequencies and Alternating Ring/Butterfly Parity Mixers with Walsh-Lite.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of repeated blocks. Defaults to 3.
    """

    # Fixed coefficients (non-trainable)
    _PI: float = math.pi
    _ALPHA1: float = math.pi
    _BETA1: float = math.pi
    _ALPHA2: float = math.pi / math.sqrt(2.0)
    _BETA2: float = math.pi / ((1.0 + math.sqrt(5.0)) / 2.0)  # pi / phi

    # Input feature dimension after PCA
    _D: int = 80

    # Deterministic strides
    _S1: int = 7
    _S2: int = 9

    def __init__(self, n_qubits: int, n_blocks: int = 3) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)
        # Precompute 8x8 Walsh-Hadamard signs for Walsh-lite deposits
        self._H8: np.ndarray = self._build_hadamard_8()

    # --------------------------- Index schedules (mod 80) ---------------------------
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
        return (self._op(b) + 59 + q * self._S2) % self._D

    def _a_walsh_base(self, b: int, q: int) -> int:
        return (self._op(b) + 5 + q * self._S2) % self._D

    # --------------------------- Walsh-lite helpers ---------------------------
    @staticmethod
    def _build_hadamard_8() -> np.ndarray:
        H1 = np.array([[1]], dtype=int)
        H2 = np.block([[H1, H1], [H1, -H1]])
        H4 = np.block([[H2, H2], [H2, -H2]])
        H8 = np.block([[H4, H4], [H4, -H4]])
        return H8  # shape (8,8), entries ±1

    def _walsh_first3(self, r: int) -> List[int]:
        r_mod = r % 8
        return list(self._H8[r_mod, :3].tolist())

    # --------------------------- Interference scaffolds ---------------------------
    def _hadamards_all(self) -> None:
        for w in range(self.n_qubits):
            qml.H(wires=w)

    def _cz_brick(self, use_even: bool, ring_close: bool) -> None:
        Q = self.n_qubits
        if Q < 2:
            return
        if use_even:
            for i in range(0, Q - 1, 2):
                qml.CZ(wires=[i, i + 1])
        else:
            for i in range(1, Q - 1, 2):
                qml.CZ(wires=[i, i + 1])
            if ring_close and Q > 2:
                qml.CZ(wires=[Q - 1, 0])

    def _scaffold(self, b: int, swapped: bool = False) -> None:
        # D_b uses even brick on even b, odd brick on odd b (with ring closure on odd b).
        use_even = (b % 2 == 0)
        ring_close = (b % 2 == 1)
        if swapped:
            use_even = not use_even
        self._hadamards_all()
        self._cz_brick(use_even=use_even, ring_close=ring_close)
        self._hadamards_all()

    # --------------------------- Mixers ---------------------------
    def _ring_sequence(self) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        if Q < 2:
            return pairs
        # even layer
        for i in range(0, Q - 1, 2):
            pairs.append((i, i + 1))
        # odd layer + ring closure
        for i in range(1, Q - 1, 2):
            pairs.append((i, i + 1))
        pairs.append((Q - 1, 0))
        return pairs

    def _butterfly_sequence(self) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        if Q < 2:
            return []
        pairs_all: List[Tuple[int, int]] = []
        L = int(math.ceil(math.log2(Q)))
        for ell in range(L):
            stride = 1 << ell
            seen = set()
            layer_pairs: List[Tuple[int, int]] = []
            for i in range(Q):
                j = (i + stride) % Q
                a, b = (i, j)
                key = (min(a, b), max(a, b))
                if a == b or key in seen:
                    continue
                seen.add(key)
                if ell % 2 == 0:
                    layer_pairs.append((key[0], key[1]))
                else:
                    layer_pairs.append((key[1], key[0]))
            pairs_all.extend(layer_pairs)
        return pairs_all

    def _ladder_sequence(self) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        if Q < 2:
            return []
        return [(i, i + 1) for i in range(Q - 1)]

    def _apply_cnot_sequence(self, pairs: List[Tuple[int, int]], dagger: bool = False) -> None:
        seq = reversed(pairs) if dagger else pairs
        for c, t in seq:
            qml.CNOT(wires=[c, t])

    # --------------------------- Main circuit ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the IFaRM-2F feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        D = self._D

        # Precompute mixer sequences once
        ring_seq = self._ring_sequence()
        bfly_seq = self._butterfly_sequence()

        for b in range(self.n_blocks):
            # A) Diffusion sandwich D_b
            self._scaffold(b=b, swapped=False)

            # B) Channel-1 linear upload (π-scaled)
            for q in range(Q):
                idx_y = self._sigma(b, q) % D
                idx_z = self._tau(b, q) % D
                qml.RY(phi=self._ALPHA1 * float(x[idx_y]), wires=q)
                qml.RZ(phi=self._BETA1 * float(x[idx_z]), wires=q)

            # C) Parity injection around Channel-1 (ring mixer)
            self._apply_cnot_sequence(ring_seq, dagger=True)
            for q in range(Q):
                idx = self._tau2(b, q) % D
                qml.RZ(phi=self._BETA1 * float(x[idx]), wires=q)
            self._apply_cnot_sequence(ring_seq, dagger=False)

            # D) Channel-2 linear upload (incommensurate)
            for q in range(Q):
                idx_y2 = self._sigma2(b, q) % D
                idx_z2 = self._taup(b, q) % D
                qml.RY(phi=self._ALPHA2 * float(x[idx_y2]), wires=q)
                qml.RZ(phi=self._BETA2 * float(x[idx_z2]), wires=q)

            # E) Parity injection around Channel-2 (butterfly mixer + Walsh-lite on sparse subset)
            self._apply_cnot_sequence(bfly_seq, dagger=True)
            for q in range(Q):
                if (q % 3) == (b % 3):
                    # Walsh-lite: 3-term signed sum
                    a = self._a_walsh_base(b, q)
                    idxs = [(a + d) % D for d in (0, 17, 46)]
                    r = (2 * b + q) % 8
                    signs = self._walsh_first3(r)
                    theta = 0.0
                    for k in range(3):
                        theta += float(signs[k]) * float(x[idxs[k]])
                    qml.RZ(phi=self._BETA1 * theta, wires=q)
                else:
                    idx = self._tau3(b, q) % D
                    qml.RZ(phi=self._BETA1 * float(x[idx]), wires=q)
            self._apply_cnot_sequence(bfly_seq, dagger=False)

            # F) Closing diffusion sandwich D'_b (swap brickwork order)
            self._scaffold(b=b, swapped=True)
