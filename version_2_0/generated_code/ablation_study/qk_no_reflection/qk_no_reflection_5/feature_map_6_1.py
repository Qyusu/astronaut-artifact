import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List


class WQRATZZFeatureMap(BaseFeatureMap):
    """Walsh-QR with Affine Row Scrambling and Translational ZZ Chord Budget (WQRA-TZZ).

    A data-reuploading, depth-scaled, non-trainable feature map implementing:
      - Orthonormal Walsh-QR bank P with centering x -> x - 0.5
      - Per-layer affine row scrambling via co-primes of 80
      - Single-axis RZ encoding with golden-angle dithering
      - Robust ZZ ring entanglers
      - Translational ZZ chords with half-angle accumulation per directed edge
      - Deterministic layer-wise chirp sign flips

    Works for any number of qubits; evaluation target: n_qubits=10.

    Args:
        n_qubits (int): number of qubits
        s0 (float, optional): base scale for phase encoding. Defaults to 1.0.
        delta (float, optional): layer-wise dithering strength (~0.35). Defaults to 0.35.
        epsilon (float, optional): intra-layer per-qubit dithering (~0.08). Defaults to 0.08.
        zeta_ring (float, optional): ZZ ring coupling strength. Defaults to math.pi/4.
        zeta_chord (float, optional): ZZ chord total coupling target. Defaults to math.pi/6.
    """

    def __init__(
        self,
        n_qubits: int,
        s0: float = 1.0,
        delta: float = 0.35,
        epsilon: float = 0.08,
        zeta_ring: float = math.pi / 4,
        zeta_chord: float = math.pi / 6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.s0: float = float(s0)
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.zeta_ring: float = float(zeta_ring)
        self.zeta_chord: float = float(zeta_chord)

        # constants
        self.input_dim: int = 80
        self.tau: float = (math.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate (~0.618)

        # Precompute bank P (80x80) via Walsh sampling followed by QR orthonormalization
        self.P: np.ndarray = self._build_walsh_qr_bank(n=self.input_dim)

        # Precompute co-primes of 80 for affine scrambling (U_80)
        self._u80: List[int] = [a for a in range(1, self.input_dim) if math.gcd(a, self.input_dim) == 1]

        # Number of layers L = ceil(80 / Q)
        self.L: int = int(math.ceil(self.input_dim / self.n_qubits)) if self.n_qubits > 0 else 0

        # Chord distances co-prime with Q in [2, Q-1]
        self._chord_distances: List[int] = [d for d in range(2, self.n_qubits) if math.gcd(d, self.n_qubits) == 1]

    # -------------------- helpers --------------------
    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)

    @staticmethod
    def _gray_code(k: int) -> int:
        return k ^ (k >> 1)

    def _chirp(self, layer: int) -> np.ndarray:
        # Deterministic ±1 chirp across 80 features, varying with layer index
        j = np.arange(self.input_dim, dtype=float)
        phase = 2.0 * math.pi * self.tau * (layer + 1) * (j + 0.5) / float(self.input_dim)
        c = np.cos(phase)
        chi = np.where(c >= 0.0, 1.0, -1.0)
        return chi.astype(float)

    def _build_walsh_qr_bank(self, n: int) -> np.ndarray:
        # Build an n x n matrix using sampled Walsh functions (sequency via Gray code), then QR to orthonormalize
        t = (np.arange(n, dtype=float) + 0.5) / float(n)
        J = int(math.ceil(math.log2(n)))
        # Precompute Rademacher functions r_j(t) = sign(sin(2^{j+1} π t))
        rads = [np.where(np.sin((2 ** (j + 1)) * math.pi * t) >= 0.0, 1.0, -1.0).astype(float) for j in range(J)]
        W = np.empty((n, n), dtype=float)
        for k in range(n):
            g = self._gray_code(k)
            col = np.ones(n, dtype=float)
            j_bit = 0
            while g > 0 and j_bit < J:
                if g & 1:
                    col *= rads[j_bit]
                g >>= 1
                j_bit += 1
            # if higher bits exist beyond J (shouldn't for k < n <= 2^J), multiply none
            W[:, k] = col
        # QR orthonormalization
        Q, _ = np.linalg.qr(W)
        # Use rows as orthonormal bank
        P = Q.T.copy()
        return P

    # -------------------- circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the WQRA-TZZ feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if self.n_qubits <= 0:
            return

        # Center and clip to ensure numerical robustness
        x_centered = (np.asarray(x, dtype=float) - 0.5).astype(float)

        Q = self.n_qubits
        L = self.L
        u80 = self._u80
        C = self._chord_distances
        len_u80 = len(u80)
        len_C = len(C)

        for l in range(L):
            # Layer-wise affine scrambling params a_l, b_l using irrational indexing
            frac_l = self._frac(self.tau * l)
            a_l = u80[int(math.floor(len_u80 * frac_l))] if len_u80 > 0 else 1
            b_l = int(math.floor(self.input_dim * frac_l))

            # Chirp vector chi_l in {±1}^80
            chi_l = self._chirp(layer=l)

            # 1) H^{⊗Q}
            for q in range(Q):
                qml.Hadamard(wires=q)

            # 2) Per-qubit linear RZ encoding with staggered scales
            for q in range(Q):
                # Row index selection with affine scrambling
                idx_row = (l * Q + a_l * q + b_l) % self.input_dim
                # Per-qubit staggered scales
                s_layer = (2.0 * frac_l - 1.0)
                frac_lq = self._frac(self.tau * (l + q / max(Q, 1)))
                s_qubit = (2.0 * frac_lq - 1.0)
                s_lq = self.s0 * (1.0 + self.delta * s_layer + self.epsilon * s_qubit)
                # Linear phase from inner product against chirped Walsh-QR row
                row_vec = self.P[idx_row, :] * chi_l
                phase = 2.0 * math.pi * s_lq * float(np.dot(row_vec, x_centered))
                qml.RZ(phi=phase, wires=q)

            # 3) ZZ ring entanglers
            if Q >= 2:
                for q in range(Q):
                    qml.IsingZZ(phi=self.zeta_ring, wires=[q, (q + 1) % Q])

            # 4) Translational ZZ chord with distance d_l and half-angle accumulation
            if len_C > 0:
                d_l = C[int(math.floor(len_C * frac_l))]
                half_angle = 0.5 * self.zeta_chord
                for q in range(Q):
                    qml.IsingZZ(phi=half_angle, wires=[q, (q + d_l) % Q])

            # 5) Per-qubit RX(pi/2)
            for q in range(Q):
                qml.RX(phi=math.pi / 2.0, wires=q)
