import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List


class WQRAxALTZZFeatureMap(BaseFeatureMap):
    """Walsh-QR with Layer-Alternating Axis Encode and Translational ZZ Chord (WQRAx-ALT-ZZ).

    Non-trainable, depth-scaled feature map:
      - Walsh-QR projections over 80-D centered inputs
      - Layer-wise chirp sign flips
      - Golden-angle–dithered linear phases with per-qubit staggering
      - Alternating encode axis: even layers use RZ, odd layers use RY
      - ZZ ring entanglers and translational ZZ chord with per-edge budget

    Args:
        n_qubits (int): number of qubits
        s0 (float, optional): base scaling for linear phases. Defaults to 1.0.
        delta (float, optional): layer dither strength (~0.35). Defaults to 0.35.
        epsilon (float, optional): intra-layer per-qubit dither (~0.08). Defaults to 0.08.
        zeta_ring (float, optional): ZZ ring coupling. Defaults to math.pi/4.
        zeta_chord (float, optional): total ZZ chord strength per undirected edge. Defaults to math.pi/6.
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
        self.tau: float = (math.sqrt(5.0) - 1.0) / 2.0  # ~0.618 (golden-ratio conjugate)

        # Precompute orthonormal Walsh-QR bank P (80x80)
        self.P: np.ndarray = self._build_walsh_qr_bank(n=self.input_dim)

        # Number of layers L = ceil(80 / Q)
        self.L: int = int(math.ceil(self.input_dim / max(1, self.n_qubits)))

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
        # Deterministic +/-1 chirp across 80 features depending on layer index
        j = np.arange(self.input_dim, dtype=float)
        phase = 2.0 * math.pi * self.tau * (layer + 1) * (j + 0.5) / float(self.input_dim)
        chi = np.where(np.cos(phase) >= 0.0, 1.0, -1.0)
        return chi.astype(float)

    def _build_walsh_qr_bank(self, n: int) -> np.ndarray:
        # Build an n x n matrix using sampled Walsh functions (sequency via Gray code), then QR orthonormalize
        t = (np.arange(n, dtype=float) + 0.5) / float(n)
        J = int(math.ceil(math.log2(n)))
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
            W[:, k] = col
        Qm, _ = np.linalg.qr(W)
        P = Qm.T.copy()  # rows as orthonormal bank
        return P

    # -------------------- circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the WQRAx-ALT-ZZ feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if self.n_qubits <= 0:
            return

        # Center input
        x_centered = (np.asarray(x, dtype=float) - 0.5).astype(float)

        Q = self.n_qubits
        L = self.L
        C = self._chord_distances
        len_C = len(C)

        for l in range(L):
            frac_l = self._frac(self.tau * l)
            chi_l = self._chirp(layer=l)

            # 1) H^{⊗Q}
            for q in range(Q):
                qml.Hadamard(wires=q)

            # 2) Layer-alternating axis encode: even->RZ, odd->RY
            for q in range(Q):
                idx_row = (l * Q + q) % self.input_dim
                s_layer = (2.0 * frac_l - 1.0)
                frac_lq = self._frac(self.tau * (l + q / Q))
                s_qubit = (2.0 * frac_lq - 1.0)
                s_lq = self.s0 * (1.0 + self.delta * s_layer + self.epsilon * s_qubit)

                row_vec = self.P[idx_row, :] * chi_l
                angle = 2.0 * math.pi * s_lq * float(np.dot(row_vec, x_centered))

                if (l % 2) == 0:
                    qml.RZ(phi=angle, wires=q)
                else:
                    qml.RY(phi=angle, wires=q)

            # 3) ZZ ring entanglers
            if Q >= 2:
                for q in range(Q):
                    qml.IsingZZ(phi=self.zeta_ring, wires=[q, (q + 1) % Q])

            # 4) Translational ZZ chord with distance d_l and half-angle per directed edge
            if len_C > 0:
                d_l = C[int(math.floor(len_C * frac_l))]
                half_angle = 0.5 * self.zeta_chord
                for q in range(Q):
                    qml.IsingZZ(phi=half_angle, wires=[q, (q + d_l) % Q])

            # 5) RX(pi/2)
            for q in range(Q):
                qml.RX(phi=math.pi / 2.0, wires=q)
