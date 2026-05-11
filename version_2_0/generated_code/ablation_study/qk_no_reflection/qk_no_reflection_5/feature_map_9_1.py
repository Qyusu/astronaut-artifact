import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List


class WQRZMBASCTZZFeatureMap(BaseFeatureMap):
    """Walsh-QR RZ with Zero-Mean Balance, Affine Scrambling, and Translational ZZ Chord (WQR-ZMB-ASC-TZZ).

    Device-agnostic feature map implementing:
      - Walsh (sequency-ordered) projections orthonormalized via QR, time-multiplexed across layers
      - RZ single-axis encoding with golden-angle dithering and mild staggering
      - Per-layer zero-mean balancing across qubits
      - ZZ ring entanglement and a single translational ZZ chord with co-prime distance selection

    Args:
        n_qubits (int): Number of qubits (Q)
        s0 (float, optional): Base encoding scale. Defaults to 1.0.
        delta (float, optional): Golden-angle dithering strength. Defaults to 0.35.
        epsilon (float, optional): Per-qubit staggering strength. Defaults to 0.08.
        zeta (float, optional): ZZ ring coupling angle (per edge) target e^{i zeta ZZ}. Defaults to np.pi/4.
        zeta_c (float, optional): ZZ chord coupling angle (per edge) target e^{i zeta_c ZZ}. Defaults to np.pi/6.
        repeats (int, optional): Additional full passes over the L base layers. Defaults to 1.
        use_chord (bool, optional): Whether to apply the translational ZZ chord per layer. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        s0: float = 1.0,
        delta: float = 0.35,
        epsilon: float = 0.08,
        zeta: float = np.pi / 4,
        zeta_c: float = np.pi / 6,
        repeats: int = 1,
        use_chord: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.s0: float = float(s0)
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.zeta: float = float(zeta)
        self.zeta_c: float = float(zeta_c)
        self.repeats: int = int(max(1, repeats))
        self.use_chord: bool = bool(use_chord)

        # constants
        self.N: int = 80  # number of PCA features
        self.tau: float = (math.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate

        # Precompute sequency-ordered Walsh-like matrix (truncated) and orthonormalize via QR
        self.P: np.ndarray = self._build_walsh_qr(self.N)

        # Precompute set U80 = {a in [1,79] : gcd(a,80)=1}
        self.U80: List[int] = [a for a in range(1, self.N) if math.gcd(a, self.N) == 1]

        # Precompute co-prime chord distances C = {d in [2, Q-1] : gcd(d,Q)=1}
        self.coprime_distances: List[int] = [d for d in range(2, max(2, self.n_qubits)) if math.gcd(d, self.n_qubits) == 1]

    # ------------------------------- helpers ---------------------------------
    def _frac(self, x: float) -> float:
        return float(x - math.floor(x))

    def _build_walsh_qr(self, N: int) -> np.ndarray:
        """Build an N x N sequency-ordered (Paley) Walsh-like matrix truncated from size M=2^m, then
        orthonormalize rows via QR to obtain P with orthonormal rows.
        """
        # Next power-of-two base for Walsh generation
        M_pow = 1 << int(math.ceil(math.log2(max(2, N))))

        def parity(u: int) -> int:
            # returns 0 for even parity, 1 for odd parity
            return (bin(u).count("1")) & 1

        A = np.empty((N, N), dtype=np.float64)
        for k in range(N):
            gray = k ^ (k >> 1)
            for j in range(N):
                # Paley-ordered Walsh value using parity(gray & j)
                bit = parity(gray & j)
                A[k, j] = 1.0 if bit == 0 else -1.0

        # Orthonormalize rows: perform QR on A^T to get Q; then P = Q^T has orthonormal rows
        Q_col, _ = np.linalg.qr(A.T, mode="reduced")
        P = Q_col.T  # rows orthonormal
        return P.astype(np.float64, copy=False)

    def _chi_vector(self, layer: int) -> np.ndarray:
        """Deterministic per-layer {+1,-1}^N chirp vector to decorrelate layers."""
        j = np.arange(self.N, dtype=np.float64)
        # Smooth, deterministic pattern; threshold at 0 to get ±1
        phase = 2.0 * np.pi * self.tau * (float(layer) + j / float(self.N))
        s = np.sign(np.sin(phase))
        s[s == 0.0] = 1.0
        return s

    # --------------------------- PennyLane circuit ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map. The input is one sample of 80 PCA features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure correct shape and dtype
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.size != self.N:
            raise ValueError(f"Expected input of shape ({self.N},), got {x.shape}.")

        Q = self.n_qubits
        if Q <= 0:
            return

        # Number of base layers to time-multiplex over all 80 features
        L_base = int(math.ceil(self.N / Q))
        total_layers = self.repeats * L_base

        # Center the input to zero-mean in [−0.5, 0.5]
        x_tilde = x - 0.5

        # Precompute chirp-flipped projections for each layer when needed
        for l in range(total_layers):
            # Apply H on all qubits
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Affine scrambling parameters for this layer
            frac_l = self._frac(self.tau * l)
            a_idx = int(math.floor(len(self.U80) * frac_l)) if self.U80 else 0
            a_l = self.U80[a_idx] if self.U80 else 1
            b_l = int(math.floor(self.N * frac_l))

            # Per-layer chirp vector
            chi_l = self._chi_vector(layer=l)

            # Compute per-qubit angles theta_q^(l)
            thetas = np.empty(Q, dtype=np.float64)
            for q in range(Q):
                # Scrambled, time-multiplexed row index into P
                row_index = (l * Q + a_l * q + b_l) % self.N
                # Per-qubit scale with dithering (delta) and staggering (epsilon)
                frac_lq = self._frac(self.tau * (l + q / float(Q)))
                s_lq = self.s0 * (
                    1.0
                    + self.delta * (2.0 * frac_l - 1.0)
                    + self.epsilon * (2.0 * frac_lq - 1.0)
                )
                # Project using chirp-flipped orthonormal row
                proj_row = chi_l * self.P[row_index, :]
                val = float(np.dot(proj_row, x_tilde))
                thetas[q] = 2.0 * np.pi * s_lq * val

            # Zero-mean balancing across qubits
            mu = float(np.mean(thetas)) if Q > 0 else 0.0
            thetas -= mu

            # RZ encodings
            for q in range(Q):
                qml.RZ(phi=float(thetas[q]), wires=q)

            # ZZ ring entanglement (skip for single qubit)
            if Q > 1:
                phi_ring = -2.0 * self.zeta  # maps to e^{i zeta ZZ}
                for q in range(Q):
                    q_next = (q + 1) % Q
                    if q != q_next:
                        qml.IsingZZ(phi=phi_ring, wires=[q, q_next])

            # Single translational ZZ chord with co-prime distance selection
            if self.use_chord and Q > 2 and len(self.coprime_distances) > 0:
                frac_c = frac_l
                idx_c = int(math.floor(len(self.coprime_distances) * frac_c))
                d_l = self.coprime_distances[idx_c]
                phi_chord = -2.0 * self.zeta_c  # maps to e^{i zeta_c ZZ}
                for q in range(Q):
                    partner = (q + d_l) % Q
                    if q < partner:
                        qml.IsingZZ(phi=phi_chord, wires=[q, partner])

            # RX(π/2) on all qubits
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
