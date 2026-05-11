import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List


class WQRZMBCEOPMFeatureMap(BaseFeatureMap):
    """Walsh-QR RZ with Zero-Mean Balance and Chord-Endpoint Orthogonal Phase Mixing (WQR-ZMB-CEOPM).

    Implements a device-agnostic, depth-scalable feature map:
      - Walsh (sequency-ordered) projections orthonormalized via QR, time-multiplexed across layers
      - RZ single-axis encoding with golden-angle dithering (delta) and mild staggering (epsilon)
      - Per-layer zero-mean balancing across qubits
      - ZZ ring entanglement and a single translational ZZ chord with co-prime distance selection
      - Chord-endpoint orthogonal phase mixing of zero-mean phases

    Args:
        n_qubits (int): number of qubits (Q)
        s0 (float, optional): base encoding scale. Defaults to 1.0.
        delta (float, optional): golden-angle dithering strength. Defaults to 0.35.
        epsilon (float, optional): per-qubit staggering strength. Defaults to 0.08.
        zeta (float, optional): ZZ ring coupling angle per edge (target e^{i zeta ZZ}). Defaults to np.pi/4.
        zeta_c (float, optional): ZZ chord coupling angle per edge (target e^{i zeta_c ZZ}). Defaults to np.pi/6.
        phi0 (float, optional): base mixing rotation angle for CEOPM. Defaults to 0.2.
        repeats (int, optional): number of repetitions of the base layering schedule. Defaults to 1.
        use_chord (bool, optional): whether to apply the translational ZZ chord per layer. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        s0: float = 1.0,
        delta: float = 0.35,
        epsilon: float = 0.08,
        zeta: float = np.pi / 4,
        zeta_c: float = np.pi / 6,
        phi0: float = 0.2,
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
        self.phi0: float = float(phi0)
        self.repeats: int = int(max(1, repeats))
        self.use_chord: bool = bool(use_chord)

        # constants
        self.N: int = 80  # number of PCA features
        self.tau: float = (math.sqrt(5.0) - 1.0) / 2.0  # golden-ratio conjugate

        # Precompute sequency-ordered Walsh-like matrix and orthonormalize via QR
        self.P: np.ndarray = self._build_walsh_qr(self.N)

        # U80 = {a in [1,79] : gcd(a,80)=1}
        self.U80: List[int] = [a for a in range(1, self.N) if math.gcd(a, self.N) == 1]

        # Co-prime chord distances relative to Q: C = {d in [2, Q-1] : gcd(d,Q)=1}
        self.coprime_distances: List[int] = [d for d in range(2, max(2, self.n_qubits)) if math.gcd(d, self.n_qubits) == 1]

    # -------------------------------- helpers ---------------------------------
    def _frac(self, x: float) -> float:
        return float(x - math.floor(x))

    def _build_walsh_qr(self, N: int) -> np.ndarray:
        """Construct an N x N sequency-ordered Walsh-like matrix and orthonormalize rows via QR."""
        def parity(u: int) -> int:
            return (bin(u).count("1")) & 1

        A = np.empty((N, N), dtype=np.float64)
        for k in range(N):
            gray = k ^ (k >> 1)
            for j in range(N):
                bit = parity(gray & j)
                A[k, j] = 1.0 if bit == 0 else -1.0

        # Orthonormalize rows: QR on A^T yields Q with orthonormal columns; P = Q^T has orthonormal rows
        Qc, _ = np.linalg.qr(A.T, mode="reduced")
        P = Qc.T
        return P.astype(np.float64, copy=False)

    def _chi_vector(self, layer: int) -> np.ndarray:
        """Deterministic {+1,-1}^N chirp vector for layer decorrelation."""
        j = np.arange(self.N, dtype=np.float64)
        phase = 2.0 * np.pi * self.tau * (float(layer) + j / float(self.N))
        s = np.sign(np.sin(phase))
        s[s == 0.0] = 1.0
        return s

    # --------------------------- PennyLane circuit ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map. The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.size != self.N:
            raise ValueError(f"Expected input of shape ({self.N},), got {x.shape}.")

        Q = self.n_qubits
        if Q <= 0:
            return

        # Number of base layers to cover all 80 features
        L_base = int(math.ceil(self.N / Q))
        total_layers = self.repeats * L_base

        # Center inputs
        x_tilde = x - 0.5

        for l in range(total_layers):
            # Initial Hadamards
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Affine scrambling parameters
            frac_l = self._frac(self.tau * l)
            a_idx = int(math.floor(len(self.U80) * frac_l)) if self.U80 else 0
            a_l = self.U80[a_idx] if self.U80 else 1
            b_l = int(math.floor(self.N * frac_l))

            # Chirp vector
            chi_l = self._chi_vector(layer=l)

            # Compute base phases theta_q^(l)
            thetas = np.empty(Q, dtype=np.float64)
            for q in range(Q):
                row_index = (l * Q + a_l * q + b_l) % self.N
                frac_lq = self._frac(self.tau * (l + q / float(Q)))
                s_lq = self.s0 * (
                    1.0
                    + self.delta * (2.0 * frac_l - 1.0)
                    + self.epsilon * (2.0 * frac_lq - 1.0)
                )
                proj_row = chi_l * self.P[row_index, :]
                val = float(np.dot(proj_row, x_tilde))
                thetas[q] = 2.0 * np.pi * s_lq * val

            # Zero-mean balancing across qubits
            mu = float(np.mean(thetas)) if Q > 0 else 0.0
            thetas -= mu

            # CEOPM: chord-endpoint orthogonal mixing on zero-mean phases
            hat_thetas = thetas.copy()
            if Q > 2 and len(self.coprime_distances) > 0:
                # Choose chord distance d_l and matching offset q0
                idx_c = int(math.floor(len(self.coprime_distances) * frac_l))
                d_l = self.coprime_distances[idx_c]
                q0 = int(math.floor(Q * self._frac(self.tau * (l + 1.0 / 3.0))))

                # Rotation angle schedule
                phi_l = self.phi0 * (1.0 + 0.1 * (2.0 * frac_l - 1.0))
                c_phi = math.cos(phi_l)
                s_phi = math.sin(phi_l)

                pairs = Q // 2
                for k in range(pairs):
                    q_a = (q0 + (2 * k) * d_l) % Q
                    q_b = (q0 + (2 * k + 1) * d_l) % Q
                    a = hat_thetas[q_a]
                    b = hat_thetas[q_b]
                    # Apply 2D rotation R(phi_l)
                    hat_thetas[q_a] = c_phi * a - s_phi * b
                    hat_thetas[q_b] = s_phi * a + c_phi * b
            # else: leave hat_thetas as zero-mean phases

            # Apply RZ encodings
            for q in range(Q):
                qml.RZ(phi=float(hat_thetas[q]), wires=q)

            # ZZ ring entanglement
            if Q > 1:
                phi_ring = -2.0 * self.zeta  # e^{i zeta ZZ}
                for q in range(Q):
                    q_next = (q + 1) % Q
                    if q != q_next:
                        qml.IsingZZ(phi=phi_ring, wires=[q, q_next])

            # Translational ZZ chord with unique anchors
            if self.use_chord and Q > 2 and len(self.coprime_distances) > 0:
                d_l = self.coprime_distances[int(math.floor(len(self.coprime_distances) * frac_l))]
                phi_chord = -2.0 * self.zeta_c  # e^{i zeta_c ZZ}
                for q in range(Q):
                    partner = (q + d_l) % Q
                    if q < partner:
                        qml.IsingZZ(phi=phi_chord, wires=[q, partner])

            # Final RX(π/2)
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
