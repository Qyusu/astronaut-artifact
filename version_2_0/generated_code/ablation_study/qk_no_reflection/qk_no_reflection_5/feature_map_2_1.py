import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List


class DAEGEchoFeatureMap(BaseFeatureMap):
    """Dual‑Axis Echo‑Golden Feature Map with Co‑Prime Chords (DAEG‑Echo).

    Qubit-agnostic feature map implementing:
      - Centering x -> x - 0.5
      - Orthornormal projection bank (Walsh-like + QR) over 80 PCA dims
      - Dual-axis linear encoding (RZ then RY)
      - Echo pairing per block with inverted single-qubit phases and mixer angles
      - Golden-angle dithered phase scales and chirp-based layer sign flips
      - ZZ ring entanglement plus a single co-prime chord per layer

    Args:
        n_qubits (int): number of qubits
        zeta (float, optional): ZZ ring coupling strength. Default: pi/4
        zeta_c (float, optional): co-prime chord ZZ coupling strength. Default: pi/6
        delta (float, optional): golden-angle scale dither amplitude. Default: 0.35
        s0 (float, optional): base scale for linear encodings. Default: 1.0
        phi0 (float, optional): tiny non-echo phase to avoid perfect cancellation. Default: pi/32
    """

    def __init__(
        self,
        n_qubits: int,
        zeta: float = np.pi / 4,
        zeta_c: float = np.pi / 6,
        delta: float = 0.35,
        s0: float = 1.0,
        phi0: float = np.pi / 32,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.zeta: float = float(zeta)
        self.zeta_c: float = float(zeta_c)
        self.delta: float = float(delta)
        self.s0: float = float(s0)
        self.phi0: float = float(phi0)

        # fixed constants for design
        self._dim: int = 80  # PCA dimension
        self._tau: float = (np.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate
        self._xi: int = 1  # chirp coefficient
        self._rx_angle: float = np.pi / 2  # mixer single-qubit angle

        # precompute orthonormal bank P (80x80)
        self._proj_bank: np.ndarray = self._build_walsh_qr_bank(dim=self._dim)

        # precompute co-prime chord steps for given Q
        self._coprime_chords: List[int] = self._build_coprime_steps(n_qubits=self.n_qubits)

    def _build_walsh_qr_bank(self, dim: int) -> np.ndarray:
        """Create an orthonormal 80x80 matrix using a Walsh-like seed and QR.

        We build the next power-of-two Sylvester-Hadamard matrix, crop to (80,80),
        then orthonormalize via QR to ensure well-conditioned rows/cols.
        """
        def hadamard(n: int) -> np.ndarray:
            H = np.array([[1.0]])
            while H.shape[0] < n:
                H = np.block([[H, H], [H, -H]])
            H = H[:n, :n]
            return H / np.sqrt(n)

        # next power of two >= dim
        N = 1 << (dim - 1).bit_length()
        H = hadamard(N)
        A = H[:dim, :dim].copy()
        # QR orthonormalization (A = Q R), enforce positive diagonal in R for determinism
        Qm, Rm = np.linalg.qr(A)
        d = np.sign(np.diag(Rm))
        d[d == 0] = 1.0
        Qm = Qm @ np.diag(d)
        return Qm.astype(float)

    def _build_coprime_steps(self, n_qubits: int) -> List[int]:
        """List of chord steps d in [2, Q-1] with gcd(d, Q) = 1."""
        if n_qubits <= 2:
            return []
        return [d for d in range(2, n_qubits) if math.gcd(d, n_qubits) == 1]

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the DAEG‑Echo feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = int(self.n_qubits)
        M = self._dim
        if x is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != M:
            # If mismatched length, pad or truncate deterministically to length 80
            if x.size < M:
                x = np.pad(x, (0, M - x.size), mode="constant", constant_values=0.5)
            else:
                x = x[:M]

        # centered features
        x_tilde = x - 0.5

        # number of echo pairs
        P_pairs = int(np.ceil(M / max(Q, 1)))

        two_pi = 2.0 * np.pi
        tau = self._tau
        rx_angle = self._rx_angle

        # pre-allocate chirp n^2 term for speed
        n_idx = np.arange(M)
        chirp_base = two_pi * (self._xi * (n_idx ** 2) / (2.0 * M))  # 2π * (n^2 / 160) since 2M=160

        # main loop over pairs
        for p in range(P_pairs):
            # golden-angle scale dithering
            frac_tp = (tau * p) % 1.0
            s_p = self.s0 * (1.0 + self.delta * (2.0 * frac_tp - 1.0))

            frac_tp_half = (tau * (p + 0.5)) % 1.0
            s_tilde_p = self.s0 * (1.0 + self.delta * (2.0 * frac_tp_half - 1.0))

            # chirp-based sign flips chi_p in {±1}^80
            phase_shift = two_pi * frac_tp
            chi_angles = chirp_base + phase_shift
            chi_p = np.sign(np.cos(chi_angles))
            chi_p[chi_p == 0] = 1.0

            # project: <chi_p ⊙ P_row, x_tilde> == (P @ (chi_p ⊙ x_tilde))_row
            v = chi_p * x_tilde
            proj_vals = self._proj_bank @ v  # shape (80,)

            # Layer A(p): H -> [RZ RY] -> entangle -> RX(+pi/2)
            for q in range(Q):
                qml.Hadamard(wires=q)

            for q in range(Q):
                idxZ = (p * Q + q) % M
                idxY = (p * Q + q + M // 2) % M
                thetaZ = two_pi * s_p * proj_vals[idxZ]
                thetaY = two_pi * s_tilde_p * proj_vals[idxY]
                qml.RZ(phi=thetaZ, wires=q)
                qml.RY(phi=thetaY, wires=q)

            if Q >= 2:
                # ZZ ring with strength zeta
                for q in range(Q):
                    a = q
                    b = (q + 1) % Q
                    qml.IsingZZ(phi=self.zeta, wires=[a, b])
                # co-prime chord with strength zeta_c
                if self._coprime_chords:
                    d = self._coprime_chords[p % len(self._coprime_chords)]
                    a = p % Q
                    b = (a + d) % Q
                    qml.IsingZZ(phi=self.zeta_c, wires=[a, b])

            for q in range(Q):
                qml.RX(phi=rx_angle, wires=q)

            # Layer B(p): H -> [RZ(-) RY(-)] -> entangle (negated) with next chord -> RX(-pi/2) -> tiny RZ
            for q in range(Q):
                qml.Hadamard(wires=q)

            for q in range(Q):
                idxZ = (p * Q + q) % M
                idxY = (p * Q + q + M // 2) % M
                thetaZ = -two_pi * s_p * proj_vals[idxZ]
                thetaY = -two_pi * s_tilde_p * proj_vals[idxY]
                qml.RZ(phi=thetaZ, wires=q)
                qml.RY(phi=thetaY, wires=q)

            if Q >= 2:
                for q in range(Q):
                    a = q
                    b = (q + 1) % Q
                    qml.IsingZZ(phi=-self.zeta, wires=[a, b])
                if self._coprime_chords:
                    k = (p % len(self._coprime_chords))
                    d_next = self._coprime_chords[(k + 1) % len(self._coprime_chords)]
                    a = p % Q
                    b = (a + d_next) % Q
                    qml.IsingZZ(phi=-self.zeta_c, wires=[a, b])

            for q in range(Q):
                qml.RX(phi=-rx_angle, wires=q)

            # tiny non-echo phase to prevent perfect cancellation of single-body terms
            qml.RZ(phi=self.phi0, wires=0)
