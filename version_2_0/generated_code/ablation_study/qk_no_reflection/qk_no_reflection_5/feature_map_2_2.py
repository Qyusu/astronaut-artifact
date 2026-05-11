import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List


class DAL2QGFeatureMap(BaseFeatureMap):
    """Dual‑Axis + Data‑Linear Two‑Qubit Encoding with Golden Dithering (DAL‑2Q‑G).

    Implements a qubit-agnostic feature map that linearly encodes data on both
    single-qubit and two-qubit (ZZ) interactions with golden-angle dithering and
    chirp-based sign flips over an orthonormal projection bank.

    Args:
        n_qubits (int): number of qubits
        zeta (float, optional): constant ZZ ring coupling strength. Default: pi/4
        zeta_c (float, optional): co-prime chord ZZ coupling strength. Default: pi/6
        kappa (float, optional): scale of data-linear ZZ phases on ring/chord. Default: 0.12
        delta (float, optional): golden-angle dither amplitude. Default: 0.35
        s0 (float, optional): base linear scale for single-qubit encodings. Default: 1.0
        include_chord_data (bool, optional): add data-linear phase on the co-prime chord. Default: True
    """

    def __init__(
        self,
        n_qubits: int,
        zeta: float = np.pi / 4,
        zeta_c: float = np.pi / 6,
        kappa: float = 0.12,
        delta: float = 0.35,
        s0: float = 1.0,
        include_chord_data: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.zeta: float = float(zeta)
        self.zeta_c: float = float(zeta_c)
        self.kappa: float = float(kappa)
        self.delta: float = float(delta)
        self.s0: float = float(s0)
        self.include_chord_data: bool = bool(include_chord_data)

        # fixed design constants
        self._dim: int = 80  # PCA dimension
        self._tau: float = (np.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate
        self._xi: int = 1  # chirp coefficient
        self._rx_angle: float = np.pi / 2  # mixer rotation

        # orthonormal projection bank P in R^{80x80}
        self._proj_bank: np.ndarray = self._build_walsh_qr_bank(dim=self._dim)

        # co-prime chord steps for given Q
        self._coprime_chords: List[int] = self._build_coprime_steps(n_qubits=self.n_qubits)

    def _build_walsh_qr_bank(self, dim: int) -> np.ndarray:
        """Construct an orthonormal bank via cropped Hadamard + QR (deterministic)."""
        def hadamard(n: int) -> np.ndarray:
            H = np.array([[1.0]])
            while H.shape[0] < n:
                H = np.block([[H, H], [H, -H]])
            H = H[:n, :n]
            return H / np.sqrt(n)

        N = 1 << (dim - 1).bit_length()
        H = hadamard(N)
        A = H[:dim, :dim].copy()
        Qm, Rm = np.linalg.qr(A)
        d = np.sign(np.diag(Rm))
        d[d == 0] = 1.0
        Qm = Qm @ np.diag(d)
        return Qm.astype(float)

    def _build_coprime_steps(self, n_qubits: int) -> List[int]:
        """Return [d in {2..Q-1} : gcd(d,Q)=1]."""
        if n_qubits <= 2:
            return []
        return [d for d in range(2, n_qubits) if math.gcd(d, n_qubits) == 1]

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the DAL‑2Q‑G feature map.
        The input data is a sample of MNIST image data decomposed into 80 PCA features.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = int(self.n_qubits)
        M = self._dim

        if x is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != M:
            if x.size < M:
                x = np.pad(x, (0, M - x.size), mode="constant", constant_values=0.5)
            else:
                x = x[:M]

        # center features
        x_tilde = x - 0.5

        # layers L = ceil(80/Q)
        L_layers = int(np.ceil(M / max(Q, 1)))

        # offsets for disjoint row assignment
        off1 = M // 3  # 26 for M=80
        off2 = 2 * off1  # 52 for M=80

        two_pi = 2.0 * np.pi
        tau = self._tau

        # precompute chirp term: 2π * (xi * n^2 / (2M))
        n_idx = np.arange(M)
        chirp_base = two_pi * (self._xi * (n_idx ** 2) / (2.0 * M))

        for l in range(L_layers):
            # golden-angle scales
            frac_tl = (tau * l) % 1.0
            s_l = self.s0 * (1.0 + self.delta * (2.0 * frac_tl - 1.0))

            frac_tl_half = (tau * (l + 0.5)) % 1.0
            s_tilde_l = self.s0 * (1.0 + self.delta * (2.0 * frac_tl_half - 1.0))

            # chirp sign pattern chi_l in {±1}^M
            chi_angles = chirp_base + two_pi * frac_tl
            chi_l = np.sign(np.cos(chi_angles))
            chi_l[chi_l == 0] = 1.0

            # projections using bank P: proj_vals[i] = <P_row[i], chi_l ⊙ x_tilde>
            v = chi_l * x_tilde
            proj_vals = self._proj_bank @ v  # shape (M,)

            # H^{⊗Q}
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Single-qubit dual-axis encodings
            for q in range(Q):
                idxZ = (l * Q + q) % M
                idxY = (l * Q + q + off1) % M
                thetaZ = two_pi * s_l * proj_vals[idxZ]
                thetaY = two_pi * s_tilde_l * proj_vals[idxY]
                qml.RZ(phi=thetaZ, wires=q)
                qml.RY(phi=thetaY, wires=q)

            # Entanglement: ZZ ring with constant + data-linear phases
            if Q >= 2:
                # constant ring
                for q in range(Q):
                    a = q
                    b = (q + 1) % Q
                    qml.IsingZZ(phi=self.zeta, wires=[a, b])
                # data-linear ring phases
                for q in range(Q):
                    a = q
                    b = (q + 1) % Q
                    idxU = (l * Q + q + off2) % M
                    phi_ring = self.kappa * two_pi * proj_vals[idxU]
                    qml.IsingZZ(phi=phi_ring, wires=[a, b])

                # co-prime chord
                if self._coprime_chords:
                    d = self._coprime_chords[l % len(self._coprime_chords)]
                    a = l % Q
                    b = (a + d) % Q
                    qml.IsingZZ(phi=self.zeta_c, wires=[a, b])
                    if self.include_chord_data:
                        idxU_chord = (l * Q + a + off2) % M
                        phi_chord = self.kappa * two_pi * proj_vals[idxU_chord]
                        qml.IsingZZ(phi=phi_chord, wires=[a, b])

            # Mixer RX(π/2)
            for q in range(Q):
                qml.RX(phi=self._rx_angle, wires=q)
