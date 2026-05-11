import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List
from math import ceil, gcd, sqrt, pi


class WalshGoldenRZTCFeatureMap(BaseFeatureMap):
    """Walsh‑Golden RZ with Translational Co‑Prime Chords (WGRZ‑TC, pi/6 restored).

    Device-agnostic, number-of-qubits independent feature map implementing:
    - Sequency-ordered Walsh-QR bank over 80 dims
    - Centering x -> x - 0.5
    - Golden-angle layer scaling with mild chirp sign flips
    - RZ data encoding, ZZ ring, translational co-prime chord, and RX mixer per layer

    Default hyperparameters are chosen based on the provided design to target high accuracy on 10-qubit simulators.
    """

    def __init__(
        self,
        n_qubits: int,
        depth_multiplier: int = 1,
        zeta_ring: float = pi / 4,  # ring ZZ strength
        zeta_chord: float = pi / 6,  # chord ZZ strength
        s0: float = 1.0,  # base amplitude scale
        delta: float = 0.35,  # dither around s0
        use_chirp: bool = True,
    ) -> None:
        """Initialize the WGRZ-TC feature map.

        Args:
            n_qubits (int): number of qubits
            depth_multiplier (int, optional): multiply the canonical depth L=ceil(80/Q). Defaults to 1.
            zeta_ring (float, optional): ZZ ring interaction strength (rad). Defaults to pi/4.
            zeta_chord (float, optional): ZZ chord interaction strength (rad). Defaults to pi/6.
            s0 (float, optional): base amplitude scale for RZ encoding. Defaults to 1.0.
            delta (float, optional): golden-angle dither amplitude. Defaults to 0.35.
            use_chirp (bool, optional): enable layer-wise chirp sign flips. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth_multiplier: int = int(max(1, depth_multiplier))
        self.zeta_ring: float = float(zeta_ring)
        self.zeta_chord: float = float(zeta_chord)
        self.s0: float = float(s0)
        self.delta: float = float(delta)
        self.use_chirp: bool = bool(use_chirp)

        # fixed design constants
        self.feature_dim: int = 80
        self._two_pi: float = 2.0 * pi
        self._tau: float = (sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate

        # precompute Walsh-QR bank P in sequency order (80x80, orthonormal)
        self.P: np.ndarray = self._build_walsh_qr(self.feature_dim)

        # precompute chord set C = {d in [2, ..., Q-2]: gcd(d, Q) == 1}
        # exclude nearest neighbor (1) and its mirror (Q-1) to avoid duplicating ring edges
        Q = self.n_qubits
        if Q >= 3:
            self._chords: List[int] = [d for d in range(2, Q - 1) if gcd(d, Q) == 1]
        else:
            self._chords = []

    # ----------------------- helpers -----------------------
    def _build_walsh_qr(self, N: int) -> np.ndarray:
        """Build an orthonormal 80x80 Walsh-QR bank in sequency order.

        We generate an N x N matrix with entries in {+1, -1} from sequency-ordered Walsh
        functions sampled at N points using Gray-coded indices, then orthonormalize via QR.
        """
        L = int(np.ceil(np.log2(N)))
        W = np.empty((N, N), dtype=float)

        # sequency order via Gray code on column index s
        for s in range(N):
            k = s ^ (s >> 1)  # Gray code
            for n in range(N):
                v = n & k
                # parity of popcount(v)
                parity = bin(v).count("1") & 1
                W[n, s] = -1.0 if parity else 1.0

        # Orthonormalize columns deterministically via QR
        # np.linalg.qr returns Q with orthonormal columns; for square full-rank W, Q is orthogonal
        Qm, _ = np.linalg.qr(W)
        return Qm.astype(float, copy=False)

    def _golden_scale(self, layer: int) -> float:
        frac = (self._tau * layer) % 1.0
        return self.s0 * (1.0 + self.delta * (2.0 * frac - 1.0))

    def _chirp(self, layer: int, N: int) -> np.ndarray:
        if not self.use_chirp:
            return np.ones((N,), dtype=float)
        n = np.arange(N, dtype=float)
        phase0 = self._two_pi * ((self._tau * layer) % 1.0)
        c = np.cos(self._two_pi * (n * n / N) + phase0)
        # sign with 0 mapped to +1 for determinism
        return np.where(c >= 0.0, 1.0, -1.0)

    # ----------------------- feature map -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the WGRZ-TC feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        N = self.feature_dim
        if Q <= 0:
            return

        # canonical depth L = ceil(80 / Q), possibly scaled by depth_multiplier
        L_base = int(ceil(N / Q))
        L = L_base * self.depth_multiplier

        # center data to [−0.5, 0.5]
        x_tilde = x.astype(float, copy=False) - 0.5

        for layer in range(L):
            # H^{⊗Q}
            for q in range(Q):
                qml.Hadamard(wires=q)

            # golden-angle scale and chirp
            s_l = self._golden_scale(layer)
            chi = self._chirp(layer, N)

            # data-dependent RZ on each qubit
            for q in range(Q):
                row_idx = (layer * Q + q) % N
                proj = self.P[row_idx, :] * chi  # elementwise sign flips
                angle = self._two_pi * s_l * float(np.dot(proj, x_tilde))
                qml.RZ(phi=angle, wires=q)

            # ZZ ring entanglers (skip if Q < 2)
            if Q >= 2:
                phi_ring = 2.0 * self.zeta_ring
                for q in range(Q):
                    qml.IsingZZ(phi=phi_ring, wires=[q, (q + 1) % Q])

                # translational co-prime chord, cycling d across layers
                if self._chords:
                    d = self._chords[layer % len(self._chords)]
                    phi_chord = 2.0 * self.zeta_chord
                    for q in range(Q):
                        qml.IsingZZ(phi=phi_chord, wires=[q, (q + d) % Q])

            # RX mixer
            for q in range(Q):
                qml.RX(phi=pi / 2.0, wires=q)
