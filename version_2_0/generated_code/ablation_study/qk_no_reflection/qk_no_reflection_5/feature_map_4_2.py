import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List
from math import ceil, gcd, sqrt, pi


class SGAWalshTCFeatureMap(BaseFeatureMap):
    """Staggered‑Qubit Golden‑Angle RZ with Walsh‑QR and Translational Chords (SGA‑Walsh‑TC).

    - Sequency-ordered Walsh-QR projection bank over 80 dims
    - Centered input x -> x - 0.5
    - Per-layer and per-qubit golden-angle scale with small staggered offset
    - ZZ ring and translational co-prime chord entanglers
    - RX(π/2) mixer

    Defaults target good performance for Q=10 noiseless simulators while remaining qubit-agnostic.
    """

    def __init__(
        self,
        n_qubits: int,
        depth_multiplier: int = 1,
        zeta_ring: float = pi / 4,  # ZZ ring strength
        zeta_chord: float = pi / 6,  # ZZ chord strength
        s0: float = 1.0,  # base amplitude scale
        delta: float = 0.35,  # layer dither amplitude
        epsilon: float = 0.08,  # per-qubit stagger amplitude
        use_chirp: bool = True,
    ) -> None:
        """Initialize the SGA‑Walsh‑TC feature map.

        Args:
            n_qubits (int): number of qubits
            depth_multiplier (int, optional): multiply canonical depth L=ceil(80/Q). Defaults to 1.
            zeta_ring (float, optional): ZZ ring interaction strength (rad). Defaults to pi/4.
            zeta_chord (float, optional): ZZ chord interaction strength (rad). Defaults to pi/6.
            s0 (float, optional): base amplitude scale for RZ encoding. Defaults to 1.0.
            delta (float, optional): golden-angle layer dither amplitude. Defaults to 0.35.
            epsilon (float, optional): per-qubit staggered dither amplitude. Defaults to 0.08.
            use_chirp (bool, optional): enable chirp sign flips across features. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth_multiplier: int = int(max(1, depth_multiplier))
        self.zeta_ring: float = float(zeta_ring)
        self.zeta_chord: float = float(zeta_chord)
        self.s0: float = float(s0)
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.use_chirp: bool = bool(use_chirp)

        # constants
        self.feature_dim: int = 80
        self._two_pi: float = 2.0 * pi
        self._tau: float = (sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate

        # precompute Walsh-QR bank P in sequency order (80x80, orthonormal)
        self.P: np.ndarray = self._build_walsh_qr(self.feature_dim)

        # precompute co-prime chord set C = {2..Q-1 | gcd(d, Q) = 1}
        Q = self.n_qubits
        if Q >= 3:
            self._chords: List[int] = [d for d in range(2, Q) if gcd(d, Q) == 1]
        else:
            self._chords = []

    # ----------------------- helpers -----------------------
    def _build_walsh_qr(self, N: int) -> np.ndarray:
        """Build an orthonormal N x N Walsh-QR bank in sequency order.

        Construct a sequency-ordered Walsh matrix using Gray-coded column indices,
        then orthonormalize via QR to obtain an orthonormal basis.
        """
        L = int(np.ceil(np.log2(N)))
        W = np.empty((N, N), dtype=float)
        for s in range(N):
            k = s ^ (s >> 1)  # Gray code index for sequency order
            for n in range(N):
                v = n & k
                parity = (bin(v).count("1") & 1)
                W[n, s] = -1.0 if parity else 1.0
        Qm, _ = np.linalg.qr(W)  # orthonormal columns
        return Qm.astype(float, copy=False)

    def _frac(self, x: float) -> float:
        return x % 1.0

    def _golden_scale_staggered(self, layer: int, q: int, Q: int) -> float:
        # s_{l,q} = s0[1 + delta(2 frac(tau*l)-1) + epsilon(2 frac(tau*(l + q/Q)) - 1)]
        f1 = self._frac(self._tau * layer)
        f2 = self._frac(self._tau * (layer + q / max(Q, 1)))
        return self.s0 * (1.0 + self.delta * (2.0 * f1 - 1.0) + self.epsilon * (2.0 * f2 - 1.0))

    def _chirp(self, layer: int, N: int) -> np.ndarray:
        if not self.use_chirp:
            return np.ones((N,), dtype=float)
        n = np.arange(N, dtype=float)
        phase0 = self._two_pi * self._frac(self._tau * layer)
        c = np.cos(self._two_pi * (n * n / N) + phase0)
        return np.where(c >= 0.0, 1.0, -1.0)

    def _choose_chord_distance(self, layer: int) -> int:
        if not self._chords:
            return 0
        m = len(self._chords)
        k = int(np.floor(m * self._frac(self._tau * layer)))
        return self._chords[k]

    # ----------------------- feature map -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the SGA‑Walsh‑TC feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        N = self.feature_dim
        if Q <= 0:
            return

        # depth L = ceil(80/Q) scaled by multiplier
        L_base = int(ceil(N / Q))
        L = L_base * self.depth_multiplier

        # center input
        x_tilde = x.astype(float, copy=False) - 0.5

        for layer in range(L):
            # layer-wide chirp and pre-modulated features
            chi = self._chirp(layer=layer, N=N)
            x_layer = x_tilde * chi

            # initial superposition
            for q in range(Q):
                qml.Hadamard(wires=q)

            # single-qubit data encoding via RZ with staggered golden-angle scales
            for q in range(Q):
                row_idx = (layer * Q + q) % N
                s_lq = self._golden_scale_staggered(layer=layer, q=q, Q=Q)
                # theta = 2*pi * s_{l,q} * <P[row_idx], x_layer>
                angle = self._two_pi * s_lq * float(np.dot(self.P[row_idx, :], x_layer))
                qml.RZ(phi=angle, wires=q)

            # entanglers: ZZ ring and translational chord
            if Q >= 2:
                phi_ring = 2.0 * self.zeta_ring  # implements strength ~ zeta (sign convention of IsingZZ)
                for q in range(Q):
                    qml.IsingZZ(phi=phi_ring, wires=[q, (q + 1) % Q])

                if self._chords:
                    d = self._choose_chord_distance(layer=layer)
                    phi_chord = 2.0 * self.zeta_chord
                    for q in range(Q):
                        qml.IsingZZ(phi=phi_chord, wires=[q, (q + d) % Q])

            # mixer
            for q in range(Q):
                qml.RX(phi=pi / 2.0, wires=q)
