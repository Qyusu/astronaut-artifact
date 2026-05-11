import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List


class WQRZMBLEGICLFeatureMap(BaseFeatureMap):
    """Walsh-QR RZ with Zero-Mean Balance, Legendre Masks, and Interleaved Chord Layers (WQR-ZMB-LEG-ICL).

    Implements the feature map described in the idea section. Circuit is dynamic in qubit count.

    Args:
        n_qubits (int): number of qubits
        repeats (int, optional): additional repetition factor for the layer count. Effective layers L = repeats * ceil(80 / n_qubits). Defaults to 1.
        s0 (float, optional): base encoding scale. Defaults to 1.0.
        delta (float, optional): golden-angle dithering strength across layers. Defaults to 0.35.
        epsilon (float, optional): mild per-qubit staggering strength within a layer. Defaults to 0.08.
        use_chord (bool, optional): enable interleaved translational chord entanglers on even layers. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        repeats: int = 1,
        s0: float = 1.0,
        delta: float = 0.35,
        epsilon: float = 0.08,
        use_chord: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.repeats: int = max(1, int(repeats))
        self.s0: float = float(s0)
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.use_chord: bool = bool(use_chord)

        # fixed design constants
        self.n_features: int = 80  # PCA dimension
        self.tau: float = (math.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate
        # IsingZZ parameterization: IsingZZ(phi) = exp(-i phi/2 ZZ)
        # To realize e^{i zeta ZZ}, set phi = -2*zeta
        self.phi_ring: float = -math.pi / 2.0   # zeta = pi/4
        self.phi_chord: float = -math.pi / 3.0  # zeta_c = pi/6
        self.prime_legendre: int = 83           # for Legendre masks

        # Precompute structures used by all calls
        self._P: np.ndarray = self._build_walsh_qr_bank(self.n_features)
        self._U80: List[int] = [a for a in range(1, self.n_features) if math.gcd(a, self.n_features) == 1]
        # Legendre base mask of length prime; m[0]=+1, others by Legendre symbol
        self._legendre_mask: np.ndarray = self._build_legendre_mask(self.prime_legendre)

    # -------------------- helpers --------------------
    @staticmethod
    def _fract(x: float) -> float:
        return x - math.floor(x)

    def _build_legendre_mask(self, p: int) -> np.ndarray:
        m = np.empty(p, dtype=np.int8)
        m[0] = 1
        # Euler's criterion: a^((p-1)/2) mod p -> 1 (residue) or p-1 (non-residue)
        for a in range(1, p):
            v = pow(a, (p - 1) // 2, p)
            m[a] = 1 if v == 1 else -1
        return m

    def _build_walsh_qr_bank(self, dim: int) -> np.ndarray:
        """Construct an orthonormal 80x80 matrix using Walsh base with sequency ordering,
        truncated and orthonormalized by QR ("Walsh-QR"). Deterministic and full-rank.
        """
        # Build Sylvester-Hadamard of size 128
        size = 1
        H = np.array([[1.0]], dtype=np.float64)
        while size < 128:
            H = np.block([[H, H], [H, -H]])
            size *= 2
        # Sequencing rows by Hamming weight of Gray code (sequency order)
        idx = np.arange(size, dtype=np.int64)
        gray = idx ^ (idx >> 1)
        pop = np.vectorize(lambda k: int(bin(k).count("1")))(gray)
        order = np.argsort(pop, kind="stable")
        H = H[order, :]
        # Normalize to orthonormal rows/cols when square; later QR will ensure orthonormality for 80x80
        H = H / math.sqrt(size)
        # Truncate to 80x80 seed and perform QR
        seed = H[:dim, :dim].copy()
        # QR decomposition
        Q, R = np.linalg.qr(seed)
        # Fix sign to make deterministic orientation
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        P = Q @ np.diag(d)
        return P.astype(np.float64, copy=False)

    def _legendre_layer_mask(self, layer: int) -> np.ndarray:
        # Shift by golden schedule and truncate to length 80
        shift = int(math.floor(self.prime_legendre * self._fract(self.tau * layer))) % self.prime_legendre
        m = np.roll(self._legendre_mask, shift)
        return m[: self.n_features].astype(np.float64)

    def _affine_row_index(self, q: int, layer: int) -> int:
        # a_l and b_l from golden schedule
        frac = self._fract(self.tau * layer)
        a_l = self._U80[int(math.floor(len(self._U80) * frac)) % len(self._U80)]
        b_l = int(math.floor(self.n_features * frac)) % self.n_features
        idx = (layer * self.n_qubits + a_l * q + b_l) % self.n_features
        return idx

    def _per_qubit_scale(self, q: int, layer: int) -> float:
        f_layer = 2.0 * self._fract(self.tau * layer) - 1.0
        f_qubit = 2.0 * self._fract(self.tau * (layer + q / max(1, self.n_qubits))) - 1.0
        return self.s0 * (1.0 + self.delta * f_layer + self.epsilon * f_qubit)

    def _chord_distance(self, layer: int) -> int:
        # Co-prime distances with 2 <= d <= Q-1
        Q = self.n_qubits
        candidates = [d for d in range(2, max(2, Q)) if math.gcd(d, Q) == 1]
        if not candidates:
            return 0
        d = candidates[int(math.floor(len(candidates) * self._fract(self.tau * layer))) % len(candidates)]
        return d

    # -------------------- main feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map. Uses 80-dimensional PCA features; dynamic in qubit count.

        Args:
            x (np.ndarray): input data, shape (80,), values in [0, 1].
        """
        # Validate and center
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input of shape ({self.n_features},), got {x.shape}.")
        x_tilde = x.astype(np.float64, copy=False) - 0.5

        # Determine layer count
        base_layers = int(math.ceil(self.n_features / max(1, self.n_qubits)))
        L = self.repeats * base_layers

        # Pre-collect wires list
        wires = list(range(self.n_qubits))

        for ell in range(L):
            # Layer: H on all wires
            for q in wires:
                qml.Hadamard(wires=q)

            # Legendre diagonal mask chi_ell
            chi = self._legendre_layer_mask(ell)
            v = chi * x_tilde  # elementwise

            # Project once via P, then index rows by i(q, ell)
            y = self._P @ v  # shape (80,)

            # Compute raw angles per qubit
            thetas = np.empty(self.n_qubits, dtype=np.float64)
            for q in wires:
                idx = self._affine_row_index(q=q, layer=ell)
                s_lq = self._per_qubit_scale(q=q, layer=ell)
                thetas[q] = 2.0 * math.pi * s_lq * y[idx]

            # Zero-mean balancing across qubits
            mean_theta = float(np.mean(thetas)) if self.n_qubits > 0 else 0.0
            thetas -= mean_theta

            # Apply single-qubit encoding RZ
            for q in wires:
                qml.RZ(phi=float(thetas[q]), wires=q)

            # Entangling: ZZ ring always
            if self.n_qubits >= 2:
                for q in wires:
                    q_next = (q + 1) % self.n_qubits
                    qml.IsingZZ(phi=self.phi_ring, wires=[q, q_next])

            # Interleaved chord on even layers
            if self.use_chord and (ell % 2 == 0) and self.n_qubits >= 3:
                d = self._chord_distance(layer=ell)
                if d > 0:
                    for q in wires:
                        q2 = (q + d) % self.n_qubits
                        if q < q2:
                            qml.IsingZZ(phi=self.phi_chord, wires=[q, q2])

            # Mixer RX(pi/2)
            for q in wires:
                qml.RX(phi=math.pi / 2.0, wires=q)
