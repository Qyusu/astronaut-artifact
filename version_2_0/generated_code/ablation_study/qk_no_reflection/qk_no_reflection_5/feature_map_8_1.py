import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List


class WQRRDBGEDFeatureMap(BaseFeatureMap):
    """Walsh-QR RZ with Ring-Differential Balance and Golden-Angle Entangler Dithering (WQR-RDB-GED).

    Implements a depth-L feature map with:
      - Walsh-QR orthonormal bank over 80 PCA features.
      - Explicit centering x -> x - 0.5.
      - RZ single-axis encoding with golden-angle dithering and per-qubit staggering.
      - Ring-differential balancing across qubits.
      - ZZ ring entanglers and a distance-d ZZ chord per layer with golden-angle dithering.

    Design defaults target strong kernel performance; all angles are deterministic (non-trainable).
    """

    FEATURE_DIM: int = 80

    def __init__(
        self,
        n_qubits: int,
        layers: int | None = None,
        s0: float = 1.0,
        delta: float = 0.35,
        epsilon: float = 0.08,
        zeta: float = math.pi / 4.0,
        zeta_chord: float = math.pi / 6.0,
        eta: float = 0.10,
    ) -> None:
        """Initialize the WQR-RDB-GED feature map class.

        Args:
            n_qubits (int): number of qubits.
            layers (int | None, optional): number of layers; if None, set to ceil(80 / n_qubits).
            s0 (float, optional): base encoding strength.
            delta (float, optional): per-layer golden-angle dithering magnitude for encoding.
            epsilon (float, optional): per-qubit staggering magnitude for encoding.
            zeta (float, optional): base ZZ ring entangler angle (pre-IsingZZ conversion).
            zeta_chord (float, optional): base ZZ chord entangler angle (pre-IsingZZ conversion).
            eta (float, optional): entangler dithering magnitude.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(math.ceil(self.FEATURE_DIM / n_qubits)) if layers is None else int(layers)
        self.s0: float = float(s0)
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.zeta: float = float(zeta)
        self.zeta_c: float = float(zeta_chord)
        self.eta: float = float(eta)

        # constants
        self._tau: float = (math.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate

        # precompute Walsh-QR bank P (80x80, row-orthonormal, sequency-ordered seed)
        self.P: np.ndarray = self._build_walsh_qr(dim=self.FEATURE_DIM)

        # Units modulo 80 (coprimes), for affine row-index scrambling
        self.U80: List[int] = [a for a in range(1, self.FEATURE_DIM) if math.gcd(a, self.FEATURE_DIM) == 1]

        # Co-primes for chord distances with current qubit count
        self.C_coprimes: List[int] = [d for d in range(2, max(2, self.n_qubits)) if math.gcd(d, self.n_qubits) == 1]

    # =============================
    # Helper builders and utilities
    # =============================
    def _frac(self, x: float) -> float:
        """Fractional part in [0,1)."""
        return x - math.floor(x)

    def _parity(self, v: int) -> int:
        """Return parity bit of integer v (0 for even, 1 for odd)."""
        return bin(v).count("1") & 1

    def _build_walsh_seed(self, dim: int) -> np.ndarray:
        """Construct a sequency-ordered Walsh-like ±1 seed matrix W (dim x dim).
        Uses Gray-code index for rows; entries: w[m,t] = (-1)^{parity(Gray(m) & t)} over 7-bit domain.
        """
        width = int(math.ceil(math.log2(dim)))
        W = np.empty((dim, dim), dtype=float)
        for m in range(dim):
            g = m ^ (m >> 1)  # Gray code
            row = np.empty(dim, dtype=float)
            for t in range(dim):
                val = -1.0 if self._parity(g & t) else 1.0
                row[t] = val
            W[m, :] = row
        return W

    def _build_walsh_qr(self, dim: int) -> np.ndarray:
        """Row-orthonormalize the Walsh-like seed via QR on the transposed matrix to
        preserve the initial sequency ordering across rows.
        Returns P with shape (dim, dim) and PP^T = I.
        """
        W = self._build_walsh_seed(dim=dim)
        # Row-wise Gram-Schmidt via QR on transpose
        Q, _ = np.linalg.qr(W.T)
        P = Q.T  # rows are orthonormal, ordered by the original row order
        return P.astype(float, copy=False)

    def _chirp(self, layer: int, dim: int) -> np.ndarray:
        """Deterministic layer chirp vector in {±1}^dim using golden-angle modulation."""
        t = np.arange(dim, dtype=float)
        phase = 2.0 * math.pi * self._tau * (layer + 1) * (t + 0.5) / float(dim)
        v = np.cos(phase)
        chi = np.where(v >= 0.0, 1.0, -1.0)
        return chi

    def _affine_index(self, q: int, layer: int, a_l: int, b_l: int) -> int:
        """Affine row index i(q, l) = (l*Q + a_l*q + b_l) mod 80."""
        return int((layer * self.n_qubits + a_l * q + b_l) % self.FEATURE_DIM)

    def _layer_scalers(self, layer: int) -> float:
        """Common fractional schedule value for a given layer."""
        return 2.0 * self._frac(self._tau * layer) - 1.0

    def _qubit_scalers(self, layer: int) -> np.ndarray:
        """Per-qubit staggering scalar term epsilon * (2 frac(tau*(l + q/Q)) - 1)."""
        q = np.arange(self.n_qubits, dtype=float)
        val = 2.0 * np.modf(self._tau * (layer + q / float(self.n_qubits)))[0] - 1.0
        return val

    # =============================
    # Feature map circuit
    # =============================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the WQR-RDB-GED feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Center input
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self.FEATURE_DIM, "Input x must have shape (80,)"
        x_tilde = x - 0.5

        Q = self.n_qubits
        L = self.layers

        # Precompute constants for this call
        # Note: IsingZZ(phi) implements exp(-i * phi/2 * ZZ). To realize e^{i ζ ZZ}, set phi = -2ζ.

        for l in range(L):
            # Per-layer Hadamards
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Dithering schedules
            layer_center = self._layer_scalers(l)  # in [-1,1]
            ring_zeta_l = self.zeta * (1.0 + self.eta * layer_center)
            chord_zeta_l = self.zeta_c * (
                1.0 + self.eta * (2.0 * self._frac(self._tau * (l + 0.5)) - 1.0)
            )

            # Affine row-index scrambling parameters
            a_idx = int(math.floor(len(self.U80) * self._frac(self._tau * l))) if self.U80 else 0
            a_l = self.U80[a_idx] if self.U80 else 1
            b_l = int(math.floor(self.FEATURE_DIM * self._frac(self._tau * l)))

            # Chirp vector for this layer
            chi_l = self._chirp(layer=l, dim=self.FEATURE_DIM)

            # Per-qubit scale factors s_{l,q}
            qubit_stagger = self._qubit_scalers(layer=l)  # shape (Q,)
            s_lq = self.s0 * (1.0 + self.delta * layer_center + self.epsilon * qubit_stagger)

            # Pre-balance phases theta_q^{(l)}
            theta = np.empty(Q, dtype=float)
            for q in range(Q):
                idx = self._affine_index(q=q, layer=l, a_l=a_l, b_l=b_l)
                # inner product < chi ⊙ P[idx], x_tilde >
                row = chi_l * self.P[idx]
                dot_val = float(np.dot(row, x_tilde))
                theta[q] = 2.0 * math.pi * s_lq[q] * dot_val

            # Ring-differential balancing: theta_tilde = theta - 0.5*(shift_left + shift_right)
            if Q >= 2:
                theta_left = np.roll(theta, shift=1)
                theta_right = np.roll(theta, shift=-1)
                theta_tilde = theta - 0.5 * (theta_left + theta_right)
            else:
                theta_tilde = theta

            # Apply RZ encodings
            for q in range(Q):
                qml.RZ(phi=theta_tilde[q], wires=q)

            # ZZ ring with d=1 links (include the wrap edge)
            if Q >= 2:
                phi_ring = -2.0 * ring_zeta_l
                for q in range(Q):
                    qml.IsingZZ(phi=phi_ring, wires=[q, (q + 1) % Q])

            # Single translational ZZ chord at distance d_l in coprimes set C
            if self.C_coprimes:
                d_idx = int(math.floor(len(self.C_coprimes) * self._frac(self._tau * l)))
                d_l = self.C_coprimes[d_idx]
                phi_chord = -2.0 * chord_zeta_l
                for q in range(Q):
                    q2 = (q + d_l) % Q
                    # unique anchors: apply once per undirected pair
                    if q < q2:
                        qml.IsingZZ(phi=phi_chord, wires=[q, q2])

            # Layer trailing RX(pi/2)
            for q in range(Q):
                qml.RX(phi=math.pi / 2.0, wires=q)
