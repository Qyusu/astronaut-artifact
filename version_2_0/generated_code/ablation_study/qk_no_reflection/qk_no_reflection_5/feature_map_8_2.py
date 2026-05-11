import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List


class WQR2RFRDBFeatureMap(BaseFeatureMap):
    """Walsh-QR RZ with Two-Row Fused Angles and Ring-Differential Balance (WQR-2RF-RDB).

    Backbone:
      - Orthonormal sequency-ordered Walsh-QR bank P over 80 PCA features.
      - Explicit centering x -> x - 0.5.
      - Single-axis RZ encoding with golden-angle layer dithering and per-qubit staggering.
      - Deterministic layer chirp sign flips.
      - ZZ ring entangler and a single translational ZZ chord per layer (unique anchors).

    Refinements:
      - Two-row fused angles per qubit.
      - Ring-differential balancing before RZ.

    All parameters are deterministic and non-trainable.
    """

    FEATURE_DIM: int = 80

    def __init__(
        self,
        n_qubits: int,
        layers: int | None = None,
        s0: float = 1.0,
        delta: float = 0.35,
        epsilon: float = 0.08,
        beta: float = 0.25,
        zeta: float = math.pi / 4.0,
        zeta_chord: float = math.pi / 6.0,
    ) -> None:
        """Initialize the WQR-2RF-RDB feature map.

        Args:
            n_qubits (int): number of qubits.
            layers (int | None, optional): circuit depth; default ceil(80 / n_qubits).
            s0 (float, optional): base encoding strength.
            delta (float, optional): per-layer golden-angle dithering magnitude for encoding.
            epsilon (float, optional): per-qubit staggering magnitude for encoding.
            beta (float, optional): fusion weight for the complementary Walsh row.
            zeta (float, optional): ZZ ring entangler base angle.
            zeta_chord (float, optional): ZZ chord entangler base angle.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(math.ceil(self.FEATURE_DIM / n_qubits)) if layers is None else int(layers)
        self.s0: float = float(s0)
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.beta: float = float(beta)
        self.zeta: float = float(zeta)
        self.zeta_c: float = float(zeta_chord)

        # constants
        self._tau: float = (math.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate

        # Precompute orthonormal Walsh-QR bank P (80 x 80)
        self.P: np.ndarray = self._build_walsh_qr(dim=self.FEATURE_DIM)

        # Units modulo 80 (coprimes), for affine row-index scrambling
        self.U80: List[int] = [a for a in range(1, self.FEATURE_DIM) if math.gcd(a, self.FEATURE_DIM) == 1]

        # Co-primes for chord distances with current qubit count
        self.C_coprimes: List[int] = [d for d in range(2, max(2, self.n_qubits)) if math.gcd(d, self.n_qubits) == 1]

    # ---------- utilities ----------
    def _frac(self, x: float) -> float:
        return x - math.floor(x)

    def _parity(self, v: int) -> int:
        return bin(v).count("1") & 1

    def _build_walsh_seed(self, dim: int) -> np.ndarray:
        """Sequency-ordered Walsh-like ±1 seed using Gray code for rows."""
        W = np.empty((dim, dim), dtype=float)
        for m in range(dim):
            g = m ^ (m >> 1)  # Gray code index
            row = np.empty(dim, dtype=float)
            for t in range(dim):
                row[t] = -1.0 if self._parity(g & t) else 1.0
            W[m, :] = row
        return W

    def _build_walsh_qr(self, dim: int) -> np.ndarray:
        """Row-orthonormalize seed via QR on transpose to preserve row order."""
        W = self._build_walsh_seed(dim=dim)
        Qm, _ = np.linalg.qr(W.T)
        P = Qm.T
        return P.astype(float, copy=False)

    def _chirp(self, layer: int, dim: int) -> np.ndarray:
        """Layer chirp vector in {±1}^dim driven by golden angle."""
        t = np.arange(dim, dtype=float)
        phase = 2.0 * math.pi * self._tau * (layer + 1) * (t + 0.5) / float(dim)
        chi = np.where(np.cos(phase) >= 0.0, 1.0, -1.0)
        return chi

    def _affine_index(self, q: int, layer: int, a_l: int, b_l: int) -> int:
        return int((layer * self.n_qubits + a_l * q + b_l) % self.FEATURE_DIM)

    def _layer_center_term(self, layer: int) -> float:
        return 2.0 * self._frac(self._tau * layer) - 1.0

    def _qubit_stagger_terms(self, layer: int) -> np.ndarray:
        q = np.arange(self.n_qubits, dtype=float)
        return 2.0 * np.modf(self._tau * (layer + q / float(self.n_qubits)))[0] - 1.0

    # ---------- feature map ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the WQR-2RF-RDB feature map.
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

        for l in range(L):
            # Initial Hadamards for the layer
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Affine row-index scrambling params
            a_idx = int(math.floor(len(self.U80) * self._frac(self._tau * l))) if self.U80 else 0
            a_l = self.U80[a_idx] if self.U80 else 1
            b_l = int(math.floor(self.FEATURE_DIM * self._frac(self._tau * l)))

            # Chirp vector for this layer
            chi_l = self._chirp(layer=l, dim=self.FEATURE_DIM)

            # Per-qubit scale factors s_{l,q}
            layer_center = self._layer_center_term(layer=l)
            qubit_stagger = self._qubit_stagger_terms(layer=l)  # shape (Q,)
            s_lq = self.s0 * (1.0 + self.delta * layer_center + self.epsilon * qubit_stagger)

            # Two-row fused phases theta_q^{(l)}
            theta = np.empty(Q, dtype=float)
            half = self.FEATURE_DIM // 2  # 40 for dim=80
            for q in range(Q):
                idx1 = self._affine_index(q=q, layer=l, a_l=a_l, b_l=b_l)
                idx2 = (idx1 + half) % self.FEATURE_DIM
                row1 = chi_l * self.P[idx1]
                row2 = chi_l * self.P[idx2]
                dot1 = float(np.dot(row1, x_tilde))
                dot2 = float(np.dot(row2, x_tilde))
                theta[q] = 2.0 * math.pi * (s_lq[q] * dot1 + self.beta * dot2)

            # Ring-differential balancing across qubits
            if Q >= 2:
                theta_left = np.roll(theta, shift=1)
                theta_right = np.roll(theta, shift=-1)
                theta_tilde = theta - 0.5 * (theta_left + theta_right)
            else:
                theta_tilde = theta

            # Apply RZ encodings
            for q in range(Q):
                qml.RZ(phi=theta_tilde[q], wires=q)

            # ZZ ring (include wrap edge). To realize e^{i ζ ZZ}, use IsingZZ(phi=-2ζ).
            if Q >= 2:
                phi_ring = -2.0 * self.zeta
                for q in range(Q):
                    qml.IsingZZ(phi=phi_ring, wires=[q, (q + 1) % Q])

            # Single translational ZZ chord at distance d_l (unique anchors q<q2)
            if self.C_coprimes:
                d_idx = int(math.floor(len(self.C_coprimes) * self._frac(self._tau * l)))
                d_l = self.C_coprimes[d_idx]
                phi_chord = -2.0 * self.zeta_c
                for q in range(Q):
                    q2 = (q + d_l) % Q
                    if q < q2:
                        qml.IsingZZ(phi=phi_chord, wires=[q, q2])

            # Trailing RX(pi/2)
            for q in range(Q):
                qml.RX(phi=math.pi / 2.0, wires=q)
