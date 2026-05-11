import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import List


class WQRWZMBMLSALLCFeatureMap(BaseFeatureMap):
    """WQR-WZMB-MLS-ALLC feature map.

    Implements Walsh-QR RZ with Weighted Zero-Mean, m-Sequence Masks, and
    Half-Strength Chord Every Layer (correct Ising mapping).

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): circuit depth L. Default is 8 (covers 80 dims with Q=10).
        s0 (float, optional): global encoding scale. Default is 1.0.
        delta (float, optional): layer-wise dithering magnitude. Default is 0.35.
        epsilon (float, optional): per-qubit stagger magnitude. Default is 0.08.
        ring_phi (float, optional): IsingZZ angle for ring entangler. Default is -pi/2.
        chord_phi (float, optional): IsingZZ angle for chord entangler each layer. Default is -pi/6.
    """

    # fixed design constants
    NFEAT: int = 80  # PCA features
    MSEQ_LEN: int = 127  # maximal-length sequence period
    TAU_S: float = (np.sqrt(5.0) - 1.0) / 2.0  # ~0.618...
    TAU_M: float = np.sqrt(2.0) - 1.0  # ~0.414...

    def __init__(
        self,
        n_qubits: int,
        layers: int = 8,
        s0: float = 1.0,
        delta: float = 0.35,
        epsilon: float = 0.08,
        ring_phi: float = -np.pi / 2.0,
        chord_phi: float = -np.pi / 6.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.s0: float = float(s0)
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.ring_phi: float = float(ring_phi)
        self.chord_phi: float = float(chord_phi)

        # precompute Walsh-QR bank P (80x80)
        self.P: np.ndarray = self._build_walsh_qr_bank(self.NFEAT)

        # precompute unit group U_80 (integers coprime with 80)
        self.units80: List[int] = [a for a in range(1, self.NFEAT) if gcd(a, self.NFEAT) == 1]

        # m-sequence +/-1 of length 127 using LFSR with primitive poly x^7 + x^3 + 1
        self.mseq_pm1: np.ndarray = self._build_mseq_pm1(self.MSEQ_LEN)

        # chord distances set C = {d in 2..Q-1 : gcd(d,Q)=1}, and if Q even, keep only odd d
        self.chord_distances: List[int] = self._build_chord_distances(self.n_qubits)

    @staticmethod
    def _fract(x: float) -> float:
        return x - np.floor(x)

    @staticmethod
    def _sylvester_hadamard(n: int) -> np.ndarray:
        """Construct Sylvester-type Hadamard matrix of order n=2^k with entries +/-1.
        """
        if n & (n - 1) != 0:
            raise ValueError("n must be a power of two for Sylvester Hadamard")
        H = np.array([[1]], dtype=float)
        k = int(np.log2(n))
        for _ in range(k):
            H = np.block([[H, H], [H, -H]])
        return H

    @staticmethod
    def _sequency_order_indices(H: np.ndarray) -> np.ndarray:
        """Return indices that sort rows of H by sequency (number of sign changes)."""
        # count sign changes per row
        changes = np.count_nonzero(H[:, 1:] != H[:, :-1], axis=1)
        return np.argsort(changes)

    def _build_walsh_qr_bank(self, dim: int) -> np.ndarray:
        """Build 80x80 Walsh-QR orthonormal bank P.
        Steps: build 128x128 Sylvester Hadamard, sequency-order rows and columns,
        take top-left 80x80 block, apply QR to orthonormalize.
        """
        H128 = self._sylvester_hadamard(128)
        # Sequencing order
        row_ord = self._sequency_order_indices(H128)
        H128 = H128[row_ord, :]
        col_ord = self._sequency_order_indices(H128.T)
        H128 = H128[:, col_ord]
        # Take top-left block and normalize entries
        C = H128[:dim, :dim].astype(float)
        # QR factorization to obtain an orthonormal basis (Walsh-QR)
        Q, _ = np.linalg.qr(C)
        return Q  # 80x80, orthonormal

    @staticmethod
    def _build_mseq_pm1(length: int) -> np.ndarray:
        """Build a maximal-length +/-1 m-sequence of given length using a 7-bit LFSR.
        Primitive polynomial: x^7 + x^3 + 1 (taps at [6, 2] zero-based).
        """
        reg = np.ones(7, dtype=np.uint8)  # non-zero initial state
        taps = (6, 2)
        seq_bits = []
        for _ in range(length):
            out = reg[-1]
            seq_bits.append(out)
            newbit = reg[taps[0]] ^ reg[taps[1]]
            reg[1:] = reg[:-1]
            reg[0] = newbit
        seq_bits = np.array(seq_bits, dtype=np.uint8)
        # map {0,1} -> {-1,+1}
        pm1 = 2.0 * seq_bits.astype(float) - 1.0
        return pm1

    @staticmethod
    def _build_chord_distances(Q: int) -> List[int]:
        if Q <= 2:
            return []
        C = [d for d in range(2, Q) if gcd(d, Q) == 1]
        if Q % 2 == 0:
            C = [d for d in C if d % 2 == 1]
        return C

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of WQR-WZMB-MLS-ALLC feature map.
        The input data is a sample of MNIST image data compressed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return

        # center data: x_tilde = x - 0.5
        x = np.asarray(x).reshape(-1)
        if x.shape[0] < self.NFEAT:
            # pad with zeros if shorter (robustness)
            xt = np.zeros(self.NFEAT, dtype=float)
            xt[: x.shape[0]] = x
            x = xt
        x_tilde = x[: self.NFEAT].astype(float) - 0.5

        # precompute constants for all layers
        for ell in range(self.layers):
            # H^{\otimes Q}
            for q in range(Q):
                qml.Hadamard(wires=q)

            # affine scrambling indices a_ell, b_ell using TAU_M
            f_m = self._fract(self.TAU_M * ell)
            a_idx = int(np.floor(len(self.units80) * f_m)) if self.units80 else 0
            a_ell = self.units80[a_idx] if self.units80 else 1
            b_ell = int(np.floor(self.NFEAT * f_m)) % self.NFEAT

            # m-sequence mask shifted by s_ell
            s_ell = int(np.floor(self.MSEQ_LEN * f_m)) % self.MSEQ_LEN
            # construct chi_ell[n] = m[(n + s_ell) mod 127] for n=0..79
            chi_ell = np.fromiter(
                (self.mseq_pm1[(n + s_ell) % self.MSEQ_LEN] for n in range(self.NFEAT)),
                dtype=float,
                count=self.NFEAT,
            )

            # per-qubit scales s_{ell,q}
            f_s_layer = 2.0 * self._fract(self.TAU_S * ell) - 1.0
            s_weights = np.empty(Q, dtype=float)
            thetas = np.empty(Q, dtype=float)

            for q in range(Q):
                # index mapping i(q, ell) in [0,79]
                idx = (ell * Q + a_ell * q + b_ell) % self.NFEAT
                P_row = self.P[idx, :]  # 80
                masked_row = chi_ell * P_row

                # per-qubit stagger term
                f_s_qubit = 2.0 * self._fract(self.TAU_S * (ell + q / max(Q, 1))) - 1.0
                s_lq = self.s0 * (1.0 + self.delta * f_s_layer + self.epsilon * f_s_qubit)
                s_weights[q] = s_lq

                inner = float(masked_row @ x_tilde)
                theta_q = 2.0 * np.pi * s_lq * inner
                thetas[q] = theta_q

            # weighted zero-mean correction
            denom = float(np.sum(s_weights)) if Q > 0 else 1.0
            mu_w = float(np.sum(s_weights * thetas)) / denom
            thetas_hat = thetas - mu_w

            # RZ encodings
            for q in range(Q):
                qml.RZ(phi=float(thetas_hat[q]), wires=q)

            # entanglers
            if Q >= 2:
                # ring ZZ with phi = -pi/2
                for q in range(Q):
                    qml.IsingZZ(phi=self.ring_phi, wires=(q, (q + 1) % Q))

                # chord ZZ every layer at half-strength, unique anchors
                if self.chord_distances:
                    c_idx = int(np.floor(len(self.chord_distances) * self._fract(self.TAU_S * ell)))
                    d_ell = self.chord_distances[c_idx]
                    for q in range(Q):
                        q2 = (q + d_ell) % Q
                        if q2 > q:  # unique undirected edge
                            qml.IsingZZ(phi=self.chord_phi, wires=(q, q2))

            # trailing RX(pi/2) for all qubits
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
