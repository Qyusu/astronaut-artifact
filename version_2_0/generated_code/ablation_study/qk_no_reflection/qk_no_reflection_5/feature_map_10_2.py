import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import List


class WQRZMB_CDE_ICLFeatureMap(BaseFeatureMap):
    """Walsh-QR RZ with Zero-Mean + Chord-Differential Encoding and Interleaved Chord Layers (WQR-ZMB-CDE-ICL).

    Implements a qubit-agnostic, depth-L feature map using:
      - Orthonormal Walsh-QR projection bank (80x80)
      - Input centering, layer/qubit dithering, deterministic chirp flips
      - Affine row-index scrambling
      - Ring ZZ every layer and a translational ZZ chord only on even layers
      - Chord-differential encoding (CDE) applied only on chorded (even) layers

    Args:
        n_qubits (int): number of qubits Q
        n_layers (int | None, optional): circuit depth; defaults to ceil(80/Q)
        delta (float, optional): layer-scale dithering amplitude (~0.35)
        epsilon (float, optional): per-qubit staggering amplitude (~0.08)
        zeta (float, optional): ring ZZ strength (rad), default pi/4
        zeta_c (float, optional): chord ZZ strength (rad), default pi/6
    """

    # fixed design constants
    _DIM: int = 80  # PCA dimension
    _S0: float = 1.0

    def __init__(
        self,
        n_qubits: int,
        n_layers: int | None = None,
        delta: float = 0.35,
        epsilon: float = 0.08,
        zeta: float = np.pi / 4,
        zeta_c: float = np.pi / 6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(np.ceil(self._DIM / n_qubits)) if n_layers is None else int(n_layers)
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.zeta: float = float(zeta)
        self.zeta_c: float = float(zeta_c)

        # constants and precomputations
        self._tau: float = (np.sqrt(5.0) - 1.0) / 2.0  # golden-ratio conjugate
        self._units80: np.ndarray = self._build_units80()  # U80 = {a in [1..79] : gcd(a,80)=1}
        self._P: np.ndarray = self._build_walsh_qr_bank()  # 80x80 orthonormal rows
        self._wire_indices: np.ndarray = np.arange(self.n_qubits, dtype=int)
        self._coprimes_Q: List[int] = self._coprime_distances(self.n_qubits)  # chord distances

    # ---------------------------- utilities ----------------------------
    def _frac(self, x: float) -> float:
        return x - np.floor(x)

    def _build_units80(self) -> np.ndarray:
        # numbers in [1,79] coprime with 80
        units = [a for a in range(1, self._DIM) if gcd(a, self._DIM) == 1]
        return np.array(units, dtype=int)

    def _build_walsh_qr_bank(self) -> np.ndarray:
        # Construct a sequency-like square-wave bank and orthonormalize via QR.
        N = self._DIM
        t = np.arange(N, dtype=float)
        V = np.zeros((N, N), dtype=float)
        for k in range(N):
            if k == 0:
                v = np.ones(N, dtype=float)
            else:
                # square wave with k cycles over N samples (sequency-like)
                v = np.sign(np.sin(2.0 * np.pi * k * t / N))
                v[v == 0.0] = 1.0
            V[k, :] = v
        # Orthonormalize rows in order using QR on V^T
        Qm, _ = np.linalg.qr(V.T)
        P = Qm.T  # rows are orthonormal
        # Deterministic row orientation: make first nonzero positive
        for r in range(N):
            row = P[r, :]
            nz = np.flatnonzero(np.abs(row) > 1e-12)
            if nz.size > 0 and row[nz[0]] < 0:
                P[r, :] *= -1.0
        return P

    def _chirp(self, layer: int) -> np.ndarray:
        # Deterministic ±1 pattern per layer (preserves orthonormality under elementwise sign flip)
        j = np.arange(self._DIM, dtype=float) + 0.5
        phase = 2.0 * np.pi * self._tau * (layer + 1) * j
        chi = np.sign(np.sin(phase))
        chi[chi == 0.0] = 1.0
        return chi.astype(float)

    def _coprime_distances(self, Q: int) -> List[int]:
        # chord distances d in [2, Q-1] coprime with Q
        if Q <= 2:
            return []
        return [d for d in range(2, Q) if gcd(d, Q) == 1]

    def _unique_anchors(self, d: int, Q: int) -> List[int]:
        anchors: List[int] = []
        for q in range(Q):
            p = (q + d) % Q
            if q < p:
                anchors.append(q)
        return anchors

    # -------------------------- feature map ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample (80,) after PCA and normalization to [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        # Center input
        x_centered = x.astype(float) - 0.5

        for l in range(self.n_layers):
            # Affine row-index scrambling parameters (golden-angle schedule)
            frac_l = self._frac(self._tau * l)
            idx_even = int(np.floor(len(self._units80) * frac_l)) % len(self._units80)
            idx_odd = int(
                np.floor(len(self._units80) * self._frac(self._tau * (l + 0.5)))
            ) % len(self._units80)
            a_even = self._units80[idx_even]
            a_odd = self._units80[idx_odd]
            b_l = int(np.floor(self._DIM * frac_l))

            # Chirp and per-qubit scaling
            chi_l = self._chirp(l)  # (80,)
            q_arr = self._wire_indices.astype(float)
            s_l = self._S0 * (
                1.0
                + self.delta * (2.0 * self._frac(self._tau * l) - 1.0)
                + self.epsilon * (2.0 * self._frac(self._tau * (l + q_arr / Q)) - 1.0)
            )  # (Q,)

            # Base phases from Walsh-QR projections with chirp
            theta = np.zeros(Q, dtype=float)
            for q in range(Q):
                a_par = a_even if (q % 2 == 0) else a_odd
                row_idx = (l * Q + a_par * q + b_l) % self._DIM
                proj_row = self._P[row_idx, :] * chi_l
                theta[q] = 2.0 * np.pi * s_l[q] * float(np.dot(proj_row, x_centered))

            # Zero-mean balancing
            theta_bar = theta - float(np.mean(theta))

            # Interleaved chord layers: even l -> chord + CDE; odd l -> ring only, no CDE
            chord_layer = (l % 2 == 0) and (len(self._coprimes_Q) > 0)
            theta_hat = theta_bar.copy()
            anchors: List[int] = []
            d: int | None = None
            if chord_layer:
                # Choose chord distance from coprimes of Q using irrational schedule
                d = self._coprimes_Q[
                    int(
                        np.floor(len(self._coprimes_Q) * self._frac(self._tau * l))
                    )
                    % len(self._coprimes_Q)
                ]
                anchors = self._unique_anchors(d=d, Q=Q)
                # CDE on anchor pairs
                for q in anchors:
                    p = (q + d) % Q
                    diff = 0.5 * (theta_bar[q] - theta_bar[p])
                    theta_hat[q] = diff
                    theta_hat[p] = -diff

            # Per-layer circuit: H^{⊗Q} → RZ(·) → ZZ ring → (optional ZZ chord) → RX(pi/2)
            for q in range(Q):
                qml.Hadamard(wires=q)
            for q in range(Q):
                angle = theta_hat[q] if chord_layer else theta_bar[q]
                qml.RZ(phi=angle, wires=q)
            # Ring ZZ entangler (IsingZZ(phi) = exp(-i phi ZZ / 2)); we need e^{i zeta ZZ}
            for q in range(Q):
                qml.IsingZZ(phi=-2.0 * self.zeta, wires=[q, (q + 1) % Q])
            # Chord ZZ entangler only on even (chorded) layers
            if chord_layer and len(anchors) > 0:
                for q in anchors:
                    p = (q + d) % Q  # type: ignore[arg-type]
                    qml.IsingZZ(phi=-2.0 * self.zeta_c, wires=[q, p])
            # Final RX(pi/2)
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
