import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd


class WQRZMB_CDE_PSAFeatureMap(BaseFeatureMap):
    """Walsh-QR RZ with Zero-Mean + Chord-Differential Encoding and Parity-Split Affine Indexing (WQR-ZMB-CDE-PSA).

    A depth-L, qubit-agnostic feature map implementing:
      - Walsh-like bank with QR orthonormalization (80x80) and deterministic chirp sign flips
      - Zero-mean balancing of per-qubit phases
      - Ring ZZ entanglers and a per-layer ZZ chord entangler at irrational-like distance
      - Parity-split affine row indexing for orthonormal coverage and diversity

    Args:
        n_qubits (int): number of qubits Q
        n_layers (int, optional): circuit depth (time-multiplexed layers). Defaults to ceil(80/Q).
        delta (float, optional): layer-scale dithering amplitude. Defaults to 0.35.
        epsilon (float, optional): per-qubit staggering amplitude. Defaults to 0.08.
        zeta (float, optional): ring ZZ strength (rad). Defaults to np.pi/4.
        zeta_c (float, optional): chord ZZ strength (rad). Defaults to np.pi/6.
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
        self._tau: float = (np.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate
        self._units80: np.ndarray = self._build_units80()  # U80 = {a in [1..79] : gcd(a,80)=1}
        self._P: np.ndarray = self._build_walsh_qr_bank()  # 80x80 orthonormal rows
        self._wire_indices: np.ndarray = np.arange(self.n_qubits, dtype=int)
        self._coprimes_Q: list[int] = self._coprime_distances(self.n_qubits)  # chord distances

    # ---------------------------- utilities ----------------------------
    def _frac(self, x: float) -> float:
        return x - np.floor(x)

    def _build_units80(self) -> np.ndarray:
        # numbers in [1,79] coprime with 80
        units = [a for a in range(1, self._DIM) if gcd(a, self._DIM) == 1]
        return np.array(units, dtype=int)

    def _build_walsh_qr_bank(self) -> np.ndarray:
        # Construct sequency-like square-wave bank and orthonormalize via QR.
        N = self._DIM
        t = np.arange(N, dtype=float)
        V = np.zeros((N, N), dtype=float)
        for k in range(N):
            if k == 0:
                v = np.ones(N, dtype=float)
            else:
                # square wave with k cycles over N samples (sequency-like)
                v = np.sign(np.sin(2.0 * np.pi * (k) * t / N))
                v[v == 0.0] = 1.0
            V[k, :] = v
        # Orthonormalize rows in order using QR on V^T
        Q, _ = np.linalg.qr(V.T)
        P = Q.T  # rows are orthonormal
        # Ensure deterministic orientation (optional sign fix: make first nonzero entry positive)
        for r in range(N):
            row = P[r, :]
            idx = np.flatnonzero(np.abs(row) > 1e-12)
            if idx.size > 0 and row[idx[0]] < 0:
                P[r, :] *= -1.0
        return P

    def _chirp(self, layer: int) -> np.ndarray:
        # Deterministic ±1 pattern per layer (preserves orthonormality under elementwise sign flip)
        j = np.arange(self._DIM, dtype=float) + 0.5
        phase = 2.0 * np.pi * self._tau * (layer + 1) * j
        chi = np.sign(np.sin(phase))
        chi[chi == 0.0] = 1.0
        return chi.astype(float)

    def _coprime_distances(self, Q: int) -> list[int]:
        # chord distances d in [2, Q-1] coprime with Q
        if Q <= 3:
            # For small Q, preserve available valid distances
            return [d for d in range(2, Q) if gcd(d, Q) == 1]
        return [d for d in range(2, Q) if gcd(d, Q) == 1]

    def _unique_anchors(self, d: int, Q: int) -> list[int]:
        anchors: list[int] = []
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

        # Layer loop
        for l in range(self.n_layers):
            # Parity-split affine indexing parameters (deterministic, golden schedule)
            frac_l = self._frac(self._tau * l)
            idx_even = int(np.floor(len(self._units80) * frac_l)) % len(self._units80)
            idx_odd = int(
                np.floor(len(self._units80) * self._frac(self._tau * (l + 0.5)))
            ) % len(self._units80)
            a_even = self._units80[idx_even]
            a_odd = self._units80[idx_odd]
            b_l = int(np.floor(self._DIM * frac_l))

            # Chirp and scaling
            chi_l = self._chirp(l)  # (80,)
            q_arr = self._wire_indices.astype(float)
            s_l = self._S0 * (
                1.0
                + self.delta * (2.0 * self._frac(self._tau * l) - 1.0)
                + self.epsilon * (2.0 * self._frac(self._tau * (l + q_arr / Q)) - 1.0)
            )  # (Q,)

            # Base phases per qubit from Walsh-QR projections with chirp
            theta = np.zeros(Q, dtype=float)
            for q in range(Q):
                a_par = a_even if (q % 2 == 0) else a_odd
                row_idx = (l * Q + a_par * q + b_l) % self._DIM
                proj_row = self._P[row_idx, :] * chi_l  # elementwise sign flip preserves orthonormality
                dot_val = float(np.dot(proj_row, x_centered))
                theta[q] = 2.0 * np.pi * s_l[q] * dot_val

            # Zero-mean balancing
            mu_l = float(np.mean(theta))
            theta_bar = theta - mu_l

            # Chord distance selection and unique anchor set
            if len(self._coprimes_Q) > 0:
                d = self._coprimes_Q[
                    int(np.floor(len(self._coprimes_Q) * self._frac(self._tau * l))) % len(self._coprimes_Q)
                ]
                anchors = self._unique_anchors(d=d, Q=Q)
            else:
                d = None
                anchors = []

            # Chord-differential encoding (CDE)
            theta_hat = theta_bar.copy()
            visited = np.zeros(Q, dtype=bool)
            for q in anchors:
                p = (q + (d if d is not None else 0)) % Q
                diff = 0.5 * (theta_bar[q] - theta_bar[p])
                theta_hat[q] = diff
                theta_hat[p] = -diff
                visited[q] = True
                visited[p] = True
            # Unmatched (in odd Q) keep theta_bar, which is already in theta_hat

            # Per-layer circuit: H^{⊗Q} → RZ(θ̂) → ZZ ring → ZZ chord → RX(pi/2)
            for q in range(Q):
                qml.H(wires=q)
            for q in range(Q):
                qml.RZ(phi=theta_hat[q], wires=q)
            # Ring ZZ entangler (use phi = -2*zeta to match e^{i zeta ZZ})
            for q in range(Q):
                qml.IsingZZ(phi=-2.0 * self.zeta, wires=[q, (q + 1) % Q])
            # Chord ZZ entangler at distance d
            if d is not None and len(anchors) > 0:
                for q in anchors:
                    p = (q + d) % Q
                    qml.IsingZZ(phi=-2.0 * self.zeta_c, wires=[q, p])
            # Final RX
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
