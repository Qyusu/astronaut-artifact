import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class WQRXXTCEAFeatureMap(BaseFeatureMap):
    """Walsh‑QR RZ + ZZ Ring with XX‑Twirled Translational Chords and Edge‑Aware Rows (WQR‑XXTC‑EA).

    Implements a data-reuploading feature map that:
      - builds a sequency-ordered Walsh bank and orthonormalizes it via QR;
      - centers inputs; applies per-layer single RZ encodings with golden-angle dithering and chirp;
      - uses a ZZ ring and an XX-twirled long-range chord entangler with edge-aware row assignment;
      - repeats for L = ceil(80 / n_qubits) layers (optionally with repeats>1).

    Args:
        n_qubits (int): number of qubits (dynamic, any >=1).
        repeats (int, optional): additional repetition factor for the L base layers. Defaults to 1.
        delta (float, optional): golden-angle dithering strength (layer-level). Defaults to 0.35.
        epsilon (float, optional): per-qubit stagger dithering strength. Defaults to 0.08.
        zeta_ring (float, optional): ZZ ring coupling strength (target ζ). Defaults to np.pi/4.
        zeta_chord (float, optional): chord ZZ coupling strength (target ζ_c). Defaults to np.pi/6.
    """

    def __init__(
        self,
        n_qubits: int,
        repeats: int = 1,
        delta: float = 0.35,
        epsilon: float = 0.08,
        zeta_ring: float = np.pi / 4,
        zeta_chord: float = np.pi / 6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.repeats: int = max(1, int(repeats))
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.zeta_ring: float = float(zeta_ring)
        self.zeta_chord: float = float(zeta_chord)

        # constants
        self.n_features: int = 80
        self.tau: float = (np.sqrt(5.0) - 1.0) / 2.0  # golden ratio fractional complement
        self._half_idx_shift: int = self.n_features // 2  # 40 for 80-dim

        # projection bank P in R^{80x80}: sequency-ordered Walsh -> QR orthonormalized
        self.P: np.ndarray = self._build_projection_bank(n=self.n_features)

    # ---------------------- helpers ----------------------
    @staticmethod
    def _frac(x):
        x_arr = np.asarray(x, dtype=float)
        y = x_arr - np.floor(x_arr)
        if np.ndim(y) == 0:
            return float(y)
        return y

    def _rademacher(self, j: int, n: np.ndarray, N: int) -> np.ndarray:
        # square-wave Rademacher at dyadic frequency 2^{j}
        # sample midpoints to avoid zeros
        t = (n + 0.5) / float(N)
        v = np.sign(np.sin((2 ** (j + 1)) * np.pi * t))
        v[v == 0] = 1.0
        return v

    def _sequency_ordered_walsh(self, N: int) -> np.ndarray:
        # Build an N x N sequency-ordered Walsh-like matrix for arbitrary N via Gray coding of k
        n = np.arange(N, dtype=float)
        nbits = int(math.ceil(math.log2(max(2, N))))
        W = np.empty((N, N), dtype=float)
        for k in range(N):
            g = k ^ (k >> 1)  # Gray code
            row = np.ones(N, dtype=float)
            for j in range(nbits):
                if (g >> j) & 1:
                    row *= self._rademacher(j=j, n=n, N=N)
            W[k, :] = row
        return W

    def _build_projection_bank(self, n: int) -> np.ndarray:
        # Sequency-ordered Walsh followed by QR to ensure orthonormal rows
        B = self._sequency_ordered_walsh(N=n)
        # Orthonormalize (rows) using QR on transpose, then transpose back
        Q, _ = np.linalg.qr(B.T)
        P = Q.T  # P is orthogonal -> rows orthonormal, preserves row ordering stability
        # Ensure numerical stability to double precision
        return P.astype(float, copy=False)

    def _coprime_distances(self, Q: int) -> List[int]:
        return [d for d in range(2, Q) if math.gcd(d, Q) == 1]

    def _distance_for_layer(self, layer: int, Q: int, C: List[int]) -> int:
        if not C:
            return 0
        r = self._frac(self.tau * layer)
        idx = int(math.floor(len(C) * r)) % len(C)
        return C[idx]

    def _unique_anchor_set(self, Q: int, d: int) -> List[int]:
        # Greedy perfect matching (when possible); covers each pair (q, q+d) once
        if d <= 0:
            return []
        visited = set()
        anchors: List[int] = []
        for q in range(Q):
            if q in visited:
                continue
            p = (q + d) % Q
            if p in visited or p == q:
                continue
            anchors.append(q)
            visited.add(q)
            visited.add(p)
            if len(visited) >= Q:
                break
        return anchors

    def _chirp_vector(self, layer: int, N: int) -> np.ndarray:
        # Mild sign-chirp using golden ratio phase; deterministic ±1
        j = np.arange(N, dtype=float)
        phase = self._frac(self.tau * (layer + j / float(N)))
        chi = np.where(phase < 0.5, 1.0, -1.0)
        return chi

    # -------------------- feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the WQR‑XXTC‑EA feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return

        # Prepare input vector (centered); robust to minor shape deviations
        x = np.asarray(x, dtype=float).ravel()
        if x.size < self.n_features:
            xw = np.zeros(self.n_features, dtype=float)
            xw[: x.size] = x
            x = xw
        elif x.size > self.n_features:
            x = x[: self.n_features]
        # Sanitize to avoid NaN/Inf related numerical warnings in downstream dot/matmul
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x_tilde = x - 0.5

        # Base number of layers to tile all 80 rows
        L_base = int(math.ceil(self.n_features / float(Q)))
        total_layers = L_base * self.repeats

        # Co-prime chord distances (translational long-range coupling)
        C = self._coprime_distances(Q=Q)

        # Precompute constant ZZ phases for PennyLane's IsingZZ (exp[-i phi/2 ZZ])
        phi_ring = -2.0 * self.zeta_ring
        phi_chord = -2.0 * self.zeta_chord

        # Main layered feature map
        for rep in range(self.repeats):
            for ell in range(L_base):
                layer_id = rep * L_base + ell  # global layer index for dithering schedule

                # Edge-aware row assignment along chord
                d_ell = self._distance_for_layer(layer=layer_id, Q=Q, C=C)
                anchors = self._unique_anchor_set(Q=Q, d=d_ell)

                # Base indices for each qubit
                base_idx = np.mod(ell * Q + np.arange(Q), self.n_features)
                idx = base_idx.copy()
                # Override partner indices: i(partner) = (i(anchor) + N/2) mod N
                for a in anchors:
                    p = (a + d_ell) % Q
                    idx[p] = (idx[a] + self._half_idx_shift) % self.n_features

                # Chirp vector and scale factors
                chi = self._chirp_vector(layer=layer_id, N=self.n_features)
                rL = self._frac(self.tau * layer_id)

                # Per-qubit RZ angles
                thetas = []
                for q in range(Q):
                    rq = self._frac(self.tau * (layer_id + q / float(Q)))
                    s = 1.0 + self.delta * (2.0 * rL - 1.0) + self.epsilon * (2.0 * rq - 1.0)
                    row = self.P[idx[q], :] * chi
                    angle = 2.0 * np.pi * s * float(np.dot(row, x_tilde))
                    thetas.append(angle)

                # Per-layer unitary (as applied, top-to-bottom):
                # H^{⊗Q}
                for q in range(Q):
                    qml.H(wires=q)
                # ∏ RZ_q(theta_q)
                for q in range(Q):
                    qml.RZ(phi=thetas[q], wires=q)
                # ZZ ring with coupling ζ
                if Q >= 2:
                    for q in range(Q):
                        qml.IsingZZ(phi=phi_ring, wires=[q, (q + 1) % Q])
                # XX-twirled chord: H^{⊗Q} · chordZZ · H^{⊗Q}
                if d_ell > 0 and anchors:
                    for q in range(Q):
                        qml.H(wires=q)
                    for a in anchors:
                        p = (a + d_ell) % Q
                        qml.IsingZZ(phi=phi_chord, wires=[a, p])
                    for q in range(Q):
                        qml.H(wires=q)
                # Final RX(pi/2) per layer
                for q in range(Q):
                    qml.RX(phi=np.pi / 2.0, wires=q)
