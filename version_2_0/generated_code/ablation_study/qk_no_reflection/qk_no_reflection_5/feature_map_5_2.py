import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List


class WQR2DTCFeatureMap(BaseFeatureMap):
    """Walsh‑QR RZ + ZZ Ring with Two‑Distance Translational Chords (WQR‑2D‑TC).

    - Walsh-QR orthonormal projection bank over 80 features
    - Centered input x_tilde = x - 0.5
    - Per-layer single RZ data encoding with golden-angle dithering
    - ZZ ring (zeta_ring) and two translational chord distances per layer from co-prime set
    - Edge-aware row assignment tying complementary indices across chord endpoints

    Defaults are chosen for strong performance on 10-qubit simulators while remaining qubit-agnostic.

    Args:
        n_qubits (int): number of qubits
        delta (float, optional): golden-angle dithering strength. Defaults to 0.35.
        zeta_ring (float, optional): ZZ ring coupling ζ. Defaults to np.pi/4.
        zeta_chord (float, optional): total chord coupling ζ_c to be split equally across two distances. Defaults to np.pi/6.
        repeats (int, optional): repetition multiplier for the base layer count L=ceil(80/Q). Defaults to 1.
    """

    def __init__(
        self,
        n_qubits: int,
        delta: float = 0.35,
        zeta_ring: float = np.pi / 4,
        zeta_chord: float = np.pi / 6,
        repeats: int = 1,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.delta: float = float(delta)
        self.zeta_ring: float = float(zeta_ring)
        self.zeta_chord: float = float(zeta_chord)
        self.repeats: int = max(1, int(repeats))

        # constants
        self.n_features: int = 80
        self._half_idx_shift: int = self.n_features // 2  # 40 for 80-dim
        self.tau: float = (np.sqrt(5.0) - 1.0) / 2.0

        # Precompute Walsh-QR projection bank P in R^{80x80}
        self.P: np.ndarray = self._build_projection_bank(n=self.n_features)

    # ---------------------- helpers ----------------------
    @staticmethod
    def _frac(x):
        # Supports both scalars and ndarrays
        xa = np.asarray(x, dtype=float)
        res = xa - np.floor(xa)
        if np.isscalar(x) or res.shape == ():
            return float(res)
        return res

    def _rademacher(self, j: int, n: np.ndarray, N: int) -> np.ndarray:
        # Rademacher at dyadic frequency 2^{j}; sample midpoints to avoid zeros
        t = (n + 0.5) / float(N)
        v = np.sign(np.sin((2 ** (j + 1)) * np.pi * t))
        v[v == 0] = 1.0
        return v

    def _sequency_ordered_walsh(self, N: int) -> np.ndarray:
        n = np.arange(N, dtype=float)
        nbits = int(math.ceil(math.log2(max(2, N))))
        W = np.empty((N, N), dtype=float)
        for k in range(N):
            g = k ^ (k >> 1)  # Gray code index for sequency ordering
            row = np.ones(N, dtype=float)
            for j in range(nbits):
                if (g >> j) & 1:
                    row *= self._rademacher(j=j, n=n, N=N)
            W[k, :] = row
        return W

    def _build_projection_bank(self, n: int) -> np.ndarray:
        B = self._sequency_ordered_walsh(N=n)
        # Orthonormalize rows via QR on transpose
        Qm, _ = np.linalg.qr(B.T)
        P = Qm.T
        return P.astype(float, copy=False)

    def _coprime_distances(self, Q: int) -> List[int]:
        return [d for d in range(2, Q) if math.gcd(d, Q) == 1]

    def _distances_for_layer(self, ell: int, C: List[int]) -> List[int]:
        if not C:
            return [0, 0]
        m = len(C)
        i1 = int(math.floor(m * self._frac(self.tau * ell))) % m
        i2 = int(math.floor(m * self._frac(self.tau * (ell + 0.5)))) % m
        if C[i2] == C[i1]:
            i2 = (i2 + 1) % m
        return [C[i1], C[i2]]

    def _unique_anchor_set(self, Q: int, d: int) -> List[int]:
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
        j = np.arange(N, dtype=float)
        phase = self._frac(self.tau * (layer + j / float(N)))
        return np.where(phase < 0.5, 1.0, -1.0)

    # -------------------- feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the WQR‑2D‑TC feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return

        # Prepare centered input
        x = np.asarray(x, dtype=float).ravel()
        # Sanitize to avoid NaN/Inf propagating into downstream matrix ops
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if x.size < self.n_features:
            pad = np.zeros(self.n_features, dtype=float)
            pad[: x.size] = x
            x = pad
        elif x.size > self.n_features:
            x = x[: self.n_features]
        x_tilde = x - 0.5

        # Layers
        L_base = int(math.ceil(self.n_features / float(Q)))
        total_layers = L_base * self.repeats

        # Distances and phases
        C = self._coprime_distances(Q=Q)
        phi_ring = -2.0 * self.zeta_ring
        # Each chord uses half of zeta_chord
        phi_chord_half = -2.0 * (self.zeta_chord / 2.0)

        for rep in range(self.repeats):
            for ell in range(L_base):
                layer_id = rep * L_base + ell

                # Base indices for all qubits
                base_idx = np.mod(ell * Q + np.arange(Q), self.n_features)
                idx = base_idx.copy()
                assigned = np.zeros(Q, dtype=bool)

                # Two distances for this layer
                d1, d2 = self._distances_for_layer(ell=layer_id, C=C)

                # Edge-aware row assignment per distance
                for d in (d1, d2):
                    anchors = self._unique_anchor_set(Q=Q, d=d)
                    for a in anchors:
                        p = (a + d) % Q
                        if not assigned[p]:
                            idx[p] = (idx[a] + self._half_idx_shift) % self.n_features
                            assigned[p] = True

                # Chirp and layer scale
                chi = self._chirp_vector(layer=layer_id, N=self.n_features)
                rL = self._frac(self.tau * layer_id)
                s_ell = 1.0 + self.delta * (2.0 * rL - 1.0)

                # RZ angles
                thetas = []
                for q in range(Q):
                    row = self.P[idx[q], :] * chi
                    angle = 2.0 * np.pi * s_ell * float(np.dot(row, x_tilde))
                    thetas.append(angle)

                # Per-layer unitary (applied top-to-bottom): H -> RZ -> ring -> chord(d1) -> chord(d2) -> RX(pi/2)
                for q in range(Q):
                    qml.H(wires=q)
                for q in range(Q):
                    qml.RZ(phi=thetas[q], wires=q)

                # ZZ ring
                if Q >= 3:
                    for q in range(Q):
                        qml.IsingZZ(phi=phi_ring, wires=[q, (q + 1) % Q])
                elif Q == 2:
                    qml.IsingZZ(phi=phi_ring, wires=[0, 1])

                # Chord blocks for d1 and d2 (each at half angle)
                for d in (d1, d2):
                    if d > 0:
                        anchors = self._unique_anchor_set(Q=Q, d=d)
                        for a in anchors:
                            p = (a + d) % Q
                            qml.IsingZZ(phi=phi_chord_half, wires=[a, p])

                for q in range(Q):
                    qml.RX(phi=np.pi / 2.0, wires=q)
