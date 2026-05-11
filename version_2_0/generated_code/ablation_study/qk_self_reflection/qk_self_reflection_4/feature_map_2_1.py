import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import Dict, List


class CWHIPDCTFeatureMap(BaseFeatureMap):
    """C-WHIP-DCT (2-Axis, Ring+Skip) — Final Refined feature map.

    Deterministic, non-trainable feature map with DCT-II projection, chirped
    per-layer feature sign patterns, two-axis linear encodings (Z then Y), and
    ring + optional skip ZZ entanglers with mild depth-dependent decay.

    Args:
        n_qubits (int): number of qubits (Q)
        c0 (float, optional): base encoding scale. Defaults to 0.10.
        alpha (float, optional): rational decay for rotation scales. Defaults to 0.06.
        beta (float, optional): rational decay for entangler strengths. Defaults to 0.03.
        gamma_ring0 (float, optional): base ring ZZ strength. Defaults to np.pi/4.
        gamma_skip0 (float, optional): base skip ZZ strength. Defaults to np.pi/8.
        use_skip (bool, optional): whether to include skip entanglers. Defaults to True.
        s_z (int, optional): DCT row stride for Z-axis. Defaults to 37.
        s_y (int, optional): DCT row stride for Y-axis. Defaults to 53.
        q_chirp (int, optional): coprime multiplier for chirp shift. Defaults to 7.
        gamma_phase (float, optional): tiny per-qubit symmetry-breaking scale. Defaults to 0.002.
    """

    def __init__(
        self,
        n_qubits: int,
        c0: float = 0.10,
        alpha: float = 0.06,
        beta: float = 0.03,
        gamma_ring0: float = np.pi / 4,
        gamma_skip0: float = np.pi / 8,
        use_skip: bool = True,
        s_z: int = 37,
        s_y: int = 53,
        q_chirp: int = 7,
        gamma_phase: float = 0.002,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.c0: float = float(c0)
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.gamma_ring0: float = float(gamma_ring0)
        self.gamma_skip0: float = float(gamma_skip0)
        self.use_skip: bool = bool(use_skip)
        self.s_z: int = int(s_z)
        self.s_y: int = int(s_y)
        self.q_chirp: int = int(q_chirp)
        self.gamma_phase: float = float(gamma_phase)

        # constants
        self.N: int = 80  # input dimension post-PCA
        self._two_pi: float = 2.0 * np.pi
        self._inv_sqrt2: float = 1.0 / np.sqrt(2.0)

        # ensure coprimality where required; fallback to recommended defaults
        if gcd(self.s_z, self.N) != 1:
            self.s_z = 37
        if gcd(self.s_y, self.N) != 1:
            self.s_y = 53
        if gcd(self.q_chirp, self.N) != 1:
            # prefer 7, else 11 (both coprime with 80)
            self.q_chirp = 7 if gcd(7, self.N) == 1 else 11

        # DCT-II orthonormal matrix (80x80)
        self.C: np.ndarray = self._dct2_orthonormal(self.N)

        # chirp block cycle
        self.chirp_cycle: List[int] = [40, 20, 16, 10, 8, 5, 4, 2]
        # precompute balanced base chirp patterns for each t
        self._chirp_bases: Dict[int, np.ndarray] = {
            t: self._build_balanced_block_pattern(t) for t in self.chirp_cycle
        }

        # per-qubit tiny symmetry-breaking offsets phi_q = 2π * gamma_phase * (q mod 19)
        self._phi_offsets: np.ndarray = self._build_phi_offsets(self.n_qubits)

    def _build_phi_offsets(self, Q: int) -> np.ndarray:
        h = np.arange(Q, dtype=int) % 19
        return self._two_pi * self.gamma_phase * h.astype(float)

    def _dct2_orthonormal(self, N: int) -> np.ndarray:
        C = np.empty((N, N), dtype=float)
        n = np.arange(N, dtype=float)
        C[0, :] = 1.0 / np.sqrt(N)
        factor = np.sqrt(2.0 / N)
        for k in range(1, N):
            C[k, :] = factor * np.cos(np.pi * (n + 0.5) * (k / N))
        return C

    def _build_balanced_block_pattern(self, t: int) -> np.ndarray:
        # Construct length-N vector with alternating blocks of size up to t,
        # ensuring exactly N/2 entries of +1 and N/2 entries of -1.
        N = self.N
        target = N // 2
        pattern: List[int] = []
        sign = 1  # start with +1
        count_pos = 0
        count_neg = 0
        while len(pattern) < N:
            remaining = N - len(pattern)
            if sign > 0:
                block_cap = target - count_pos
            else:
                block_cap = target - count_neg
            if block_cap <= 0:
                # switch sign if this sign is already filled
                sign *= -1
                continue
            block_len = min(t, block_cap, remaining)
            pattern.extend([sign] * block_len)
            if sign > 0:
                count_pos += block_len
            else:
                count_neg += block_len
            sign *= -1
        return np.asarray(pattern, dtype=float)

    def _chirp_vector(self, layer: int) -> np.ndarray:
        # layer is 1-based
        t = self.chirp_cycle[(layer - 1) % len(self.chirp_cycle)]
        base = self._chirp_bases[t]
        r = ((layer - 1) * self.q_chirp) % self.N
        return np.roll(base, r)

    def _rotation_scales(self, layer: int) -> (float, float):
        kappa = 1.0 / (1.0 + self.alpha * (layer - 1))
        c_z = self.c0 * kappa
        c_y = (self.c0 * self._inv_sqrt2) * kappa
        return c_z, c_y

    def _entangler_scales(self, layer: int) -> (float, float):
        kappa_ent = 1.0 / (1.0 + self.beta * (layer - 1))
        return self.gamma_ring0 * kappa_ent, self.gamma_skip0 * kappa_ent

    def _entangler_pairs(self, Q: int) -> (List[tuple], List[tuple]):
        # ring pairs
        ring_pairs: List[tuple] = []
        if Q >= 2:
            for i in range(Q):
                j = (i + 1) % Q
                if i < j or Q == 2:
                    ring_pairs.append((i, j))
        # skip (chord) pairs
        skip_pairs: List[tuple] = []
        if self.use_skip and Q >= 3:
            s = Q // 2
            seen = set()
            for i in range(Q):
                j = (i + s) % Q
                a, b = (i, j) if i < j else (j, i)
                if (a, b) not in seen:
                    seen.add((a, b))
                    # avoid duplicates with ring when Q=2; for Q>=3 they differ
                    if (a, b) not in ring_pairs:
                        skip_pairs.append((a, b))
        return ring_pairs, skip_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare input vector (length 80), center to x_tilde in [-0.5, 0.5]
        xv = np.asarray(x, dtype=float).reshape(-1)
        if xv.size < self.N:
            xv = np.pad(xv, (0, self.N - xv.size))
        elif xv.size > self.N:
            xv = xv[: self.N]
        x_tilde = xv - 0.5

        Q = self.n_qubits
        # recompute phi offsets in case n_qubits changed from construction context
        if self._phi_offsets.size != Q:
            self._phi_offsets = self._build_phi_offsets(Q)

        L = int(np.ceil(self.N / max(1, Q)))

        # Precompute entangler pairs once (static across layers)
        ring_pairs, skip_pairs = self._entangler_pairs(Q)

        for layer in range(1, L + 1):
            d = self._chirp_vector(layer)  # length-80 ±1 vector with circshift
            c_z, c_y = self._rotation_scales(layer)

            # apply per-qubit two-axis encodings: RZ then RY
            for q in range(Q):
                base_idx = ((layer - 1) * Q + q) % self.N
                idx_z = (base_idx + self.s_z) % self.N
                idx_y = (base_idx + self.s_y) % self.N

                # chirped DCT rows: row of C, columns multiplied by d (C D)
                pz = self.C[idx_z, :] * d
                py = self.C[idx_y, :] * d

                theta_z = self._two_pi * c_z * float(np.dot(pz, x_tilde)) + float(self._phi_offsets[q])
                theta_y = self._two_pi * c_y * float(np.dot(py, x_tilde))

                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # entanglers with mild rational decay
            g_ring, g_skip = self._entangler_scales(layer)
            for (i, j) in ring_pairs:
                qml.IsingZZ(phi=g_ring, wires=[i, j])
            if self.use_skip and len(skip_pairs) > 0:
                for (i, j) in skip_pairs:
                    qml.IsingZZ(phi=g_skip, wires=[i, j])
