import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, Dict
import math


class IDAXSCC5FeatureMap(BaseFeatureMap):
    """IDAX–SCC5 feature map (Q-agnostic, sparse chords with chirp safeguards).

    Structure per layer (axis-specific):
      U_ell = [⊗ RX(π/2)] · E_chord(ζ2; cadence) · E_ring(ζ1) · [⊗ G_axis(θ)] · H^{⊗Q}
    with axis alternating in blocks so that L_z = L_y = ceil(M/Q) (M = len(x)).

    Angles are linear in centered input x_c = x - 1/2, using canonical DCT/DST codebooks
    and a deterministic continuous chirp mask. The design is independent of n_qubits.

    Defaults target strong performance on a 10-qubit noiseless simulator.

    Args:
        n_qubits (int): number of qubits
        s_z (float, optional): base Z-encoding strength (EIDAX convention). Default 0.07.
        s_y (float, optional): base Y-encoding strength. Default 0.14.
        zeta1 (float, optional): ZZ ring coupling per layer. Default π/4.
        zeta2 (float, optional): sparse chord ZZ coupling (when scheduled by cadence). Default 0.08.
        cadence (int, optional): apply chord every `cadence` layers (ℓ % cadence == 0). Default 5.
        chirp_family (str, optional): 'cos' (default), 'pm1', or 'hadamard'.
        chord_mode (str, optional): 'single' (default) or 'two_split' (two chords each with ζ2/2).
    """

    # fixed design constants (not exposed as __init__ args)
    _DELTA_Z: float = 0.30  # per-layer dither amplitude for Z axis
    _DELTA_Y: float = 0.20  # per-layer dither amplitude for Y axis
    _TAU: float = (math.sqrt(5.0) - 1.0) / 2.0  # golden-ratio conjugate
    _TAU_ALPHA: float = (math.sqrt(5.0) - 1.0) / 2.0
    _TAU_BETA: float = (math.sqrt(2.0) - 1.0) / 2.0
    _MU_TARGET: float = 0.15  # mutual-coherence safeguard for V via Procrustes

    def __init__(
        self,
        n_qubits: int,
        s_z: float = 0.07,
        s_y: float = 0.14,
        zeta1: float = np.pi / 4.0,
        zeta2: float = 0.08,
        cadence: int = 5,
        chirp_family: str = "cos",
        chord_mode: str = "single",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.s_z: float = float(s_z)
        self.s_y: float = float(s_y)
        self.zeta1: float = float(zeta1)
        self.zeta2: float = float(zeta2)
        self.cadence: int = int(max(1, cadence))
        self.chirp_family: str = str(chirp_family)
        self.chord_mode: str = str(chord_mode)

        # caches keyed by input length M
        self._codebook_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._hadamard_cache: Dict[int, np.ndarray] = {}

    # -------------------- public API --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the IDAX–SCC5 feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).ravel()
        M: int = int(x.shape[0])
        if M <= 0:
            return
        Q: int = self.n_qubits
        x_c: np.ndarray = x - 0.5

        # canonical DCT/DST codebooks (orthonormal rows), with Procrustes safeguard for V
        W, V = self._get_codebooks(M=M)

        # layer counts: cover all M logical rows on each axis
        L_axis: int = int(np.ceil(M / max(1, Q)))
        L_z: int = L_axis
        L_y: int = L_axis
        total_layers: int = L_z + L_y

        # precompute chord distances (co-primes with Q, skipping ring d=1)
        d_list = self._coprime_distances(Q)

        for ell in range(total_layers):
            # chirp mask for this layer (length M)
            m = self._chirp_mask(M=M, ell=ell, family=self.chirp_family)

            # axis selection and per-layer strength dither
            if ell < L_z:
                axis = "z"
                dither = 1.0 + self._DELTA_Z * (2.0 * self._frac(ell * self._TAU) - 1.0)
                strength = (2.0 * np.pi * self.s_z) * dither
            else:
                axis = "y"
                ell_y = ell - L_z
                dither = 1.0 + self._DELTA_Y * (2.0 * self._frac((ell_y + 1) * self._TAU) - 1.0)
                strength = (np.pi * self.s_y) * dither

            # layer pre-rotations
            for q in range(Q):
                qml.H(wires=q)

            # single-qubit data encoders for this layer
            for q in range(Q):
                # logical row mapping (use first M rows once before wrap; idle if beyond M)
                if axis == "z":
                    row_sel = ell * Q + q  # Z block
                    if row_sel < M:
                        dot = float(np.dot(W[row_sel] * m, x_c))
                        qml.RZ(phi=strength * dot, wires=q)
                    # else idle
                else:
                    row_sel = (ell - L_z) * Q + q  # Y block
                    if row_sel < M:
                        dot = float(np.dot(V[row_sel] * m, x_c))
                        qml.RY(phi=strength * dot, wires=q)
                    # else idle

            # intrinsic entangling: ZZ ring with φ = 2·ζ1 (since IsingZZ implements exp(-i φ/2 Z⊗Z))
            self._ring_zz(phi=2.0 * self.zeta1)

            # sparse chords at cadence
            if (len(d_list) > 0) and (self.zeta2 > 0.0) and (ell % self.cadence == 0):
                if self.chord_mode == "two_split" and len(d_list) >= 2:
                    d_a = self._distance_for_layer(ell=ell, d_list=d_list)
                    d_b = self._distance_for_layer(ell=ell + len(d_list) // 2, d_list=d_list)
                    self._zz_chord(distance=d_a, phi=2.0 * (self.zeta2 * 0.5))
                    self._zz_chord(distance=d_b, phi=2.0 * (self.zeta2 * 0.5))
                else:
                    d = self._distance_for_layer(ell=ell, d_list=d_list)
                    self._zz_chord(distance=d, phi=2.0 * self.zeta2)

            # frame rotation
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)

    # -------------------- helpers --------------------
    def _ring_zz(self, phi: float) -> None:
        """Apply ZZ ring entangling layer with IsingZZ(phi) on a ring."""
        Q = self.n_qubits
        if Q <= 1:
            return
        for i in range(Q):
            j = (i + 1) % Q
            qml.IsingZZ(phi=phi, wires=[i, j])

    def _zz_chord(self, distance: int, phi: float) -> None:
        """Apply a ZZ chord layer coupling i to (i+distance) mod Q, once per undirected pair."""
        Q = self.n_qubits
        if Q <= 1:
            return
        seen = set()
        for i in range(Q):
            j = (i + distance) % Q
            a, b = (i, j) if i <= j else (j, i)
            if a == b:
                continue
            key = (a, b)
            if key in seen:
                continue
            seen.add(key)
            qml.IsingZZ(phi=phi, wires=[a, b])

    @staticmethod
    def _frac(x: float) -> float:
        return float(x - math.floor(x))

    def _chirp_mask(self, M: int, ell: int, family: str = "cos") -> np.ndarray:
        """Deterministic chirp mask m^(ell) ∈ R^M.
        - 'cos': continuous mask cos(2π(α_ell k + β_ell k^2/M))
        - 'pm1': sign of the above (±1)
        - 'hadamard': Hadamard row (Sylvester) truncated to M
        """
        if family == "hadamard":
            H = self._hadamard_matrix_at_least(M)
            row = 1 + (ell % (H.shape[0] - 1))  # skip DC row 0
            return H[row, :M].astype(float)

        alpha = self._frac((ell + 1) * self._TAU_ALPHA)
        beta = self._frac((ell + 1) * self._TAU_BETA)
        k = np.arange(M, dtype=float)
        phase = 2.0 * np.pi * (alpha * k + beta * (k * k) / float(M))
        c = np.cos(phase)
        if family == "pm1":
            s = np.sign(c)
            s[s == 0.0] = 1.0
            return s.astype(float)
        # default 'cos'
        return c.astype(float)

    def _hadamard_matrix_at_least(self, M: int) -> np.ndarray:
        if M in self._hadamard_cache:
            return self._hadamard_cache[M]
        L = 1
        while L < M:
            L <<= 1
        H = np.array([[1]], dtype=int)
        size = 1
        while size < L:
            H = np.block([[H, H], [H, -H]])
            size <<= 1
        self._hadamard_cache[M] = H
        return H

    def _get_codebooks(self, M: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (W,V) ∈ R^{M×M}: orthonormal DCT-II rows (W) and DST-II rows (V),
        with optional Procrustes rotation of V if mutual coherence exceeds target.
        """
        if M in self._codebook_cache:
            return self._codebook_cache[M]

        W = self._dct2_orthonormal(M)
        V = self._dst2_orthonormal(M)

        # mutual coherence safeguard
        mu = float(np.max(np.abs(W @ V.T)))
        if mu > self._MU_TARGET:
            U, _, Vt = np.linalg.svd(W.T @ V, full_matrices=True)
            R = Vt.T @ U.T  # orthogonal
            V = V @ R

        self._codebook_cache[M] = (W, V)
        return W, V

    @staticmethod
    def _dct2_orthonormal(N: int) -> np.ndarray:
        """Orthonormal DCT-II matrix of size N×N with rows as codewords."""
        n = np.arange(N, dtype=float)
        k = n[:, None]
        C = np.cos(np.pi * (n + 0.5)[None, :] * (k) / float(N))
        C *= math.sqrt(2.0 / N)
        C[0, :] *= 1.0 / math.sqrt(2.0)
        return C

    @staticmethod
    def _dst2_orthonormal(N: int) -> np.ndarray:
        """Orthonormal DST-II matrix of size N×N with rows as codewords."""
        n = np.arange(N, dtype=float)
        k = n[:, None]
        S = np.sin(np.pi * (n + 0.5)[None, :] * (k + 1.0) / float(N))
        S *= math.sqrt(2.0 / N)
        return S

    @staticmethod
    def _coprime_distances(Q: int) -> np.ndarray:
        if Q <= 2:
            return np.array([], dtype=int)
        ds = []
        for d in range(2, Q):  # skip d=1 (ring already present)
            if math.gcd(d, Q) == 1:
                ds.append(d)
        return np.array(ds, dtype=int)

    def _distance_for_layer(self, ell: int, d_list: np.ndarray) -> int:
        if d_list.size == 0:
            return 1
        # simple incommensurate indexing for good coverage
        idx = int((ell * 3 + 1) % d_list.size)
        return int(d_list[idx])
