import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple


class WQRZMBLEGALLCFeatureMap(BaseFeatureMap):
    """Walsh-QR RZ with Zero-Mean, Legendre ±1 Masks, and Chord Every Layer (WQR-ZMB-LEG-ALLC).

    Device-agnostic, qubit-count-independent feature map implementing the idea:
      - Orthonormal Walsh-like QR bank P (80x80)
      - Centered inputs x_tilde = x - 0.5
      - RZ encoding with golden-angle dithering and per-qubit staggering
      - Affine row-index scrambling across 80 features
      - Legendre ±1 masks (prime P=83) with golden-angle shifts per layer
      - ZZ ring and translational ZZ chord every layer
      - Per-layer zero-mean phase balancing

    Args:
        n_qubits (int): number of qubits
        delta (float, optional): layer-scale dithering depth. Defaults to 0.35.
        epsilon (float, optional): per-qubit staggering strength. Defaults to 0.08.
        ring_strength (float, optional): ZZ ring coupling (phi for IsingZZ). Defaults to np.pi/4.
        chord_strength (float, optional): ZZ chord coupling (phi for IsingZZ). Defaults to np.pi/6.
    """

    # Fixed constants
    N_DIM: int = 80
    S0: float = 1.0
    TAU: float = (np.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate
    LEG_PRIME: int = 83  # for Legendre mask

    def __init__(
        self,
        n_qubits: int,
        delta: float = 0.35,
        epsilon: float = 0.08,
        ring_strength: float = float(np.pi / 4.0),
        chord_strength: float = float(np.pi / 6.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.ring_strength: float = float(ring_strength)
        self.chord_strength: float = float(chord_strength)

        # Precompute deterministic structures
        self._P: np.ndarray = self._make_walsh_qr(self.N_DIM)  # (80, 80) orthonormal rows
        self._U80: List[int] = [a for a in range(1, self.N_DIM) if math.gcd(a, self.N_DIM) == 1]
        self._C: List[int] = [d for d in range(2, self.n_qubits) if math.gcd(d, self.n_qubits) == 1]
        self._legendre_base: np.ndarray = self._make_legendre_base(self.LEG_PRIME)  # (83,)

    # ------------------- helpers -------------------
    @staticmethod
    def _fract(v: float) -> float:
        return float(v - math.floor(v))

    @classmethod
    def _make_walsh_qr(cls, n: int) -> np.ndarray:
        """Construct orthonormal bank P using Walsh-like square waves followed by QR.
        Rows are sequency-like ordered; small jitter ensures full rank prior to QR.
        Returns P with orthonormal rows (n x n).
        """
        t = (np.arange(n, dtype=float) + 0.5) / float(n)
        M = np.empty((n, n), dtype=float)
        # DC row
        M[0, :] = 1.0
        rng = np.random.default_rng(seed=12345)
        jitter_scale = 1e-3
        for k in range(1, n):
            m = (k + 1) // 2
            if k % 2 == 1:
                wave = np.sin(2.0 * np.pi * m * t)
            else:
                wave = np.cos(2.0 * np.pi * m * t)
            sq = np.sign(wave)
            sq[sq == 0.0] = 1.0
            # Add tiny deterministic jitter to avoid rank deficiency
            sq = sq + jitter_scale * wave + jitter_scale * rng.standard_normal(n)
            M[k, :] = sq
        # QR on transpose yields orthonormal rows in Q^T
        Q, _ = np.linalg.qr(M.T)
        P = Q.T
        return P.astype(float, copy=False)

    @classmethod
    def _make_legendre_base(cls, prime: int) -> np.ndarray:
        """Build Legendre symbol table m[k] for k in 0..prime-1 with m[0]=+1 by convention."""
        m = np.empty(prime, dtype=float)
        m[0] = 1.0
        # Euler's criterion: (k|p) = k^((p-1)/2) mod p in {1, p-1}; map p-1 -> -1
        half = (prime - 1) // 2
        for k in range(1, prime):
            val = pow(k, half, prime)
            m[k] = 1.0 if val == 1 else -1.0
        return m

    def _legendre_mask(self, ell: int) -> np.ndarray:
        """Return length-80 ±1 mask chi_ell using prime 83 and golden-angle shift."""
        frac = self._fract(self.TAU * float(ell))
        s = int(math.floor(self.LEG_PRIME * frac))
        idx = (np.arange(self.N_DIM, dtype=int) + s) % self.LEG_PRIME
        return self._legendre_base[idx]

    def _affine_index_params(self, ell: int) -> Tuple[int, int]:
        frac = self._fract(self.TAU * float(ell))
        a_idx = int(math.floor(len(self._U80) * frac))
        a_ell = self._U80[a_idx]
        b_ell = int(math.floor(self.N_DIM * frac))
        return a_ell, b_ell

    def _compute_indices(self, ell: int) -> np.ndarray:
        a_ell, b_ell = self._affine_index_params(ell)
        q = np.arange(self.n_qubits, dtype=int)
        idx = (ell * self.n_qubits + a_ell * q + b_ell) % self.N_DIM
        return idx.astype(int, copy=False)

    def _layer_scale(self, ell: int) -> float:
        return self.S0 * (1.0 + self.delta * (2.0 * self._fract(self.TAU * float(ell)) - 1.0))

    def _qubit_stagger(self, ell: int, q: int) -> float:
        return self.epsilon * (2.0 * self._fract(self.TAU * (float(ell) + float(q) / float(self.n_qubits))) - 1.0)

    def _chord_distance(self, ell: int) -> int:
        if not self._C:
            return -1
        frac = self._fract(self.TAU * float(ell))
        c_idx = int(math.floor(len(self._C) * frac))
        return self._C[c_idx]

    def _unique_pairs(self, d: int) -> List[Tuple[int, int]]:
        if d <= 0:
            return []
        pairs: List[Tuple[int, int]] = []
        for q in range(self.n_qubits):
            p = (q + d) % self.n_qubits
            if q < p:
                pairs.append((q, p))
        return pairs

    # ------------------- feature map -------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the WQR-ZMB-LEG-ALLC feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        assert x.shape[0] == self.N_DIM, "Input x must have shape (80,)"
        x_tilde = x.astype(float, copy=False) - 0.5  # explicit centering

        Q = self.n_qubits
        L = int(math.ceil(self.N_DIM / float(Q)))

        for ell in range(L):
            # Right-to-left: start with Hadamards
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Build masked rows and per-qubit scales
            chi = self._legendre_mask(ell=ell)  # (80,)
            idx = self._compute_indices(ell)    # (Q,)
            r = self._P[idx, :] * chi[np.newaxis, :]  # (Q, 80)

            s_layer = self._layer_scale(ell)
            s_qubit = np.array([s_layer * (1.0 + self._qubit_stagger(ell, q)) for q in range(Q)], dtype=float)

            # Phases and zero-mean balancing
            proj = r @ x_tilde  # (Q,)
            theta = 2.0 * np.pi * s_qubit * proj
            theta = theta - float(np.mean(theta))

            # Apply RZ encodings
            for q in range(Q):
                qml.RZ(phi=float(theta[q]), wires=q)

            # ZZ ring
            if Q >= 2:
                for q in range(Q):
                    qml.IsingZZ(phi=self.ring_strength, wires=[q, (q + 1) % Q])

            # ZZ chord every layer
            if Q >= 3 and self._C:
                d = self._chord_distance(ell)
                pairs = self._unique_pairs(d)
                for (qa, qb) in pairs:
                    qml.IsingZZ(phi=self.chord_strength, wires=[qa, qb])

            # Final RX(pi/2)
            for q in range(Q):
                qml.RX(phi=float(np.pi / 2.0), wires=q)

        # No measurements here.
