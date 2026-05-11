import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple


class WQRZMBRHMICLFeatureMap(BaseFeatureMap):
    """Walsh-QR RZ with Zero-Mean + Row-Space Hadamard Mixing on Chorded Layers (WQR-ZMB-RHM-ICL).

    Device-agnostic, qubit-count-independent feature map.
    - Deterministic orthonormal bank P via Walsh-like QR (80x80)
    - Time-multiplexed indexing with golden-ratio-based affine scrambling
    - Zero-mean balancing per layer
    - Interleaved chord layers: chord entanglers only on even layers
    - Row-space Hadamard mixing on chorded layers

    Args:
        n_qubits (int): number of qubits
        delta (float, optional): layer-wise dithering depth. Defaults to 0.35.
        epsilon (float, optional): per-qubit staggering strength. Defaults to 0.08.
        ring_strength (float, optional): ZZ ring coupling strength (phi for IsingZZ). Defaults to np.pi/4.
        chord_strength (float, optional): ZZ chord coupling strength (phi for IsingZZ). Defaults to np.pi/6.

    Notes:
        - Input x must be shape (80,) with values in [0, 1].
        - No measurements are performed in this feature map.
    """

    # Fixed constants (not exposed as __init__ params)
    N_DIM: int = 80
    S0: float = 1.0
    TAU: float = (np.sqrt(5.0) - 1.0) / 2.0  # golden ratio conj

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
        # chord distances: co-prime with Q, exclude 0,1, and self-loop
        self._C: List[int] = [d for d in range(2, self.n_qubits) if math.gcd(d, self.n_qubits) == 1]

    # ------------------- helpers -------------------
    @staticmethod
    def _fract(v: float) -> float:
        return float(v - math.floor(v))

    @classmethod
    def _chirp_mask(cls, ell: int, n: int) -> np.ndarray:
        """Deterministic ±1 chirp mask chi_ell of length n.
        Uses a cosine quadratic phase with golden-ratio modulation.
        """
        j = np.arange(n, dtype=float)
        # Quadratic chirp with tau-modulated frequency; avoid zeros by >= 0 rule
        val = np.cos(2.0 * np.pi * cls.TAU * (ell + 1.0) * (j + 0.5) * (j + 1.5) / float(n))
        mask = np.where(val >= 0.0, 1.0, -1.0)
        # Light layer-dependent flip to diversify
        if (ell % 4) in (2, 3):
            mask = -mask
        return mask

    @classmethod
    def _make_walsh_qr(cls, n: int) -> np.ndarray:
        """Construct an orthonormal 80x80 bank using Walsh-like square waves followed by QR.
        Rows are sequency-like ordered (increasing sign changes), then orthonormalized.
        Returns a matrix P with orthonormal rows.
        """
        # Base grid
        t = (np.arange(n, dtype=float) + 0.5) / float(n)
        M = np.empty((n, n), dtype=float)
        # DC row
        M[0, :] = 1.0
        # Square-wave family with increasing sequency
        for k in range(1, n):
            m = (k + 1) // 2
            if k % 2 == 1:
                wave = np.sin(2.0 * np.pi * m * t)
            else:
                wave = np.cos(2.0 * np.pi * m * t)
            sq = np.sign(wave)
            sq[sq == 0.0] = 1.0
            M[k, :] = sq
        # Center and scale columns to avoid QR degeneracy
        M = M - M.mean(axis=1, keepdims=True)
        # QR on transpose gives orthonormal rows in Q^T
        Q, _ = np.linalg.qr(M.T)
        P = Q.T  # rows orthonormal
        return P.astype(float, copy=False)

    def _affine_index_params(self, ell: int) -> Tuple[int, int]:
        """Return a_ell, b_ell for affine row indexing."""
        frac = self._fract(self.TAU * float(ell))
        a_idx = int(math.floor(len(self._U80) * frac))
        b_ell = int(math.floor(self.N_DIM * frac))
        a_ell = self._U80[a_idx]
        return a_ell, b_ell

    def _layer_scale(self, ell: int) -> float:
        return self.S0 * (1.0 + self.delta * (2.0 * self._fract(self.TAU * float(ell)) - 1.0))

    def _qubit_stagger(self, ell: int, q: int) -> float:
        return self.epsilon * (2.0 * self._fract(self.TAU * (float(ell) + float(q) / float(self.n_qubits))) - 1.0)

    def _compute_indices(self, ell: int) -> np.ndarray:
        """Compute row indices i(q, ell) for all qubits q."""
        a_ell, b_ell = self._affine_index_params(ell)
        q = np.arange(self.n_qubits, dtype=int)
        idx = (ell * self.n_qubits + a_ell * q + b_ell) % self.N_DIM
        return idx.astype(int, copy=False)

    def _even_layer_chord_distance(self, ell: int) -> int:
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
        """Create quantum circuit of the WQR-ZMB-RHM-ICL feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Input pre-processing
        assert x.shape[0] == self.N_DIM, "Input x must have shape (80,)"
        x_tilde = x.astype(float, copy=False) - 0.5  # explicit centering

        Q = self.n_qubits
        L = int(math.ceil(self.N_DIM / float(Q)))

        # Layers
        for ell in range(L):
            # Hadamard layer first (right-most in unitary definition)
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Build base rows and phases
            idx = self._compute_indices(ell)  # (Q,)
            chi = self._chirp_mask(ell=ell, n=self.N_DIM)  # (80,)
            # r_q^(ell) rows (Q, 80)
            r = self._P[idx, :] * chi[np.newaxis, :]

            # Per-qubit scaling s_{ell,q}
            s_layer = self._layer_scale(ell)
            s_qubit = np.array([s_layer * (1.0 + self._qubit_stagger(ell, q)) for q in range(Q)], dtype=float)

            # Base phases and zero-mean
            proj = r @ x_tilde  # (Q,)
            theta0 = 2.0 * np.pi * s_qubit * proj  # (Q,)
            mu = float(np.mean(theta0))
            theta_bar = theta0 - mu

            # Even-layer Row-space Hadamard mixing and chord scheduling
            is_even = (ell % 2 == 0)
            if is_even and Q >= 2:
                d = self._even_layer_chord_distance(ell)
                pairs = self._unique_pairs(d)
                theta = np.array(theta_bar, copy=True)
                if pairs:
                    # RHM on pairs
                    for (qa, qb) in pairs:
                        r_minus = (r[qa, :] - r[qb, :]) / np.sqrt(2.0)
                        dot = float(r_minus @ x_tilde)
                        theta[qa] = 2.0 * np.pi * s_qubit[qa] * dot
                        theta[qb] = -2.0 * np.pi * s_qubit[qb] * dot
                    # Post-RHM zero-mean balancing
                    theta = theta - float(np.mean(theta))
                else:
                    # If no valid chords, fall back to zero-mean base
                    theta = theta_bar
            else:
                theta = theta_bar

            # Apply per-qubit RZ encodings
            for q in range(Q):
                qml.RZ(phi=float(theta[q]), wires=q)

            # Ring entanglers
            if Q >= 2:
                for q in range(Q):
                    qml.IsingZZ(phi=self.ring_strength, wires=[q, (q + 1) % Q])

            # Even-layer chord entanglers
            if is_even and Q >= 3 and self._C:
                d = self._even_layer_chord_distance(ell)
                pairs = self._unique_pairs(d)
                for (qa, qb) in pairs:
                    qml.IsingZZ(phi=self.chord_strength, wires=[qa, qb])

            # Final RX(pi/2) layer
            for q in range(Q):
                qml.RX(phi=float(np.pi / 2.0), wires=q)

        # No measurements here; BaseFeatureMap handles execution context.
