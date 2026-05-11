import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Tuple


class TILTIsoMixFeatureMap(BaseFeatureMap):
    """TILT-IsoMix v1.2 — Exact Norms, Coprime Coverage & Scrambled-Sobol Dithering.

    Deterministic, non-trainable feature map implementing:
      - Orthonormal preprocessing (DCT-II) with optional per-dimension RMS normalization.
      - Coprime-step coverage mapping to balance feature usage across slots.
      - Scrambled Sobol-like (1D base-2 Owen-style digital shift) dithering for axis scalings.
      - Graph-aware entanglers with global Y-tilt and per-graph theta scheduling.

    Args:
        n_qubits (int): number of qubits
        depth (Optional[int]): number of re-upload layers L. If None, uses ceil(80/(3*n_qubits)). Defaults to None.
        lambda_coeff (float): data-encoding scale for all axes (multiplies pi). Defaults to 0.3.
        step (int): coprime step w.r.t. 80 for coverage mapping. Defaults to 79.
        phi (float): global tilt angle per layer (constant across layers). Defaults to np.pi/16.
        ring_theta (float): ZZ phase strength on ring layers. Defaults to np.pi/32.
        expander_theta (float): ZZ phase strength on expander layers. Defaults to np.pi/48.
        rms (Optional[np.ndarray]): optional length-80 RMS vector for standardization. If None, uses ones.
    """

    # Fixed design constants
    N_FEAT: int = 80

    # Seeds for scrambled base-2 (van der Corput with digital XOR shift)
    SEED_Z: int = 0xA5A5A5A5
    SEED_X: int = 0x3C6EF372
    SEED_Y: int = 0x9E3779B9

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        lambda_coeff: float = 0.3,
        step: int = 79,
        phi: float = np.pi / 16,
        ring_theta: float = np.pi / 32,
        expander_theta: float = np.pi / 48,
        rms: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Depth default: minimal to guarantee single-run coverage
        self.depth: int = int(depth) if depth is not None else int(np.ceil(self.N_FEAT / (3.0 * max(1, n_qubits))))
        self.lambda_coeff: float = float(lambda_coeff)
        # Ensure step is coprime with 80
        self.step: int = int(step)
        if np.gcd(self.step, self.N_FEAT) != 1:
            # deterministic fallback to 79
            self.step = 79
        self.phi: float = float(phi)
        self.ring_theta: float = float(ring_theta)
        self.expander_theta: float = float(expander_theta)

        # Precompute orthonormal DCT-II matrix Q (80x80)
        self._Q: np.ndarray = self._orthonormal_dct2(self.N_FEAT)

        # Per-dimension RMS inverse (standardization); default to ones
        if rms is None:
            self._inv_rms: np.ndarray = np.ones(self.N_FEAT, dtype=float)
        else:
            rms_vec = np.asarray(rms, dtype=float).ravel()
            if rms_vec.size != self.N_FEAT:
                # deterministic padding/cropping to length 80
                if rms_vec.size < self.N_FEAT:
                    rms_vec = np.pad(rms_vec, (0, self.N_FEAT - rms_vec.size), constant_values=1.0)
                else:
                    rms_vec = rms_vec[: self.N_FEAT]
            rms_vec = np.where(rms_vec <= 0.0, 1.0, rms_vec)
            self._inv_rms = 1.0 / rms_vec

    # -------------------- helpers --------------------
    @staticmethod
    def _orthonormal_dct2(N: int) -> np.ndarray:
        Q = np.zeros((N, N), dtype=float)
        factor0 = 1.0 / np.sqrt(N)
        factor = np.sqrt(2.0 / N)
        n = np.arange(N, dtype=float)
        for k in range(N):
            alpha = factor0 if k == 0 else factor
            Q[k, :] = alpha * np.cos(np.pi / N * (n + 0.5) * k)
        return Q

    @staticmethod
    def _van_der_corput_base2(i: int) -> float:
        # radical inverse in base 2
        v = 0.0
        f = 0.5
        while i > 0:
            v += (i & 1) * f
            i >>= 1
            f *= 0.5
        return v

    def _scrambled_sobol1d(self, ell: int, seed: int) -> float:
        # Owen-style digital shift via XOR of the index (deterministic scramble)
        # Use 1-based layer index to avoid zero
        idx = (ell + 1) & 0xFFFFFFFF
        scr = (idx ^ (seed & 0xFFFFFFFF)) & 0xFFFFFFFF
        return self._van_der_corput_base2(scr)

    def _axis_multipliers(self, ell: int) -> Tuple[float, float, float]:
        # c_A(ell) = lambda*pi*h_A(ell), with h_A in (0,1)
        hZ = self._scrambled_sobol1d(ell, self.SEED_Z)
        hX = self._scrambled_sobol1d(ell, self.SEED_X)
        hY = self._scrambled_sobol1d(ell, self.SEED_Y)
        s = self.lambda_coeff * np.pi
        return s * hZ, s * hX, s * hY

    @staticmethod
    def _ring_edges(n: int) -> List[Tuple[int, int]]:
        return [(i, (i + 1) % n) for i in range(n)] if n > 1 else []

    @staticmethod
    def _expander_edges(n: int) -> List[Tuple[int, int]]:
        # degree ~3 using skip-2 ring plus one matching (or near-matching if odd)
        if n <= 2:
            return []
        edges = set()
        # skip-2
        for i in range(n):
            j = (i + 2) % n
            a, b = (i, j) if i < j else (j, i)
            edges.add((a, b))
        # matching / near-matching
        d = n // 2
        if n % 2 == 0:
            for i in range(d):
                a, b = i, i + d
                edges.add((a, b))
        else:
            # add edges for every second node to keep degree <= 3
            for i in range(0, n, 2):
                j = (i + d) % n
                a, b = (i, j) if i < j else (j, i)
                edges.add((a, b))
        return list(edges)

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the TILT-IsoMix v1.2 feature map circuit.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare 80-D feature vector
        x = np.asarray(x, dtype=float).ravel()
        if x.size < self.N_FEAT:
            x = np.pad(x, (0, self.N_FEAT - x.size), mode="constant", constant_values=0.0)
        elif x.size > self.N_FEAT:
            x = x[: self.N_FEAT]

        # Orthonormal preprocessing and optional standardization
        y = self._Q @ x
        y = y * self._inv_rms

        n = self.n_qubits
        L = self.depth
        step = self.step % self.N_FEAT

        for ell in range(L):
            cZ, cX, cY = self._axis_multipliers(ell)

            # 3 rotation slots per qubit, coprime-step coverage
            for q in range(n):
                base = ell * 3 * n + 3 * q
                idxZ = (base + 0) * step % self.N_FEAT
                idxX = (base + 1) * step % self.N_FEAT
                idxY = (base + 2) * step % self.N_FEAT

                qml.RZ(phi=cZ * y[idxZ], wires=q)
                qml.RX(phi=cX * y[idxX], wires=q)
                qml.RY(phi=cY * y[idxY], wires=q)

            # Graph-aware entangler with global Y-tilt (commuting within layer)
            phi = self.phi
            theta = self.ring_theta if (ell % 2 == 1) else self.expander_theta
            edges = self._ring_edges(n) if (ell % 2 == 1) else self._expander_edges(n)

            # Pre-tilt all qubits
            if n > 0:
                for q in range(n):
                    qml.RY(phi=2.0 * phi, wires=q)

            angle = 2.0 * theta  # MultiRZ convention
            for i, j in edges:
                qml.MultiRZ(theta=angle, wires=[i, j])

            # Undo tilt
            if n > 0:
                for q in range(n):
                    qml.RY(phi=-2.0 * phi, wires=q)
