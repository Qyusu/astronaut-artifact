import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional


class DSWHIPRSv3FeatureMap(BaseFeatureMap):
    """DS‑WHIP‑RSv3: Robust 128‑Embed Conditioned WHIP with Implementable Reconditioning.

    Deterministic, Q‑robust single‑axis WHIP feature map with:
      - 128‑dimensional Hadamard embedding and fixed 80‑row selection
      - Robust percentile calibration for angle scaling
      - Implementable reconditioning via fixed small additive RZ offsets
      - Light entangler with tiny deterministic modulation of ZZ angles

    Args:
        n_qubits (int): number of qubits.
        entangling_angle (float, optional): base ZZ angle ζ0 (radians). Default np.pi/4.
        entangler_epsilon (float, optional): ε for ZZ modulation, using factors {1, 1±ε}. Default 0.01.
        reconditioning_steps (int, optional): apply first k∈{0,1,2} fixed offset patterns. Default 1.
        dither_amplitude (float, optional): small additive dither amplitude (rad). Default 0.003.
        percentile (float, optional): calibration percentile p for |projections|. Default 99.0.
        X_cal (Optional[np.ndarray], optional): calibration set (M, 80) in [0,1]. If None, use normal approx. Default None.
    """

    def __init__(
        self,
        n_qubits: int,
        entangling_angle: float = np.pi / 4,
        entangler_epsilon: float = 0.01,
        reconditioning_steps: int = 1,
        dither_amplitude: float = 0.003,
        percentile: float = 99.0,
        X_cal: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.zeta0: float = float(entangling_angle)
        self.eps_ent: float = float(max(0.0, entangler_epsilon))
        self.k_offsets: int = int(min(2, max(0, reconditioning_steps)))
        self.dither_amp: float = float(max(0.0, dither_amplitude))
        self.percentile: float = float(percentile)

        # Fixed dimensions
        self.d: int = 80
        self.d_embed: int = 128

        # Fixed embedding strides (deterministic time‑multiplexing of 80 -> 128)
        self._g_stride: int = 5   # coprime with 128
        self._h_shift: int = 17   # coprime with 128

        # Fixed additive offset magnitudes (implementable reconditioning)
        self._phi1: float = 0.02
        self._phi2: float = 0.04

        # Build normalized Hadamard basis and select 80 rows deterministically
        self._H128: np.ndarray = self._hadamard(self.d_embed) / np.sqrt(self.d_embed)
        self._S_sel: np.ndarray = self._select_rows_80(self.d_embed)
        self._Wc: np.ndarray = self._H128[self._S_sel, :]  # shape (80, 128)

        # Robust calibration for angle scale s_robust using percentile rule
        self.s_robust: float = self._calibrate_scale(X_cal=X_cal, percentile=self.percentile)

    # ------------------------------------------------------------------
    # Builders and utilities
    # ------------------------------------------------------------------
    def _hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1.0]], dtype=float)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _select_rows_80(self, n_embed: int) -> np.ndarray:
        """Deterministic near‑uniform row subset of size 80 from {0..127} using a coprime step.
        Avoids the all‑ones DC row (index 0) by starting at 1.
        """
        step = 17  # gcd(17,128)=1
        start = 1
        idx = [(start + step * t) % n_embed for t in range(80)]
        return np.array(idx, dtype=int)

    def _embed_layer_vector(self, xc: np.ndarray, ell: int) -> np.ndarray:
        """Embed 80‑D centered vector into 128‑D via deterministic decimation/stride schedule."""
        y = np.zeros(self.d_embed, dtype=float)
        for j in range(self.d):
            pos = (j * self._g_stride + ell * self._h_shift) % self.d_embed
            y[pos] = xc[j]
        return y

    def _normal_percentile_estimate(self, percentile: float) -> float:
        # two‑sided |Z| percentile mapped to one‑sided Gaussian
        table = {99.0: 2.3263478740408408, 99.5: 2.5758293035489004, 99.9: 3.2905267314919255}
        keys = np.array(list(table.keys()))
        key = keys[np.argmin(np.abs(keys - percentile))]
        return float(table[float(key)])

    def _calibrate_scale(self, X_cal: Optional[np.ndarray], percentile: float) -> float:
        eps = 1e-8
        if X_cal is not None and isinstance(X_cal, np.ndarray) and X_cal.ndim == 2 and X_cal.shape[1] == self.d:
            Xc = (X_cal.astype(float) - 0.5)
            # Use layer ell=0 embedding for calibration (deterministic)
            y_list = np.stack([self._embed_layer_vector(xc=Xc[i], ell=0) for i in range(Xc.shape[0])], axis=0)
            proj = y_list @ self._Wc.T  # shape (M, 80)
            vals = np.abs(proj).ravel()
            P99 = float(np.percentile(vals, percentile))
        else:
            # Normal approximation: each projection approx N(0, var) with var ≈ 80/(128*12)
            zq = self._normal_percentile_estimate(percentile)
            sigma = np.sqrt(self.d / (self.d_embed * 12.0))
            P99 = float(zq * sigma)
        P99 = max(P99, eps)
        # 2π * s_robust * P99 ≈ 0.9π ⇒ s_robust = 0.45 / P99
        return 0.45 / P99

    def _offset_pattern(self, ell: int, q: int) -> float:
        """Deterministic additive RZ offsets from a tiny fixed alphabet {0, ±phi1, ±phi2}."""
        phi = 0.0
        if self.k_offsets >= 1:
            t1 = (ell + 2 * q) % 5
            m1 = 0.0 if t1 == 0 else (1.0 if t1 in (1, 3) else -1.0)
            phi += self._phi1 * m1
        if self.k_offsets >= 2:
            t2 = (3 * ell + q) % 7
            m2 = {0: -1.0, 1: 0.0, 2: 1.0, 3: 0.0, 4: -1.0, 5: 0.0, 6: 1.0}[t2]
            phi += self._phi2 * m2
        return phi

    def _entangler_factor(self, ell: int, q_edge: int) -> float:
        """Select factor in {1, 1+eps, 1-eps} deterministically for edge (q_edge, q_edge+1)."""
        t = (ell + q_edge) % 3
        if t == 1:
            return 1.0 + self.eps_ent
        if t == 2:
            return 1.0 - self.eps_ent
        return 1.0

    # ------------------------------------------------------------------
    # Circuit
    # ------------------------------------------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the DS‑WHIP‑RSv3 feature map.
        The input data is a sample compressed to 80 PCA features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Center and ensure correct length
        xc = (x.astype(float).reshape(-1) - 0.5)
        if xc.size < self.d:
            xc = np.pad(xc, (0, self.d - xc.size), mode="constant", constant_values=0.0)
        elif xc.size > self.d:
            xc = xc[: self.d]

        Q = self.n_qubits
        L = int(np.ceil(self.d / max(1, Q)))  # number of layers to sweep through 80 rows

        for ell in range(L):
            # Rightmost of WHIP: H on all qubits
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Data‑dependent RZ angles using 128‑embed and selected Hadamard rows
            y = self._embed_layer_vector(xc=xc, ell=ell)
            for q in range(Q):
                row_idx80 = (ell * Q + q) % 80
                # Projection onto selected Hadamard row
                proj = float(np.dot(self._Wc[row_idx80], y))
                theta = float(2.0 * np.pi * self.s_robust * proj)
                # Add fixed reconditioning offsets and small dither
                theta += self._offset_pattern(ell=ell, q=q)
                theta += self.dither_amp * np.sin(0.61803398875 * (ell + 1) * (q + 1))
                qml.RZ(phi=theta, wires=q)

            # ZZ ring entangler with tiny deterministic modulation
            if Q >= 2:
                for q in range(Q):
                    q_next = (q + 1) % Q
                    factor = self._entangler_factor(ell=ell, q_edge=q)
                    phi = -2.0 * self.zeta0 * factor  # exp(+i ζ ZZ) using IsingZZ(phi) = exp(-i phi/2 ZZ)
                    qml.IsingZZ(phi=phi, wires=[q, q_next])

            # Trailing RX(pi/2) on all qubits (leftmost in U_ell)
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
