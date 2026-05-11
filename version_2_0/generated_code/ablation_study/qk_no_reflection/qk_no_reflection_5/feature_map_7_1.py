import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import Optional, List


class WQRZMBASCTZZFeatureMap(BaseFeatureMap):
    """Walsh‑QR RZ with Zero‑Mean Balance, Affine Scrambling, and Single Translational ZZ Chord (WQR‑ZMB‑ASC‑TZZ).

    Implements a depth-L feature map with:
      - Walsh-QR orthonormal projection bank P (80x80)
      - Affine row-index scrambling per layer
      - RZ single-axis encoding with zero-mean balancing
      - ZZ ring entanglers and a translational ZZ chord per layer
      - Per-qubit staggered scaling (delta, epsilon)

    Defaults are chosen to align with the design for high accuracy on 10 qubits.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        delta: float = 0.35,
        epsilon: float = 0.08,
        zeta: float = np.pi / 4.0,
        zeta_c: float = np.pi / 6.0,
        use_affine_scramble: bool = True,
        use_zero_mean_balance: bool = True,
    ) -> None:
        """Initialize the WQR-ZMB-ASC-TZZ feature map class.

        Args:
            n_qubits (int): number of qubits
            n_layers (Optional[int], optional): circuit depth (layer count). Defaults to ceil(80/n_qubits).
            delta (float, optional): global dithering scale per layer. Defaults to 0.35.
            epsilon (float, optional): per-qubit stagger scale within each layer. Defaults to 0.08.
            zeta (float, optional): ZZ ring coupling strength. Defaults to pi/4.
            zeta_c (float, optional): ZZ chord coupling strength. Defaults to pi/6.
            use_affine_scramble (bool, optional): enable affine row-index scrambling. Defaults to True.
            use_zero_mean_balance (bool, optional): subtract per-layer mean phase. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.input_dim: int = 80  # PCA-compressed dimension
        self.tau: float = (np.sqrt(5.0) - 1.0) / 2.0
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.zeta: float = float(zeta)
        self.zeta_c: float = float(zeta_c)
        self.use_affine_scramble: bool = bool(use_affine_scramble)
        self.use_zero_mean_balance: bool = bool(use_zero_mean_balance)
        # default layer count to cover the 80-D bank across qubits
        if n_layers is None:
            self.n_layers: int = int(np.ceil(self.input_dim / max(1, self.n_qubits)))
        else:
            self.n_layers: int = int(n_layers)

        # Precompute: sequency-ordered Walsh seed (power-of-two) and QR-orthonormal bank P (80x80)
        self._prepare_walsh_qr_bank()

        # Precompute units modulo 80: U80 = {a in [1,79] : gcd(a,80)=1}
        self.U80: List[int] = [a for a in range(1, self.input_dim) if gcd(a, self.input_dim) == 1]

    # ---------------------------
    # Internal utilities
    # ---------------------------
    def _next_pow2(self, n: int) -> int:
        k = 1
        while k < n:
            k <<= 1
        return k

    def _hadamard(self, m: int) -> np.ndarray:
        """Construct Sylvester-Hadamard matrix of size m (m must be power of two)."""
        H = np.array([[1.0]])
        while H.shape[0] < m:
            H = np.block([[H, H], [H, -H]])
        return H

    def _sequency_order(self, H: np.ndarray) -> np.ndarray:
        """Return indices that sort rows of H by sequency (number of sign changes)."""
        # Count sign changes per row
        sign_changes = np.sum(H[:, :-1] != H[:, 1:], axis=1)
        return np.argsort(sign_changes, kind="mergesort")

    def _prepare_walsh_qr_bank(self) -> None:
        """Build sequency-ordered Walsh seed and produce an orthonormal 80x80 bank P via QR."""
        m = self._next_pow2(self.input_dim)  # 128 for input_dim=80
        H = self._hadamard(m)
        # Sequency order rows and columns for improved locality
        row_ord = self._sequency_order(H)
        col_ord = self._sequency_order(H.T)
        H_seq = H[row_ord][:, col_ord]
        # Take top-left 80x80 block as seed, then QR-orthonormalize rows via QR of transpose
        W_sub = H_seq[: self.input_dim, : self.input_dim]
        # QR on transpose gives an orthogonal square Q; use its transpose as row-orthonormal bank
        Q, _ = np.linalg.qr(W_sub.T)
        self.P: np.ndarray = Q.T  # shape (80,80), orthonormal rows/columns
        # Also keep a chirp source from sequency-ordered Walsh rows for deterministic chirping
        self._chirp_rows: np.ndarray = np.sign(H_seq[: max(self.n_layers, 1), : self.input_dim])
        self._chirp_rows[self._chirp_rows == 0.0] = 1.0

    def _frac(self, y: float) -> float:
        return y - np.floor(y)

    def _chirp(self, layer: int) -> np.ndarray:
        """Deterministic ±1 chirp vector of length 80 based on sequency-ordered Walsh rows."""
        if layer < self._chirp_rows.shape[0]:
            return self._chirp_rows[layer].astype(float)
        # Fallback: generate via a simple deterministic Rademacher using golden ratio
        j = np.arange(self.input_dim, dtype=float)
        phase = self._frac((layer + 1) * self.tau)
        return np.where(((j * phase) % 1.0) < 0.5, 1.0, -1.0)

    def _affine_index(self, q: int, layer: int) -> int:
        """Affine row indexing i(q, l) = (l*Q + a_l*q + b_l) mod 80."""
        if not self.use_affine_scramble or len(self.U80) == 0:
            return (layer * self.n_qubits + q) % self.input_dim
        frac = self._frac(self.tau * layer)
        a_idx = int(np.floor(len(self.U80) * frac)) % len(self.U80)
        a_l = self.U80[a_idx]
        b_l = int(np.floor(self.input_dim * frac)) % self.input_dim
        return (layer * self.n_qubits + a_l * q + b_l) % self.input_dim

    # ---------------------------
    # Feature map circuit
    # ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the WQR-ZMB-ASC-TZZ feature map.
        The input data is a sample with 80 PCA features in [0, 1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        L = self.n_layers

        # Centered input x_tilde = x - 0.5
        x_vec = np.asarray(x, dtype=float).reshape(-1)
        if x_vec.shape[0] != self.input_dim:
            # Basic guard; if mismatch, truncate or pad with zeros deterministically
            if x_vec.shape[0] > self.input_dim:
                x_vec = x_vec[: self.input_dim]
            else:
                x_pad = np.zeros(self.input_dim, dtype=float)
                x_pad[: x_vec.shape[0]] = x_vec
                x_vec = x_pad
        x_tilde = x_vec - 0.5

        # Precompute chord distances co-prime with Q: C = {d in [2, Q-1]: gcd(d, Q) = 1}
        C = [d for d in range(2, max(Q, 2)) if gcd(d, Q) == 1]

        for l in range(L):
            # Per-layer chirp and scaling coefficients
            chi_l = self._chirp(l)  # shape (80,)
            # Global dithering component (same for all qubits in layer)
            g_l = self.delta * (2.0 * self._frac(self.tau * l) - 1.0)

            # Base H layer
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Compute phases for all qubits, then zero-mean balance
            thetas = []
            for q in range(Q):
                # Per-qubit staggered component
                lq_frac = self._frac(self.tau * (l + q / max(Q, 1)))
                s_lq = 1.0 + g_l + self.epsilon * (2.0 * lq_frac - 1.0)

                # Affine-scrambled row index into P
                idx = self._affine_index(q=q, layer=l)

                # Projection with chirp: < chi_l ⊙ P[idx,:], x_tilde >
                proj_row = chi_l * self.P[idx, :]
                dotval = float(np.dot(proj_row, x_tilde))

                theta_q = 2.0 * np.pi * s_lq * dotval
                thetas.append(theta_q)

            thetas = np.array(thetas, dtype=float)
            if self.use_zero_mean_balance and Q > 0:
                mu = float(np.mean(thetas))
                thetas = thetas - mu

            # RZ encodings
            for q in range(Q):
                qml.RZ(phi=thetas[q], wires=q)

            # ZZ ring entanglers
            if Q >= 2:
                for q in range(Q):
                    qml.IsingZZ(phi=-2.0 * self.zeta, wires=[q, (q + 1) % Q])

            # Translational ZZ chord at distance d_l from C via irrational schedule
            if len(C) > 0 and Q >= 3:
                c_idx = int(np.floor(len(C) * self._frac(self.tau * l))) % len(C)
                d_l = C[c_idx]
                # Unique anchors: q < (q + d) mod Q
                for q in range(Q):
                    target = (q + d_l) % Q
                    if q < target:
                        qml.IsingZZ(phi=-2.0 * self.zeta_c, wires=[q, target])

            # Final RX(π/2) per layer
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
