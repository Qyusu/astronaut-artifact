import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import Optional, List


class WQRZMBASCALTmixFeatureMap(BaseFeatureMap):
    """Walsh‑QR RZ with Zero‑Mean Balance, Affine Scrambling, and Alternating Mixer Axis (WQR‑ZMB‑ASC‑ALTmix).

    - Orthonormal Walsh-QR projection bank (80x80), with centering x - 0.5.
    - Affine row-index scrambling per layer.
    - Single-axis RZ encoding with golden-angle dithering and per-qubit staggering.
    - Zero-mean phase balancing across qubits per layer.
    - ZZ ring and a single translational ZZ chord per layer.
    - Alternating mixer axis after entanglement: RX(pi/2) on even layers, RY(pi/2) on odd layers.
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
        """Initialize the WQR-ZMB-ASC-ALTmix feature map.

        Args:
            n_qubits (int): number of qubits.
            n_layers (Optional[int], optional): circuit depth. Defaults to ceil(80 / n_qubits).
            delta (float, optional): global dithering scale per layer. Defaults to 0.35.
            epsilon (float, optional): per-qubit stagger scale within each layer. Defaults to 0.08.
            zeta (float, optional): ZZ ring coupling. Defaults to pi/4.
            zeta_c (float, optional): ZZ chord coupling. Defaults to pi/6.
            use_affine_scramble (bool, optional): enable affine row-index scrambling. Defaults to True.
            use_zero_mean_balance (bool, optional): subtract per-layer mean phase. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.input_dim: int = 80
        self.tau: float = (np.sqrt(5.0) - 1.0) / 2.0
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.zeta: float = float(zeta)
        self.zeta_c: float = float(zeta_c)
        self.use_affine_scramble: bool = bool(use_affine_scramble)
        self.use_zero_mean_balance: bool = bool(use_zero_mean_balance)

        # Default depth to cover the 80-D bank across qubits
        if n_layers is None:
            self.n_layers: int = int(np.ceil(self.input_dim / max(1, self.n_qubits)))
        else:
            self.n_layers: int = int(n_layers)

        # Precompute orthonormal Walsh-QR projection bank P (80x80)
        self._prepare_walsh_qr_bank()
        # Precompute U80 = units modulo 80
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
        """Sylvester-Hadamard matrix of size m (m must be a power of two)."""
        H = np.array([[1.0]])
        while H.shape[0] < m:
            H = np.block([[H, H], [H, -H]])
        return H

    def _sequency_order(self, H: np.ndarray) -> np.ndarray:
        """Indices that sort rows by number of sign changes (sequency)."""
        sign_changes = np.sum(H[:, :-1] != H[:, 1:], axis=1)
        return np.argsort(sign_changes, kind="mergesort")

    def _prepare_walsh_qr_bank(self) -> None:
        """Build sequency-ordered Walsh seed and QR-orthonormalize to get P in R^{80x80}."""
        m = self._next_pow2(self.input_dim)  # 128
        H = self._hadamard(m)
        # Sequency-order rows and columns for locality
        row_ord = self._sequency_order(H)
        col_ord = self._sequency_order(H.T)
        H_seq = H[row_ord][:, col_ord]
        # Extract 80x80 block and orthonormalize via QR of transpose
        W_sub = H_seq[: self.input_dim, : self.input_dim]
        Qm, _ = np.linalg.qr(W_sub.T)
        self.P: np.ndarray = Qm.T  # (80, 80)
        # Deterministic chirp rows from the sequency-ordered Hadamard
        self._chirp_rows: np.ndarray = np.sign(H_seq[: max(self.n_layers, 1), : self.input_dim])
        self._chirp_rows[self._chirp_rows == 0.0] = 1.0

    def _frac(self, y: float) -> float:
        return y - np.floor(y)

    def _chirp(self, layer: int) -> np.ndarray:
        """Deterministic ±1 chirp vector of length 80 for layer."""
        if layer < self._chirp_rows.shape[0]:
            return self._chirp_rows[layer].astype(float)
        # Fallback Rademacher sequence
        j = np.arange(self.input_dim, dtype=float)
        ph = self._frac((layer + 1) * self.tau)
        return np.where(((j * ph) % 1.0) < 0.5, 1.0, -1.0)

    def _affine_index(self, q: int, layer: int) -> int:
        """i(q, l) = (l*Q + a_l*q + b_l) mod 80 with a_l in U80, b_l=floor(80*frac(tau*l))."""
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
        """Create the WQR-ZMB-ASC-ALTmix quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        L = self.n_layers

        # Center input
        x_vec = np.asarray(x, dtype=float).reshape(-1)
        if x_vec.shape[0] != self.input_dim:
            if x_vec.shape[0] > self.input_dim:
                x_vec = x_vec[: self.input_dim]
            else:
                pad = np.zeros(self.input_dim, dtype=float)
                pad[: x_vec.shape[0]] = x_vec
                x_vec = pad
        x_tilde = x_vec - 0.5

        # Co-prime chord distances w.r.t Q
        C = [d for d in range(2, max(Q, 2)) if gcd(d, Q) == 1]

        for l in range(L):
            # Hadamards
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Layer-specific parameters
            chi_l = self._chirp(l)  # (80,)
            g_l = self.delta * (2.0 * self._frac(self.tau * l) - 1.0)

            # Compute all phases then apply zero-mean balance
            thetas = np.empty(Q, dtype=float)
            for q in range(Q):
                lq_frac = self._frac(self.tau * (l + q / max(Q, 1)))
                s_lq = 1.0 + g_l + self.epsilon * (2.0 * lq_frac - 1.0)
                idx = self._affine_index(q=q, layer=l)
                proj_row = chi_l * self.P[idx, :]
                dotval = float(np.dot(proj_row, x_tilde))
                thetas[q] = 2.0 * np.pi * s_lq * dotval

            if self.use_zero_mean_balance and Q > 0:
                thetas = thetas - float(np.mean(thetas))

            # RZ encodings
            for q in range(Q):
                qml.RZ(phi=thetas[q], wires=q)

            # ZZ ring entanglers
            if Q >= 2:
                for q in range(Q):
                    qml.IsingZZ(phi=-2.0 * self.zeta, wires=[q, (q + 1) % Q])

            # Translational ZZ chord with unique anchors
            if len(C) > 0 and Q >= 3:
                c_idx = int(np.floor(len(C) * self._frac(self.tau * l))) % len(C)
                d_l = C[c_idx]
                for q in range(Q):
                    t = (q + d_l) % Q
                    if q < t:
                        qml.IsingZZ(phi=-2.0 * self.zeta_c, wires=[q, t])

            # Alternating mixer axis: RX for even l, RY for odd l
            if (l % 2) == 0:
                for q in range(Q):
                    qml.RX(phi=np.pi / 2.0, wires=q)
            else:
                for q in range(Q):
                    qml.RY(phi=np.pi / 2.0, wires=q)
