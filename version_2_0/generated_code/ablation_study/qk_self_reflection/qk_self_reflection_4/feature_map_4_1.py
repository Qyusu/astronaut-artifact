import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Dict, Tuple
from math import gcd


class CWHIPDCSXYEdgeZZFeatureMap(BaseFeatureMap):
    """C‑WHIP‑DCS‑XY+EdgeZZ feature map.

    Two-axis embedding with deterministic DCT/DST projections, balanced chirps,
    XY entanglement, and data-dependent ZZ edge phases. Scales are computed
    deterministically from training-set RMS (if provided) or analytically from a
    centered-uniform prior.

    Args:
        n_qubits (int): number of qubits (Q). Circuit adapts to any Q >= 1.
        gamma_target_z (float, optional): target RMS angle for Z-axis encodings (rad).
        gamma_target_y (float, optional): target RMS angle for Y-axis encodings (rad).
        gamma_target_e (float, optional): target RMS angle for ZZ edge phases (rad).
        coherence_tau (float, optional): coherence threshold for B_e against {B_z, B_y}.
        use_skip_xy (bool, optional): whether to include skip-XY ring.
        phi_ring (float, optional): XY ring entangler angle (rad).
        phi_skip (float, optional): XY skip entangler angle (rad).
        training_data (Optional[np.ndarray], optional): training samples, shape (N, 80),
            values in [0,1]. Used once at init to compute deterministic scales.
    """

    # fixed dataset input dimensionality
    INPUT_DIM: int = 80

    def __init__(
        self,
        n_qubits: int,
        gamma_target_z: float = 0.22,
        gamma_target_y: float = 0.22 / np.sqrt(2.0),
        gamma_target_e: float = 0.14,
        coherence_tau: float = 0.20,
        use_skip_xy: bool = True,
        phi_ring: float = np.pi / 4.0,
        phi_skip: float = np.pi / 8.0,
        training_data: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.D: int = int(self.INPUT_DIM)
        self.Q: int = int(n_qubits)
        self.L: int = int(np.ceil(self.D / self.Q))

        # entanglement settings
        self.use_skip_xy: bool = bool(use_skip_xy)
        self.phi_ring: float = float(phi_ring)
        self.phi_skip: float = float(phi_skip)

        # targets and threshold
        self.gamma_target_z: float = float(gamma_target_z)
        self.gamma_target_y: float = float(gamma_target_y)
        self.gamma_target_e: float = float(gamma_target_e)
        self.coherence_tau: float = float(coherence_tau)

        # default offsets (coprime-based shifts); z has 0, y=37, e=53
        self.offsets: Dict[str, int] = {"z": 0, "y": 37 % self.D, "e": 53 % self.D}

        # construct bases
        self.B_z: np.ndarray = self._dct2_ortho(self.D)
        self.B_y: np.ndarray = self._dst2_ortho(self.D)
        self.B_e: np.ndarray = self._dct3_from_dct2(self.B_z)  # initial edge basis

        # optional coherence reduction for B_e against union of B_z and B_y rows
        self._coherence_guard_edge_basis()

        # chirp diagonals per layer (length-D vectors of +1/-1 with layer-dependent pattern)
        self.chirps: Tuple[np.ndarray, ...] = tuple(self._chirp_diag(layer_idx) for layer_idx in range(self.L))

        # row maps per axis and layer
        self.rows_z, self.rows_y, self.rows_e = self._build_row_maps()

        # precompute per-(layer,qubit) row vectors p_{a,ℓ,q}
        self.P_z: np.ndarray
        self.P_y: np.ndarray
        self.P_e: np.ndarray
        self.P_z, self.P_y, self.P_e = self._build_projection_rows()

        # deterministic scale computation
        self.c_z: float
        self.c_y: float
        self.c_e: float
        self._compute_deterministic_scales(training_data)

    # =============================== core circuit ===============================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data compressed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # center to [-0.5, 0.5]
        if x.shape[0] != self.D:
            raise ValueError(f"Expected x shape ({self.D},), got {x.shape}.")
        x_tilde = x.astype(np.float64, copy=False) - 0.5

        # per-layer encoding
        for l in range(self.L):
            # single-qubit pre-rotations and axis encodings
            phi_edges = np.empty(self.Q, dtype=np.float64)
            for q in range(self.Q):
                # projections
                dot_z = float(np.dot(self.P_z[l, q], x_tilde))
                dot_y = float(np.dot(self.P_y[l, q], x_tilde))
                dot_e = float(np.dot(self.P_e[l, q], x_tilde))

                theta_z = 2.0 * np.pi * self.c_z * dot_z
                theta_y = 2.0 * np.pi * self.c_y * dot_y
                phi_edges[q] = 2.0 * np.pi * self.c_e * dot_e

                # RX(π/2) backbone then RZ, RY
                qml.RX(phi=np.pi / 2.0, wires=q)
                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # XY ring entanglement (nearest neighbors)
            for q in range(self.Q):
                qml.IsingXY(phi=self.phi_ring, wires=[q, (q + 1) % self.Q])

            # optional skip-1 ring (distance 2)
            if self.use_skip_xy and self.Q > 2:
                for q in range(self.Q):
                    qml.IsingXY(phi=self.phi_skip, wires=[q, (q + 2) % self.Q])

            # data-dependent ZZ edges using per-qubit phases
            for q in range(self.Q):
                qml.IsingZZ(phi=phi_edges[q], wires=[q, (q + 1) % self.Q])

    # ============================ helpers and builders ===========================
    def _dct2_ortho(self, N: int) -> np.ndarray:
        # Orthonormal DCT-II matrix, shape (N, N)
        k = np.arange(N, dtype=np.float64)[:, None]
        n = np.arange(N, dtype=np.float64)[None, :]
        C = np.cos(np.pi * (n + 0.5) * k / N)
        C *= np.sqrt(2.0 / N)
        C[0, :] *= 1.0 / np.sqrt(2.0)
        return C

    def _dct3_from_dct2(self, C2: np.ndarray) -> np.ndarray:
        # In orthonormal conventions, DCT-III is the transpose (inverse) of DCT-II
        return C2.T.copy()

    def _dst2_ortho(self, N: int) -> np.ndarray:
        # Orthonormal DST-II-like matrix, shape (N, N)
        k = (np.arange(N, dtype=np.float64) + 1.0)[:, None]
        n = (np.arange(N, dtype=np.float64) + 0.5)[None, :]
        S = np.sin(np.pi * n * k / N)
        S *= np.sqrt(2.0 / N)
        return S

    def _chirp_diag(self, layer_idx: int) -> np.ndarray:
        # Balanced ±1 chirp over features with block size schedule and cyclic shift
        # block sizes: powers of two, wrap when exceeding floor(log2(D))
        max_pow = int(np.floor(np.log2(self.D))) if self.D > 1 else 0
        pow_idx = layer_idx % max(1, (max_pow + 1))
        t = max(1, 1 << pow_idx)
        # cyclic shift sigma_l = ((l) * 29) mod D (0-based layer_idx)
        sigma = (layer_idx * 29) % self.D
        base = np.arange(self.D, dtype=np.int64)
        rolled = (base - sigma) % self.D
        blocks = (rolled // t) % 2
        d = np.where(blocks == 0, 1.0, -1.0).astype(np.float64)
        return d

    def _build_row_maps(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # r_a(l,q) = ((l*Q + q + offset_a) mod D)
        r0 = (np.arange(self.L * self.Q, dtype=np.int64) % self.D).reshape(self.L, self.Q)
        rows_z = (r0 + self.offsets["z"]) % self.D
        rows_y = (r0 + self.offsets["y"]) % self.D
        rows_e = (r0 + self.offsets["e"]) % self.D

        # coverage check; if somehow coverage < D, deterministically adjust y/e offsets
        coverage = len(np.unique(rows_z.reshape(-1)))
        if coverage < self.D:
            residues = [r for r in range(1, self.D) if gcd(r, self.D) == 1]
            # deterministic fallback choices
            off_y = residues[(self.D // 7) % len(residues)]
            off_e = residues[(self.D // 11) % len(residues)]
            rows_y = (r0 + off_y) % self.D
            rows_e = (r0 + off_e) % self.D
        return rows_z, rows_y, rows_e

    def _build_projection_rows(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Build P_a[l, q, :] = (B_a[row, :] * chirp[l, :])
        P_z = np.zeros((self.L, self.Q, self.D), dtype=np.float64)
        P_y = np.zeros((self.L, self.Q, self.D), dtype=np.float64)
        P_e = np.zeros((self.L, self.Q, self.D), dtype=np.float64)
        for l in range(self.L):
            d = self.chirps[l]
            for q in range(self.Q):
                rz = int(self.rows_z[l, q])
                ry = int(self.rows_y[l, q])
                re = int(self.rows_e[l, q])
                # right-multiply by D^(l) equivalent: elementwise mult with d across features
                P_z[l, q, :] = self.B_z[rz, :] * d
                P_y[l, q, :] = self.B_y[ry, :] * d
                P_e[l, q, :] = self.B_e[re, :] * d
        return P_z, P_y, P_e

    def _coherence_guard_edge_basis(self) -> None:
        # Compute max |<b_e, b_u>| for b_u in rows of B_z ∪ B_y; if > tau, QR-orthonormalize B_e
        U = np.vstack([self.B_z, self.B_y])  # (2D x D)
        coh = np.max(np.abs(self.B_e @ U.T))
        if coh > self.coherence_tau:
            # deterministic permutation via step-7 cycle modulo D
            perm = (np.arange(self.D, dtype=np.int64) * 7) % self.D
            P = self.B_e[perm, :]  # (D x D)
            # QR on P^T gives orthonormal rows in Q^T
            Qm, _ = np.linalg.qr(P.T)  # (D x D)
            self.B_e = Qm.T.copy()

    def _compute_deterministic_scales(self, training_data: Optional[np.ndarray]) -> None:
        # Compute sigma_a = sqrt(mean_{s,rows} (<p, x_tilde_s>^2)), then c_a = gamma_target / (2π σ_a)
        # Fallback sigma from centered-uniform prior: sqrt(1/12)
        default_sigma = float(np.sqrt(1.0 / 12.0))

        if training_data is not None:
            X = np.asarray(training_data, dtype=np.float64)
            if X.ndim != 2 or X.shape[1] != self.D:
                raise ValueError(f"training_data must have shape (N, {self.D}).")
            Xc = X - 0.5

            def rms_over(P: np.ndarray) -> float:
                # P has shape (L, Q, D) -> stack to (M, D)
                M = P.reshape(-1, self.D)
                proj = Xc @ M.T  # (N, M)
                return float(np.sqrt(np.mean(proj * proj)))

            sigma_z = rms_over(self.P_z)
            sigma_y = rms_over(self.P_y)
            sigma_e = rms_over(self.P_e)

            # guard against degenerate data
            eps = 1e-9
            sigma_z = sigma_z if sigma_z > eps else default_sigma
            sigma_y = sigma_y if sigma_y > eps else default_sigma
            sigma_e = sigma_e if sigma_e > eps else default_sigma
        else:
            sigma_z = sigma_y = sigma_e = default_sigma

        two_pi = 2.0 * np.pi
        self.c_z = float(self.gamma_target_z) / (two_pi * float(sigma_z))
        self.c_y = float(self.gamma_target_y) / (two_pi * float(sigma_y))
        self.c_e = float(self.gamma_target_e) / (two_pi * float(sigma_e))
