import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional
import pennylane as qml


class CWHIPDCS_ZYZ_EdgeXYZZFeatureMap(BaseFeatureMap):
    """C‑WHIP‑DCS‑ZYZ+EdgeXY(β,θ)+ZZ feature map.

    Non-trainable, data-linear embedding using:
    - Single-qubit Z–Y–Z sandwich with RX(π/2) pre-rotation.
    - XY(β, θ) ring entanglers implemented via phase-framed IsingXY with data-dependent β and fixed θ.
    - Small data-dependent ZZ phases on ring edges.

    The design uses orthonormal spectral bases with axis-specific balanced chirp masks and coprime row strides.

    Args:
        n_qubits (int): number of qubits
        use_skip (bool, optional): include skip-link XY entanglers at distance floor(Q/2). Defaults to False.
        theta_ent (float, optional): XY ring mixing angle θ_ent. Defaults to np.pi/4.
        theta_skip (float, optional): XY skip mixing angle θ_skip. Defaults to np.pi/8.
        alpha_single (float, optional): target RMS angle for single-qubit rotations. Defaults to 0.22.
        alpha_edge (float, optional): target RMS angle for ZZ edge phases. Defaults to 0.12.
        alpha_beta (float, optional): target RMS for XY azimuth β. Defaults to 0.18.
        input_dim (int, optional): input dimensionality (PCA size). Defaults to 80.
        sigma_proj (Optional[float], optional): RMS of row projections; if None uses sqrt(1/12). Defaults to None.
    """

    def __init__(
        self,
        n_qubits: int,
        use_skip: bool = False,
        theta_ent: float = np.pi / 4,
        theta_skip: float = np.pi / 8,
        alpha_single: float = 0.22,
        alpha_edge: float = 0.12,
        alpha_beta: float = 0.18,
        input_dim: int = 80,
        sigma_proj: Optional[float] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.N: int = int(input_dim)
        # entangler settings
        self.use_skip: bool = bool(use_skip)
        self.theta_ent: float = float(theta_ent)
        self.theta_skip: float = float(theta_skip)
        # scaling targets (small-angle informative regime)
        self.alpha_single: float = float(alpha_single)
        self.alpha_edge: float = float(alpha_edge)
        self.alpha_beta: float = float(alpha_beta)
        # projection RMS (theoretical default for centered uniform in [-0.5,0.5])
        self.sigma_proj: float = float(np.sqrt(1.0 / 12.0) if sigma_proj is None else sigma_proj)
        # linear scale constants (frozen)
        self.c_z1: float = self.alpha_single / (2.0 * np.pi * self.sigma_proj)
        self.c_y: float = self.alpha_single / (2.0 * np.pi * self.sigma_proj)
        self.c_z2: float = self.alpha_single / (2.0 * np.pi * self.sigma_proj)
        self.c_e: float = self.alpha_edge / (2.0 * np.pi * self.sigma_proj)
        self.c_beta: float = self.alpha_beta / (2.0 * np.pi * self.sigma_proj)
        # precompute orthonormal bases (deterministic)
        self.B_z: np.ndarray = self._dct_ii(self.N)
        self.B_y: np.ndarray = self._dst_ii(self.N)
        # DCT-III as the transpose (orthonormal) of DCT-II
        self.B_e: np.ndarray = self.B_z.T
        self.B_beta: np.ndarray = self._dct_iv(self.N)
        # base chirp patterns (balanced ±1)
        self.base_chirp_half: np.ndarray = self._balanced_half_pattern(self.N)
        self.base_chirp_quarter: np.ndarray = self._balanced_quarter_pattern(self.N)
        # coprime strides for chirp shifts per layer (mod N)
        self.shift_z: int = 29
        self.shift_y: int = 31
        self.shift_e: int = 37
        self.shift_beta: int = 11
        # row index offsets (mod N)
        self.off_z1: int = 0
        self.off_y: int = 37
        self.off_z2: int = 53
        self.off_e: int = 23
        self.off_beta: int = 11

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data of shape (80,) scaled to [0,1].
        """
        N = self.N
        Q = self.n_qubits
        L = int(np.ceil(N / Q))
        x = np.asarray(x, dtype=float).reshape(-1)
        # center
        x_tilde = x - 0.5

        for ell in range(L):
            # layer-specific chirps (rolled balanced ±1 masks)
            chirp_z = np.roll(self.base_chirp_half, (ell) * self.shift_z % N)
            chirp_y = np.roll(self.base_chirp_half, (ell) * self.shift_y % N)
            chirp_e = np.roll(self.base_chirp_half, (ell) * self.shift_e % N)
            chirp_beta = np.roll(self.base_chirp_quarter, (ell) * self.shift_beta % N)

            thetas_z1 = np.zeros(Q)
            thetas_y = np.zeros(Q)
            thetas_z2 = np.zeros(Q)
            betas = np.zeros(Q)
            phis_edge = np.zeros(Q)

            # single-qubit local blocks
            for q in range(Q):
                # row scheduling (0-based indices)
                r_z1 = ((ell) * Q + q + self.off_z1) % N
                r_y = ((ell) * Q + q + self.off_y) % N
                r_z2 = ((ell) * Q + q + self.off_z2) % N
                r_e = ((ell) * Q + q + self.off_e) % N
                r_beta = ((ell) * Q + q + self.off_beta) % N

                # projections with column-chirp (axis-specific ±1 mask)
                p_z1 = self.B_z[r_z1, :] * chirp_z
                p_y = self.B_y[r_y, :] * chirp_y
                p_z2 = self.B_z[r_z2, :] * chirp_z
                p_e = self.B_e[r_e, :] * chirp_e
                p_beta = self.B_beta[r_beta, :] * chirp_beta

                # linear angles
                theta_z1 = 2.0 * np.pi * self.c_z1 * float(np.dot(p_z1, x_tilde))
                theta_y = 2.0 * np.pi * self.c_y * float(np.dot(p_y, x_tilde))
                theta_z2 = 2.0 * np.pi * self.c_z2 * float(np.dot(p_z2, x_tilde))
                phi_edge = 2.0 * np.pi * self.c_e * float(np.dot(p_e, x_tilde))
                beta = 2.0 * np.pi * self.c_beta * float(np.dot(p_beta, x_tilde))

                thetas_z1[q] = theta_z1
                thetas_y[q] = theta_y
                thetas_z2[q] = theta_z2
                phis_edge[q] = phi_edge
                betas[q] = beta

                # apply local Z–Y–Z with RX(π/2) pre-rotation
                qml.RX(phi=np.pi / 2.0, wires=q)
                qml.RZ(phi=theta_z1, wires=q)
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z2, wires=q)

            # XY(β, θ) ring entanglers via framed IsingXY
            phi_ent = 2.0 * self.theta_ent
            for q in range(Q):
                nbh = (q + 1) % Q
                beta = betas[q]
                # frame rotations for azimuthal control
                qml.RZ(phi=beta, wires=q)
                qml.RZ(phi=-beta, wires=nbh)
                qml.IsingXY(phi=phi_ent, wires=[q, nbh])
                qml.RZ(phi=-beta, wires=q)
                qml.RZ(phi=beta, wires=nbh)

            # optional skip-link XY entanglers
            if self.use_skip and Q >= 4:
                phi_skip = 2.0 * self.theta_skip
                skip = Q // 2
                if skip not in (0, 1):
                    for q in range(Q):
                        nbh = (q + skip) % Q
                        beta = betas[q]
                        qml.RZ(phi=beta, wires=q)
                        qml.RZ(phi=-beta, wires=nbh)
                        qml.IsingXY(phi=phi_skip, wires=[q, nbh])
                        qml.RZ(phi=-beta, wires=q)
                        qml.RZ(phi=beta, wires=nbh)

            # small ZZ phases on ring edges
            for q in range(Q):
                nbh = (q + 1) % Q
                qml.IsingZZ(phi=phis_edge[q], wires=[q, nbh])

    # -------------------- helpers --------------------
    @staticmethod
    def _dct_ii(N: int) -> np.ndarray:
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        scale = np.sqrt(2.0 / N) * np.ones((N, 1))
        scale[0, 0] = np.sqrt(1.0 / N)
        C = scale * np.cos(np.pi / N * (n + 0.5) * k)
        return C

    @staticmethod
    def _dct_iv(N: int) -> np.ndarray:
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        C = np.sqrt(2.0 / N) * np.cos(np.pi / N * (n + 0.5) * (k + 0.5))
        return C

    @staticmethod
    def _dst_ii(N: int) -> np.ndarray:
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        S = np.sqrt(2.0 / (N + 1.0)) * np.sin(np.pi / (N + 1.0) * (n + 1.0) * (k + 1.0))
        return S

    @staticmethod
    def _balanced_half_pattern(N: int) -> np.ndarray:
        half = N // 2
        pat = np.ones(N, dtype=float)
        pat[half:] = -1.0
        return pat

    @staticmethod
    def _balanced_quarter_pattern(N: int) -> np.ndarray:
        q = N // 4
        pat = np.ones(N, dtype=float)
        pat[q:2 * q] = -1.0
        pat[2 * q:3 * q] = 1.0
        pat[3 * q :] = -1.0
        return pat
