import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Tuple


class CWHIP_ZYZ_QR_XYTheta_RobustFeatureMap(BaseFeatureMap):
    """C-WHIP-ZYZ-QR+XYθ-Robust feature map.

    RX(pi/2) -> RZ(theta_z1) -> RY(theta_y) -> RZ(theta_z2) per qubit,
    followed by ring entanglers composed of XY with azimuth wrappers and ZZ.

    Deterministic cross-QR creates orthonormal projection directions per logical position.
    Angles are linear in x, with conservative bounds derived from worst-case projection
    for x in [0,1]^80 to maintain small-angle regime without dataset-dependent fitting.

    Args:
        n_qubits (int): number of qubits
        reps (int, optional): repeat count of the per-layer block. Defaults to 1.
        ent_base (float, optional): base XY mixing angle theta0. Defaults to np.pi/4.
        t_z1 (float, optional): target small-angle bound for z1 channel (rad). Defaults to 0.20.
        t_y (float, optional): target small-angle bound for y channel (rad). Defaults to 0.14.
        t_z2 (float, optional): target small-angle bound for z2 channel (rad). Defaults to 0.11.
        t_beta (float, optional): target small-angle bound for beta channel (rad). Defaults to 0.12.
        t_e (float, optional): target small-angle bound for edge-ZZ channel (rad). Defaults to 0.11.
        t_theta (float, optional): target bound for XY modulation (rad). Defaults to 0.08.
        s_theta (float, optional): extra global safety scale in (0,1]. Defaults to 0.9.
    """

    def __init__(
        self,
        n_qubits: int,
        reps: int = 1,
        ent_base: float = np.pi / 4,
        t_z1: float = 0.20,
        t_y: float = 0.14,
        t_z2: float = 0.11,
        t_beta: float = 0.12,
        t_e: float = 0.11,
        t_theta: float = 0.08,
        s_theta: float = 0.9,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.reps: int = int(max(1, reps))
        self.ent_base: float = float(ent_base)
        # input dimension is fixed to 80 (PCA compressed)
        self.d: int = 80

        # Target small-angle bounds for each channel
        self.t_z1: float = float(t_z1)
        self.t_y: float = float(t_y)
        self.t_z2: float = float(t_z2)
        self.t_beta: float = float(t_beta)
        self.t_e: float = float(t_e)
        self.t_theta: float = float(t_theta)
        self.s_theta: float = float(np.clip(s_theta, 0.0, 1.0))

        # Conservative scale coefficients c_a using worst-case bound |p| <= 0.5 * sqrt(80)
        p_bound = 0.5 * np.sqrt(self.d)
        two_pi = 2.0 * np.pi
        self.c_z1: float = self.t_z1 / (two_pi * p_bound)
        self.c_y: float = self.t_y / (two_pi * p_bound)
        self.c_z2: float = self.t_z2 / (two_pi * p_bound)
        self.c_beta: float = self.t_beta / (two_pi * p_bound)
        self.c_e: float = self.t_e / (two_pi * p_bound)
        self.c_theta: float = self.t_theta / (two_pi * p_bound)

        # Precompute orthonormal bases (DCT-II and DST-II)
        self.B_dct: np.ndarray = self._dct2_matrix(self.d)
        self.B_dst: np.ndarray = self._dst2_matrix(self.d)

        # Assign per-channel bases (low-coherence mixture of DCT/DST)
        self.B_z = self.B_dct
        self.B_y = self.B_dst
        self.B_z2 = self.B_dct
        self.B_beta = self.B_dst
        self.B_e = self.B_dct
        self.B_theta = self.B_dst

        # Base balanced chirp (+1 for first half, -1 for second half)
        self._base_chirp: np.ndarray = np.concatenate([np.ones(self.d), -np.ones(self.d)])[: self.d]

        # Channel-specific coprime circular shift steps (mod 80)
        # Choose odd, not divisible by 5: 1,3,7,9,11,13
        self._chirp_steps = {
            "z1": 1,
            "y": 3,
            "z2": 7,
            "beta": 9,
            "e": 11,
            "theta": 13,
        }

        # Row offsets (0-based) for each channel
        self._row_offsets = {
            "z1": 0,
            "y": 37 % self.d,
            "z2": 53 % self.d,
            "beta": 17 % self.d,
            "e": 23 % self.d,
            "theta": 61 % self.d,
        }

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the C-WHIP-ZYZ-QR+XYθ-Robust feature map.

        The input x is 80-D in [0,1]. Internally we center: x_tilde = x - 1/2.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        assert x.ndim == 1 and x.shape[0] == self.d, "Input x must be shape (80,)"
        x_tilde = x.astype(float) - 0.5

        # Number of logical layers to cover all 80 features
        Q = self.n_qubits
        L = int(np.ceil(self.d / Q))

        # Precompute constants
        two_pi = 2.0 * np.pi

        for _ in range(self.reps):
            for ell in range(L):
                # Build per-layer chirps (balanced ±1, circularly shifted deterministically)
                d_z = self._chirp_for_layer(ell, self._chirp_steps["z1"])
                d_y = self._chirp_for_layer(ell, self._chirp_steps["y"])
                d_z2 = self._chirp_for_layer(ell, self._chirp_steps["z2"])
                d_beta = self._chirp_for_layer(ell, self._chirp_steps["beta"])
                d_e = self._chirp_for_layer(ell, self._chirp_steps["e"])
                d_theta = self._chirp_for_layer(ell, self._chirp_steps["theta"])

                # Per-qubit angle storage for this layer
                theta_z1 = np.zeros(Q)
                theta_y = np.zeros(Q)
                theta_z2 = np.zeros(Q)
                beta_nom = np.zeros(Q)
                phi_edge = np.zeros(Q)
                delta_theta = np.zeros(Q)

                # Compute per-qubit projections and angles
                for q in range(Q):
                    pos = ell * Q + q  # 0-based logical position
                    if pos >= self.d:
                        # beyond available features -> no data-dependent rotation
                        theta_z1[q] = 0.0
                        theta_y[q] = 0.0
                        theta_z2[q] = 0.0
                        beta_nom[q] = 0.0
                        phi_edge[q] = 0.0
                        delta_theta[q] = 0.0
                        continue

                    r_z = (pos + self._row_offsets["z1"]) % self.d
                    r_y = (pos + self._row_offsets["y"]) % self.d
                    r_z2 = (pos + self._row_offsets["z2"]) % self.d
                    r_b = (pos + self._row_offsets["beta"]) % self.d
                    r_e = (pos + self._row_offsets["e"]) % self.d
                    r_t = (pos + self._row_offsets["theta"]) % self.d

                    # Build the 80x5 matrix P with columns [v_z1, v_y, v_z2, v_beta, v_e]
                    v_z1 = d_z[r_z] * self.B_z[r_z, :]
                    v_y = d_y[r_y] * self.B_y[r_y, :]
                    v_z2 = d_z2[r_z2] * self.B_z2[r_z2, :]
                    v_b = d_beta[r_b] * self.B_beta[r_b, :]
                    v_e = d_e[r_e] * self.B_e[r_e, :]
                    P = np.stack([v_z1, v_y, v_z2, v_b, v_e], axis=1)  # (80,5)

                    # Deterministic thin QR for orthonormal directions
                    U = self._deterministic_qr(P)  # (80,5)

                    # Projections
                    p_z1 = float(U[:, 0].T @ x_tilde)
                    p_y = float(U[:, 1].T @ x_tilde)
                    p_z2 = float(U[:, 2].T @ x_tilde)
                    p_b = float(U[:, 3].T @ x_tilde)
                    p_e = float(U[:, 4].T @ x_tilde)

                    # Angles (linear in x)
                    theta_z1[q] = two_pi * self.c_z1 * p_z1
                    theta_y[q] = two_pi * self.c_y * p_y
                    theta_z2[q] = two_pi * self.c_z2 * p_z2
                    beta_nom[q] = two_pi * self.c_beta * p_b
                    phi_edge[q] = two_pi * self.c_e * p_e

                    # XY modulation direction (unit-norm row with deterministic sign)
                    v_t = d_theta[r_t] * self.B_theta[r_t, :]
                    v_t = self._deterministic_unit_row(v_t)
                    p_t = float(v_t.T @ x_tilde)
                    delta_theta[q] = self.s_theta * (two_pi * self.c_theta * p_t)

                # Apply single-qubit blocks: RX(pi/2) -> RZ(z1) -> RY(y) -> RZ(z2)
                for q in range(Q):
                    qml.RX(phi=np.pi / 2.0, wires=q)
                    if theta_z1[q] != 0.0:
                        qml.RZ(phi=theta_z1[q], wires=q)
                    if theta_y[q] != 0.0:
                        qml.RY(phi=theta_y[q], wires=q)
                    if theta_z2[q] != 0.0:
                        qml.RZ(phi=theta_z2[q], wires=q)

                # Cumulative Z frames for beta correction
                Phi = theta_z1 + theta_z2

                # Ring entanglers: XY with azimuth wrappers and ZZ
                for q in range(Q):
                    qp = (q + 1) % Q
                    beta_eff = beta_nom[q] + (Phi[qp] - Phi[q])
                    theta_ent = self.ent_base + delta_theta[q]

                    # XY( beta_eff, theta_ent ) via IsingXY with RZ wrappers on the second qubit (qp)
                    if beta_eff != 0.0:
                        qml.RZ(phi=beta_eff, wires=qp)
                    qml.IsingXY(phi=-2.0 * theta_ent, wires=[q, qp])
                    if beta_eff != 0.0:
                        qml.RZ(phi=-beta_eff, wires=qp)

                    # Edge ZZ entangler
                    if phi_edge[q] != 0.0:
                        qml.IsingZZ(phi=phi_edge[q], wires=[q, qp])

    # ------------------ helpers ------------------
    @staticmethod
    def _dct2_matrix(n: int) -> np.ndarray:
        # Orthonormal DCT-II (rows k=0..n-1)
        k = np.arange(n)[:, None]
        m = np.arange(n)[None, :]
        M = np.cos((np.pi / n) * (m + 0.5) * k)
        M[0, :] *= np.sqrt(1.0 / n)
        M[1:, :] *= np.sqrt(2.0 / n)
        return M

    @staticmethod
    def _dst2_matrix(n: int) -> np.ndarray:
        # Orthonormal DST-II (rows k=0..n-1)
        k = np.arange(n)[:, None]
        m = np.arange(n)[None, :]
        M = np.sin((np.pi / n) * (m + 0.5) * (k + 1.0))
        M *= np.sqrt(2.0 / n)
        return M

    def _chirp_for_layer(self, ell: int, step: int) -> np.ndarray:
        # Deterministic circular shift of the balanced base chirp
        shift = (ell * step) % self.d
        return np.roll(self._base_chirp, shift)

    @staticmethod
    def _deterministic_unit_row(v: np.ndarray) -> np.ndarray:
        # Normalize to unit L2 and enforce deterministic sign (max-abs entry positive)
        norm = np.linalg.norm(v)
        if norm == 0.0:
            return v
        u = v / norm
        idx = int(np.argmax(np.abs(u)))
        if u[idx] < 0:
            u = -u
        return u

    @staticmethod
    def _deterministic_qr(P: np.ndarray) -> np.ndarray:
        # Thin QR and fix deterministic signs per column
        Qm, _ = np.linalg.qr(P, mode="reduced")
        # Enforce sign: make the element with max |.| in each column positive
        for j in range(Qm.shape[1]):
            col = Qm[:, j]
            idx = int(np.argmax(np.abs(col)))
            if col[idx] < 0:
                Qm[:, j] = -col
        return Qm
