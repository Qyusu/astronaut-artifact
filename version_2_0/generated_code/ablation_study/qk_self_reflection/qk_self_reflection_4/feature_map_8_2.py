import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List


class CWHIP_ZYZ_QR6_HThetaFeatureMap(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑QR6‑Hθ (Haar‑Modulated XY, Column‑Chirps, MAD Scales).

    - Per-qubit local block: RX(pi/2) -> RZ(theta_z1) -> RY(theta_y) -> RZ(theta_z2)
    - Ring entanglers: Haar-modulated XY with azimuth beta wrappers and ZZ phase.
    - QR6 per logical position to create 6 orthonormal projection directions.
    - Q-agnostic tiling of 80-D features across any number of qubits.

    Args:
        n_qubits (int): number of qubits
        reps (int, optional): number of repetitions of the whole layered template. Defaults to 1.
        ent_base (float, optional): base XY angle (theta0). Defaults to np.pi/4.
        t_z1 (float, optional): target small angle bound for z1. Defaults to 0.20.
        t_y (float, optional): target small angle bound for y. Defaults to 0.14.
        t_z2 (float, optional): target small angle bound for z2. Defaults to 0.11.
        t_beta (float, optional): target small angle bound for beta. Defaults to 0.12.
        t_e (float, optional): target small angle bound for ZZ edge. Defaults to 0.11.
        t_theta (float, optional): target small angle bound for XY modulation. Defaults to 0.08.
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
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.reps: int = int(max(1, reps))
        self.ent_base: float = float(ent_base)

        # input dimensionality (PCA to 80)
        self.d: int = 80

        # target bounds
        self.t_z1: float = float(t_z1)
        self.t_y: float = float(t_y)
        self.t_z2: float = float(t_z2)
        self.t_beta: float = float(t_beta)
        self.t_e: float = float(t_e)
        self.t_theta: float = float(t_theta)

        # Conservative scale coefficients using |u^T x~| <= 0.5 * sqrt(d)
        p_bound = 0.5 * np.sqrt(self.d)
        two_pi = 2.0 * np.pi
        self.c_z1: float = self.t_z1 / (two_pi * p_bound)
        self.c_y: float = self.t_y / (two_pi * p_bound)
        self.c_z2: float = self.t_z2 / (two_pi * p_bound)
        self.c_beta: float = self.t_beta / (two_pi * p_bound)
        self.c_e: float = self.t_e / (two_pi * p_bound)
        self.c_theta: float = self.t_theta / (two_pi * p_bound)

        # Precompute orthonormal bases (deterministic)
        self.B_dct2: np.ndarray = self._dct2_matrix(self.d)
        self.B_dst2: np.ndarray = self._dst2_matrix(self.d)
        self.B_dct4: np.ndarray = self._dct4_matrix(self.d)
        self.B_dct3: np.ndarray = self.B_dct2.T  # orthonormal DCT-III
        self.B_haar: np.ndarray = self._haar_matrix(self.d)

        # Channel-to-basis mapping
        self.B_z = self.B_dct2
        self.B_y = self.B_dst2
        self.B_z2 = self.B_dct2
        self.B_beta = self.B_dct4
        self.B_e = self.B_dct3
        self.B_theta = self.B_haar

        # Balanced base chirp (+1 for first half, -1 for second half)
        self._base_chirp: np.ndarray = np.concatenate([np.ones(self.d), -np.ones(self.d)])[: self.d]

        # Coprime circular shift steps per channel (mod 80)
        self._chirp_steps = {
            "z1": 1,
            "y": 3,
            "z2": 7,
            "beta": 9,
            "e": 11,
            "theta": 13,
        }

        # Row offsets (0-based) for deterministic row selection per channel
        self._row_offsets = {
            "z1": 0,
            "y": 37 % self.d,
            "z2": 53 % self.d,
            "beta": 17 % self.d,
            "e": 23 % self.d,
            "theta": 61 % self.d,
        }

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit implementing the C‑WHIP‑ZYZ‑QR6‑Hθ feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        assert x.ndim == 1 and x.shape[0] == self.d, "Input x must be shape (80,)"
        x_tilde = x.astype(float) - 0.5

        Q = self.n_qubits
        L = int(np.ceil(self.d / Q))  # enough layers to cover all 80 positions

        two_pi = 2.0 * np.pi

        for _ in range(self.reps):
            for ell in range(L):
                # Layer-specific chirps (balanced ±1, circularly shifted deterministically)
                d_z = self._chirp_for_layer(ell, self._chirp_steps["z1"])
                d_y = self._chirp_for_layer(ell, self._chirp_steps["y"])
                d_z2 = self._chirp_for_layer(ell, self._chirp_steps["z2"])
                d_beta = self._chirp_for_layer(ell, self._chirp_steps["beta"])
                d_e = self._chirp_for_layer(ell, self._chirp_steps["e"])
                d_theta = self._chirp_for_layer(ell, self._chirp_steps["theta"])

                # Precompute per-qubit angles for this layer
                theta_z1 = np.zeros(Q)
                theta_y = np.zeros(Q)
                theta_z2 = np.zeros(Q)
                beta = np.zeros(Q)
                phi_edge = np.zeros(Q)
                delta_theta = np.zeros(Q)

                for q in range(Q):
                    # Q-agnostic cyclic tiling across 80 logical positions
                    pos = ((ell * Q) + q) % self.d  # 0-based logical position 0..79

                    r_z = (pos + self._row_offsets["z1"]) % self.d
                    r_y = (pos + self._row_offsets["y"]) % self.d
                    r_z2 = (pos + self._row_offsets["z2"]) % self.d
                    r_b = (pos + self._row_offsets["beta"]) % self.d
                    r_e = (pos + self._row_offsets["e"]) % self.d
                    r_t = (pos + self._row_offsets["theta"]) % self.d

                    # Raw vectors for QR6 (rows from chirped bases)
                    v_z1 = d_z[r_z] * self.B_z[r_z, :]
                    v_y = d_y[r_y] * self.B_y[r_y, :]
                    v_z2 = d_z2[r_z2] * self.B_z2[r_z2, :]
                    v_b = d_beta[r_b] * self.B_beta[r_b, :]
                    v_e = d_e[r_e] * self.B_e[r_e, :]
                    v_t = d_theta[r_t] * self.B_theta[r_t, :]

                    P = np.stack([v_z1, v_y, v_z2, v_b, v_e, v_t], axis=1)  # (80,6)
                    U = self._deterministic_qr(P)  # (80,6), orthonormal columns

                    # Linear projections
                    p1 = float(U[:, 0].T @ x_tilde)
                    p2 = float(U[:, 1].T @ x_tilde)
                    p3 = float(U[:, 2].T @ x_tilde)
                    p4 = float(U[:, 3].T @ x_tilde)
                    p5 = float(U[:, 4].T @ x_tilde)
                    p6 = float(U[:, 5].T @ x_tilde)

                    # Angles (strictly linear in x)
                    theta_z1[q] = two_pi * self.c_z1 * p1
                    theta_y[q] = two_pi * self.c_y * p2
                    theta_z2[q] = two_pi * self.c_z2 * p3
                    beta[q] = two_pi * self.c_beta * p4
                    phi_edge[q] = two_pi * self.c_e * p5
                    delta_theta[q] = two_pi * self.c_theta * p6

                # Local single-qubit blocks per wire
                for q in range(Q):
                    qml.RX(phi=np.pi / 2.0, wires=q)
                    if theta_z1[q] != 0.0:
                        qml.RZ(phi=theta_z1[q], wires=q)
                    if theta_y[q] != 0.0:
                        qml.RY(phi=theta_y[q], wires=q)
                    if theta_z2[q] != 0.0:
                        qml.RZ(phi=theta_z2[q], wires=q)

                # Ring entanglers (nearest-neighbour cyclic)
                for q in range(Q):
                    qp = (q + 1) % Q

                    # Haar-modulated XY with azimuth wrappers
                    theta_ent = self.ent_base + delta_theta[q]
                    if beta[q] != 0.0:
                        qml.RZ(phi=beta[q], wires=qp)
                    # IsingXY: exp(i * phi/4 * (XX+YY)); set phi = -2*theta_ent to match exp(-i theta/2 ...)
                    qml.IsingXY(phi=-2.0 * theta_ent, wires=[q, qp])
                    if beta[q] != 0.0:
                        qml.RZ(phi=-beta[q], wires=qp)

                    # Edge ZZ phase
                    if phi_edge[q] != 0.0:
                        qml.IsingZZ(phi=phi_edge[q], wires=[q, qp])

    # ------------------ helpers ------------------
    @staticmethod
    def _dct2_matrix(n: int) -> np.ndarray:
        # Orthonormal DCT-II matrix (rows k=0..n-1)
        k = np.arange(n)[:, None]
        m = np.arange(n)[None, :]
        M = np.cos((np.pi / n) * (m + 0.5) * k)
        M[0, :] *= np.sqrt(1.0 / n)
        M[1:, :] *= np.sqrt(2.0 / n)
        return M

    @staticmethod
    def _dst2_matrix(n: int) -> np.ndarray:
        # Orthonormal DST-II matrix (rows k=0..n-1)
        k = np.arange(n)[:, None]
        m = np.arange(n)[None, :]
        M = np.sin((np.pi / n) * (m + 0.5) * (k + 1.0))
        M *= np.sqrt(2.0 / n)
        return M

    @staticmethod
    def _dct4_matrix(n: int) -> np.ndarray:
        # Orthonormal DCT-IV (self-inverse, orthogonal)
        k = np.arange(n)[:, None]
        m = np.arange(n)[None, :]
        M = np.cos((np.pi / n) * (m + 0.5) * (k + 0.5))
        M *= np.sqrt(2.0 / n)
        return M

    def _chirp_for_layer(self, ell: int, step: int) -> np.ndarray:
        # Deterministic circular shift of the balanced base chirp
        shift = (ell * step) % self.d
        return np.roll(self._base_chirp, shift)

    @staticmethod
    def _deterministic_qr(P: np.ndarray) -> np.ndarray:
        # Numerically stable thin QR and deterministic column sign convention
        Qm, _ = np.linalg.qr(P, mode="reduced")
        for j in range(Qm.shape[1]):
            col = Qm[:, j]
            idx = int(np.argmax(np.abs(col)))
            if col[idx] < 0:
                Qm[:, j] = -col
        return Qm

    @staticmethod
    def _haar_matrix(n: int) -> np.ndarray:
        # Orthonormal Haar-like basis for arbitrary n via recursive balanced partitions
        H = np.zeros((n, n))
        # scaling (DC) vector
        H[0, :] = 1.0 / np.sqrt(n)
        idx = 1

        def build(indices: List[int]):
            nonlocal idx
            L = len(indices)
            if L <= 1:
                return
            nL = L // 2
            nR = L - nL
            left = indices[:nL]
            right = indices[nL:]
            # piecewise constant wavelet with zero mean and unit norm
            a = np.sqrt(nR / (L * nL))
            b = np.sqrt(nL / (L * nR))
            row = np.zeros(n)
            row[left] = a
            row[right] = -b
            H[idx, :] = row
            idx += 1
            build(left)
            build(right)

        build(list(range(n)))
        return H
