import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, Dict


class CWHIPZYZTriQRExactXYFeatureMap(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑TriQR+Exact‑XY (Column‑Chirps + RMS Scales + EdgeZZ).

    - Single-qubit local block: RX(pi/2) -> RZ(theta_z1) -> RY(theta_y) -> RZ(theta_z2)
    - Tri-QR orthonormalization for the three single-qubit directions per logical position
    - Exact XY entangler realized via IsingXY with Z wrappers: RZ(beta) · IsingXY(-2*theta_xy) · RZ(-beta)
    - Additional small ZZ phase on each edge
    - Angles are linear in centered input x_tilde = x - 0.5 (fixed, non-trainable)

    Args:
        n_qubits (int): number of qubits (works for any n)
        theta_xy (float, optional): XY entangling angle (theta0). Default: pi/4.
        t_targets (Tuple[float, float, float, float, float], optional): per-channel target RMS angles
            in radians for (z1, y, z2, beta, edge). Default: (0.20, 0.14, 0.11, 0.12, 0.11).
    """

    _N_FEATURES: int = 80

    # Deterministic chirp specification (balanced ±1, block alternation + circular shifts)
    _CH_BASE_SHIFTS: Dict[str, int] = {
        "z": 0,      # used for z1 and z2 channels
        "y": 17,
        "beta": 11,
        "edge": 23,
    }
    _CH_LAYER_INC: int = 13  # coprime with 80

    _QR_TOL: float = 1e-10

    def __init__(
        self,
        n_qubits: int,
        theta_xy: float = np.pi / 4.0,
        t_targets: Optional[Tuple[float, float, float, float, float]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta_xy: float = float(theta_xy)

        # Default target angles (stable small-angle regime)
        if t_targets is None:
            t_targets = (0.20, 0.14, 0.11, 0.12, 0.11)
        self.t_targets: Tuple[float, float, float, float, float] = tuple(float(t) for t in t_targets)

        # Fixed RMS reference for centered Uniform[0,1]: sigma_ref = 1/sqrt(12)
        sigma_ref = 1.0 / np.sqrt(12.0)
        tz1, ty, tz2, tb, te = self.t_targets
        # c_a = t_a / (2π σ_ref)
        self._c: Dict[str, float] = {
            "z1": float(tz1 / (2.0 * np.pi * sigma_ref)),
            "y": float(ty / (2.0 * np.pi * sigma_ref)),
            "z2": float(tz2 / (2.0 * np.pi * sigma_ref)),
            "beta": float(tb / (2.0 * np.pi * sigma_ref)),
            "edge": float(te / (2.0 * np.pi * sigma_ref)),
        }

        # Precompute orthonormal bases (80x80)
        self._Bz = self._dct2(self._N_FEATURES)     # DCT-II (orthonormal)
        self._By = self._dst2(self._N_FEATURES)     # DST-II (orthonormal)
        self._Bbeta = self._dct4(self._N_FEATURES)  # DCT-IV (orthonormal)
        self._Be = self._Bz.T                       # DCT-III (orthonormal)

    # -------- Orthonormal bases --------
    @staticmethod
    def _dct2(n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        M = np.cos(np.pi / n * (j + 0.5) * k)
        M *= np.sqrt(2.0 / n)
        M[0, :] *= 1.0 / np.sqrt(2.0)
        return M

    @staticmethod
    def _dct4(n: int) -> np.ndarray:
        k = (np.arange(n) + 0.5)[:, None]
        j = (np.arange(n) + 0.5)[None, :]
        M = np.cos(np.pi / n * j * k)
        M *= np.sqrt(2.0 / n)
        return M

    @staticmethod
    def _dst2(n: int) -> np.ndarray:
        k = (np.arange(n) + 1)[:, None]
        j = (np.arange(n) + 0.5)[None, :]
        M = np.sin(np.pi / n * j * k)
        M *= np.sqrt(2.0 / n)
        return M

    # -------- Chirp utilities --------
    @staticmethod
    def _circ_shift(v: np.ndarray, s: int) -> np.ndarray:
        s = s % v.size
        if s == 0:
            return v
        return np.concatenate([v[-s:], v[:-s]])

    def _chirp(self, channel: str, layer_idx: int) -> np.ndarray:
        # Balanced base pattern: +1 (40), -1 (40), then deterministic circular shift
        base = np.ones(self._N_FEATURES, dtype=float)
        base[40:] = -1.0
        shift = self._CH_BASE_SHIFTS[channel] + layer_idx * self._CH_LAYER_INC
        return self._circ_shift(base, shift)

    # -------- Tri-QR with sign convention --------
    def _tri_qr(self, V3: np.ndarray) -> np.ndarray:
        # V3 shape: (80,3)
        try:
            Q, _ = np.linalg.qr(V3, mode='reduced')
        except Exception:
            # stable Gram-Schmidt fallback
            Q = np.zeros_like(V3)
            for i in range(3):
                v = V3[:, i].copy()
                if i > 0:
                    v = v - Q[:, :i] @ (Q[:, :i].T @ v)
                nrm = np.linalg.norm(v)
                if nrm < self._QR_TOL:
                    # fallback to standard basis direction away from previous columns
                    e = np.zeros(self._N_FEATURES)
                    e[(7 * (i + 1)) % self._N_FEATURES] = 1.0
                    v = e
                    if i > 0:
                        v = v - Q[:, :i] @ (Q[:, :i].T @ v)
                    nrm = np.linalg.norm(v)
                Q[:, i] = v / max(nrm, 1.0)
        # enforce deterministic sign: first non-near-zero entry is positive
        U = Q.copy()
        for i in range(3):
            col = U[:, i]
            nz = np.where(np.abs(col) > self._QR_TOL)[0]
            if nz.size > 0 and col[nz[0]] < 0:
                U[:, i] = -col
        return U

    # -------- Main feature map circuit --------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the Tri‑QR+Exact‑XY feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float)
        assert x.shape[0] == self._N_FEATURES, "Input must be 80-dimensional"
        x_tilde = x - 0.5

        Q = self.n_qubits
        L = int(np.ceil(self._N_FEATURES / Q))

        for ell in range(L):
            # chirps this layer
            d_z = self._chirp("z", layer_idx=ell)
            d_y = self._chirp("y", layer_idx=ell)
            d_b = self._chirp("beta", layer_idx=ell)
            d_e = self._chirp("edge", layer_idx=ell)

            # store two-qubit parameters per qubit for this layer
            betas = np.zeros(Q, dtype=float)
            phis = np.zeros(Q, dtype=float)

            # local blocks
            for q in range(Q):
                pos = ell * Q + q  # logical position

                if pos < self._N_FEATURES:
                    # row indices (0-based)
                    rz1 = pos % self._N_FEATURES
                    ry = (pos + 37) % self._N_FEATURES
                    rz2 = (pos + 53) % self._N_FEATURES
                    rbeta = (pos + 17) % self._N_FEATURES
                    re = (pos + 23) % self._N_FEATURES

                    # Tri-QR rows
                    v1 = d_z[rz1] * self._Bz[rz1, :]
                    v2 = d_y[ry] * self._By[ry, :]
                    v3 = d_z[rz2] * self._Bz[rz2, :]
                    V3 = np.stack([v1, v2, v3], axis=1)
                    U3 = self._tri_qr(V3)
                    u1, u2, u3 = U3[:, 0], U3[:, 1], U3[:, 2]

                    # two-qubit raw rows
                    w_beta = d_b[rbeta] * self._Bbeta[rbeta, :]
                    w_edge = d_e[re] * self._Be[re, :]

                    # linear angles
                    theta_z1 = 2.0 * np.pi * self._c["z1"] * float(u1 @ x_tilde)
                    theta_y = 2.0 * np.pi * self._c["y"] * float(u2 @ x_tilde)
                    theta_z2 = 2.0 * np.pi * self._c["z2"] * float(u3 @ x_tilde)
                    beta = 2.0 * np.pi * self._c["beta"] * float(w_beta @ x_tilde)
                    phi_edge = 2.0 * np.pi * self._c["edge"] * float(w_edge @ x_tilde)
                else:
                    # positions beyond 80 -> zero rows (angles = 0)
                    theta_z1 = 0.0
                    theta_y = 0.0
                    theta_z2 = 0.0
                    beta = 0.0
                    phi_edge = 0.0

                betas[q] = beta
                phis[q] = phi_edge

                # Local single-qubit block
                qml.RX(phi=np.pi / 2.0, wires=q)
                qml.RZ(phi=theta_z1, wires=q)
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z2, wires=q)

            # XY ring with Z-wrappers and ZZ phases
            for q in range(Q):
                q2 = (q + 1) % Q
                qml.RZ(phi=betas[q], wires=q2)
                qml.IsingXY(phi=-2.0 * self.theta_xy, wires=[q, q2])
                qml.RZ(phi=-betas[q], wires=q2)
                qml.IsingZZ(phi=phis[q], wires=[q, q2])
