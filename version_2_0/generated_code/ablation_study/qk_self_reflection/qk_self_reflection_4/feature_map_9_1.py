import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Dict, List, Tuple


class CWHIPZYZTriQRExactXYFeatureMap(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑TriQR + Exact‑XYθ (Column‑Chirps, Independent z2 Chirp, MAD Scales) — refined.

    This feature map implements a linear data embedding following the provided design:
    - Per-qubit single-qubit block RX(π/2) · RZ(θ_{z1}) · RY(θ_y) · RZ(θ_{z2}) where the three angles
      arise from a Tri-QR orthonormalization of three deterministic chirped basis rows (fixed, x-independent).
    - Ring entanglers per layer: RZ(β) wrapper on the target qubit, exact IsingXY for (XX+YY),
      followed by RZ(−β), and a small ZZ via MultiRZ.
    - All angle maps are strictly linear in x̃ = x − 0.5.

    Defaults are chosen to operate in the small-angle regime with robust scales.

    Args:
        n_qubits (int): Number of qubits (works for any number; evaluation target Q=10).
        use_xy (bool, optional): Enable XY entanglers. Defaults to True.
        use_zz (bool, optional): Enable ZZ interactions on ring edges. Defaults to True.
        base_theta0 (float, optional): Base XY entangler angle θ0. Defaults to π/4.
        scale_z1 (float, optional): Multiplicative scale for θ_{z1}. Defaults to 1.0.
        scale_y (float, optional): Multiplicative scale for θ_y. Defaults to 1.0.
        scale_z2 (float, optional): Multiplicative scale for θ_{z2}. Defaults to 1.0.
        scale_beta (float, optional): Multiplicative scale for β (XY azimuth). Defaults to 1.0.
        scale_edge (float, optional): Multiplicative scale for φ_edge (ZZ strength). Defaults to 1.0.
        scale_theta (float, optional): Multiplicative scale for δθ (XY angle perturbation). Defaults to 1.0.
    """

    def __init__(
        self,
        n_qubits: int,
        use_xy: bool = True,
        use_zz: bool = True,
        base_theta0: float = np.pi / 4.0,
        scale_z1: float = 1.0,
        scale_y: float = 1.0,
        scale_z2: float = 1.0,
        scale_beta: float = 1.0,
        scale_edge: float = 1.0,
        scale_theta: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.use_xy: bool = use_xy
        self.use_zz: bool = use_zz
        self.base_theta0: float = float(base_theta0)
        # scaling multipliers per channel
        self.scale_z1: float = float(scale_z1)
        self.scale_y: float = float(scale_y)
        self.scale_z2: float = float(scale_z2)
        self.scale_beta: float = float(scale_beta)
        self.scale_edge: float = float(scale_edge)
        self.scale_theta: float = float(scale_theta)

        # fixed dataset dimensionality (PCA to 80 dims)
        self.n_features: int = 80

        # deterministic low-coherence orthonormal bases (80x80)
        N = self.n_features
        self.B_z: np.ndarray = self._dct2_matrix(N)   # for z1 and z2
        self.B_y: np.ndarray = self._dst2_matrix(N)
        self.B_beta: np.ndarray = self._dct4_matrix(N)
        self.B_e: np.ndarray = self.B_z.T              # DCT-III
        self.B_theta: np.ndarray = self._dst4_matrix(N)

        # ring layering
        self.n_layers: int = int(math.ceil(self.n_features / self.n_qubits)) if self.n_qubits > 0 else 0

        # balanced chirp base (+1 for first half, −1 for second half), circularly shifted per layer
        # strides are pairwise coprime with 80 to decorrelate layers/channels
        self._chirp_strides: Dict[str, int] = {
            "z1": 3,
            "y": 5,
            "z2": 7,
            "beta": 11,
            "edge": 13,
            "theta": 17,
        }
        self.chirps: Dict[str, List[np.ndarray]] = self._build_chirps(self.n_layers, N, self._chirp_strides)

        # target small angles (t_a); choose c_a via worst-case bound ||x̃||_2 ≤ 0.5*sqrt(N)
        B = 0.5 * math.sqrt(N)
        # t-values per channel (radians)
        t_z1 = 0.20
        t_y = 0.14
        t_z2 = 0.11
        t_beta = 0.12
        t_edge = 0.11
        t_theta = 0.08  # chosen to keep |δθ| well below θ0/6 ≈ 0.1309

        # coefficients: θ = 2π c (w^T x̃); c = t / (2π B)
        inv_2piB = 1.0 / (2.0 * math.pi * B)
        self.c_z1: float = t_z1 * inv_2piB * self.scale_z1
        self.c_y: float = t_y * inv_2piB * self.scale_y
        self.c_z2: float = t_z2 * inv_2piB * self.scale_z2
        self.c_beta: float = t_beta * inv_2piB * self.scale_beta
        self.c_edge: float = t_edge * inv_2piB * self.scale_edge
        self.c_theta: float = t_theta * inv_2piB * self.scale_theta

        # fixed row index offsets (0-based) for channels
        self._row_offsets: Dict[str, int] = {
            "z1": 0,
            "y": 37 % N,
            "z2": 53 % N,
            "beta": 17 % N,
            "edge": 23 % N,
            "theta": 61 % N,
        }

    # ----------------------
    # Linear-algebra helpers
    # ----------------------
    @staticmethod
    def _dct2_matrix(N: int) -> np.ndarray:
        """Orthonormal DCT-II (NxN)."""
        M = np.zeros((N, N), dtype=float)
        factor = math.sqrt(2.0 / N)
        for k in range(N):
            alpha = 1.0 / math.sqrt(2.0) if k == 0 else 1.0
            for n in range(N):
                M[k, n] = alpha * factor * math.cos(math.pi * (n + 0.5) * k / N)
        return M

    @staticmethod
    def _dct4_matrix(N: int) -> np.ndarray:
        """Orthonormal DCT-IV (NxN)."""
        M = np.zeros((N, N), dtype=float)
        factor = math.sqrt(2.0 / N)
        for k in range(N):
            for n in range(N):
                M[k, n] = factor * math.cos(math.pi * (n + 0.5) * (k + 0.5) / N)
        return M

    @staticmethod
    def _dst2_matrix(N: int) -> np.ndarray:
        """Orthonormal DST-II (NxN)."""
        M = np.zeros((N, N), dtype=float)
        factor = math.sqrt(2.0 / N)
        for k in range(N):
            for n in range(N):
                M[k, n] = factor * math.sin(math.pi * (n + 0.5) * (k + 1) / N)
        return M

    @staticmethod
    def _dst4_matrix(N: int) -> np.ndarray:
        """Orthonormal DST-IV (NxN)."""
        M = np.zeros((N, N), dtype=float)
        factor = math.sqrt(2.0 / N)
        for k in range(N):
            for n in range(N):
                M[k, n] = factor * math.sin(math.pi * (n + 0.5) * (k + 0.5) / N)
        return M

    @staticmethod
    def _balanced_chirp(N: int) -> np.ndarray:
        """Deterministic balanced ±1 vector of length N (as balanced as possible for odd N)."""
        half = N // 2
        d = np.ones(N, dtype=float)
        d[half:] = -1.0
        return d

    def _build_chirps(
        self, n_layers: int, N: int, strides: Dict[str, int]
    ) -> Dict[str, List[np.ndarray]]:
        chirps: Dict[str, List[np.ndarray]] = {k: [] for k in strides.keys()}
        base = self._balanced_chirp(N)
        for l in range(n_layers):
            for ch, s in strides.items():
                shift = (s * l) % N
                chirps[ch].append(np.roll(base, shift))
        return chirps

    @staticmethod
    def _tri_qr(u_cols: np.ndarray) -> np.ndarray:
        """QR on an (N x 3) matrix returning N x 3 with orthonormal columns.
        Ensures positive diagonal of R for determinism.
        """
        # u_cols expected shape (N, 3)
        Qm, Rm = np.linalg.qr(u_cols)
        diag = np.sign(np.diag(Rm))
        diag[diag == 0.0] = 1.0
        Qm = Qm * diag  # broadcast on columns
        return Qm

    # ----------------------
    # Quantum feature map
    # ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map using the provided idea.

        Args:
            x (np.ndarray): input data shape is (80,). Values are in [0, 1].
        """
        if self.n_qubits <= 0:
            return

        # centered input
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] >= self.n_features, "Input must have at least 80 features"
        x_tilde = x[: self.n_features] - 0.5

        Q = self.n_qubits
        N = self.n_features
        L = self.n_layers

        # convenience references
        Bz = self.B_z
        By = self.B_y
        Bbeta = self.B_beta
        Be = self.B_e
        Btheta = self.B_theta
        off = self._row_offsets

        # per-layer single-qubit blocks
        for l in range(L):
            for q in range(Q):
                pos = l * Q + q

                # default angles to zero if pos exceeds feature length
                theta_z1 = 0.0
                theta_y = 0.0
                theta_z2 = 0.0

                if pos < N:
                    r_z1 = (pos + off["z1"]) % N
                    r_y = (pos + off["y"]) % N
                    r_z2 = (pos + off["z2"]) % N

                    # chirped rows (sign flip per selected row)
                    v_z1 = self.chirps["z1"][l][r_z1] * Bz[r_z1, :]
                    v_y = self.chirps["y"][l][r_y] * By[r_y, :]
                    v_z2 = self.chirps["z2"][l][r_z2] * Bz[r_z2, :]

                    # Tri-QR to get three orthonormal, deterministic directions
                    V = np.stack([v_z1, v_y, v_z2], axis=1)  # (N, 3)
                    U = self._tri_qr(V)
                    u1 = U[:, 0]
                    u2 = U[:, 1]
                    u3 = U[:, 2]

                    theta_z1 = 2.0 * math.pi * self.c_z1 * float(u1 @ x_tilde)
                    theta_y = 2.0 * math.pi * self.c_y * float(u2 @ x_tilde)
                    theta_z2 = 2.0 * math.pi * self.c_z2 * float(u3 @ x_tilde)

                # Single-qubit ZYZ with RX(π/2) pre-rotation
                qml.RX(phi=np.pi / 2.0, wires=q)
                qml.RZ(phi=theta_z1, wires=q)
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z2, wires=q)

            # entanglers on ring edges for this layer
            if Q >= 2 and (self.use_xy or self.use_zz):
                for q in range(Q):
                    q2 = (q + 1) % Q
                    pos = l * Q + q

                    beta = 0.0
                    delta_theta = 0.0
                    phi_edge = 0.0

                    if pos < N:
                        r_beta = (pos + off["beta"]) % N
                        r_theta = (pos + off["theta"]) % N
                        r_edge = (pos + off["edge"]) % N

                        v_beta = self.chirps["beta"][l][r_beta] * Bbeta[r_beta, :]
                        v_theta = self.chirps["theta"][l][r_theta] * Btheta[r_theta, :]
                        v_edge = self.chirps["edge"][l][r_edge] * Be[r_edge, :]

                        beta = 2.0 * math.pi * self.c_beta * float(v_beta @ x_tilde)
                        delta_theta = 2.0 * math.pi * self.c_theta * float(v_theta @ x_tilde)
                        phi_edge = 2.0 * math.pi * self.c_edge * float(v_edge @ x_tilde)

                    # exact XY entangler with Z wrappers (on target q2)
                    if self.use_xy:
                        theta_ent = self.base_theta0 + delta_theta
                        # IsingXY(phi) implements exp(i * phi/4 * (XX + YY))
                        # We need exp(-i * theta_ent/2 * (XX + YY)) => set phi = -2 * theta_ent
                        qml.RZ(phi=beta, wires=q2)
                        qml.IsingXY(phi=-2.0 * theta_ent, wires=[q, q2])
                        qml.RZ(phi=-beta, wires=q2)

                    # small ZZ interaction
                    if self.use_zz:
                        qml.MultiRZ(theta=phi_edge, wires=[q, q2])
