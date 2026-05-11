import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Dict, List


class CWHIPZYZTriQROrthExactXYFeatureMap(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑TriQR⊥ + Exact‑XYθ feature map (Q‑agnostic, numerically robust, frame‑explicit XY).

    Structure per layer and qubit q:
    - Single-qubit: RX_q(π/2) → RZ_q(θ_{z1}) → RY_q(θ_y) → RZ_q(θ_{z2}).
      The three angles come from a Tri-QR of three deterministic chirped basis rows.
    - Two-qubit ring edges: RZ_{q+1}(β) → IsingXY(-2 θ_ent) on (q,q+1) → RZ_{q+1}(-β),
      then a small ZZ via MultiRZ(φ_edge) on (q,q+1).
    - All angles are linear functions of x̃ = x - 1/2.

    The construction is data-linear, non-trainable, and works for any number of qubits.

    Args:
        n_qubits (int): Number of qubits.
        use_xy (bool, optional): Enable XY entanglers. Defaults to True.
        use_zz (bool, optional): Enable ZZ interactions. Defaults to True.
        base_theta0 (float, optional): Base XY entangler angle θ0. Defaults to π/4.
        number_conserving (bool, optional): If True, omit RY (θ_y = 0). Defaults to False.
        scale_z1 (float, optional): Multiplicative scale for θ_{z1}. Defaults to 1.0.
        scale_y (float, optional): Multiplicative scale for θ_y. Defaults to 1.0.
        scale_z2 (float, optional): Multiplicative scale for θ_{z2}. Defaults to 1.0.
        scale_beta (float, optional): Multiplicative scale for β (XY azimuth). Defaults to 1.0.
        scale_edge (float, optional): Multiplicative scale for φ_edge (ZZ). Defaults to 1.0.
        scale_theta (float, optional): Multiplicative scale for δθ (XY angle perturbation). Defaults to 1.0.
    """

    def __init__(
        self,
        n_qubits: int,
        use_xy: bool = True,
        use_zz: bool = True,
        base_theta0: float = float(np.pi / 4.0),
        number_conserving: bool = False,
        scale_z1: float = 1.0,
        scale_y: float = 1.0,
        scale_z2: float = 1.0,
        scale_beta: float = 1.0,
        scale_edge: float = 1.0,
        scale_theta: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.use_xy: bool = bool(use_xy)
        self.use_zz: bool = bool(use_zz)
        self.base_theta0: float = float(base_theta0)
        self.number_conserving: bool = bool(number_conserving)
        # per-channel scaling multipliers (kept as knobs if tuning needed)
        self.scale_z1: float = float(scale_z1)
        self.scale_y: float = float(scale_y)
        self.scale_z2: float = float(scale_z2)
        self.scale_beta: float = float(scale_beta)
        self.scale_edge: float = float(scale_edge)
        self.scale_theta: float = float(scale_theta)

        # fixed data dimension
        self.n_features: int = 80
        N = self.n_features

        # deterministic, low-coherence bases (orthonormal rows)
        self.B_z: np.ndarray = self._dct2_matrix(N)   # for z1, z2
        self.B_y: np.ndarray = self._dst2_matrix(N)
        self.B_beta: np.ndarray = self._dct4_matrix(N)
        self.B_e: np.ndarray = self.B_z.T             # DCT-III
        self.B_theta: np.ndarray = self._haar_like_matrix(N)

        # layers so that all 80 features are used
        self.n_layers: int = int(math.ceil(N / max(1, self.n_qubits)))

        # chirp strides (pairwise coprime with 80) and balanced ±1 chirps per layer
        self._chirp_strides: Dict[str, int] = {
            "z1": 3,
            "y": 5,
            "z2": 7,
            "beta": 11,
            "edge": 13,
            "theta": 17,
        }
        self.chirps: Dict[str, List[np.ndarray]] = self._build_chirps(self.n_layers, N, self._chirp_strides)

        # fixed row index offsets (0-based) per channel
        self._row_offsets: Dict[str, int] = {
            "z1": 0,
            "y": 37 % N,
            "z2": 53 % N,
            "beta": 17 % N,
            "edge": 23 % N,
            "theta": 61 % N,
        }

        # small-angle target magnitudes (radians)
        t_z1 = 0.20
        t_y = 0.14
        t_z2 = 0.11
        t_beta = 0.12
        t_edge = 0.11
        t_theta = 0.075

        # worst-case bound ||x̃||_2 ≤ 0.5*sqrt(N) for x∈[0,1]^N, ensures small angles without calibration data
        B = 0.5 * math.sqrt(N)
        inv_2piB = 1.0 / (2.0 * math.pi * B)
        self.c_z1: float = t_z1 * inv_2piB * self.scale_z1
        self.c_y: float = t_y * inv_2piB * self.scale_y
        self.c_z2: float = t_z2 * inv_2piB * self.scale_z2
        self.c_beta: float = t_beta * inv_2piB * self.scale_beta
        self.c_edge: float = t_edge * inv_2piB * self.scale_edge
        self.c_theta: float = t_theta * inv_2piB * self.scale_theta

        # numeric projection safeguards
        self._eps_tol: float = 1e-10
        self._alpha_reg: float = 1e-8
        # fixed deterministic fallback direction (normalized)
        h = self.B_theta[0, :].astype(float)
        nh = float(np.linalg.norm(h))
        self._h_fixed: np.ndarray = h / (nh if nh > 0 else 1.0)

    # ----------------------
    # Orthonormal bases
    # ----------------------
    @staticmethod
    def _dct2_matrix(N: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=float)
        s = math.sqrt(2.0 / N)
        for k in range(N):
            alpha = 1.0 / math.sqrt(2.0) if k == 0 else 1.0
            for n in range(N):
                M[k, n] = alpha * s * math.cos(math.pi * (n + 0.5) * k / N)
        return M

    @staticmethod
    def _dct4_matrix(N: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=float)
        s = math.sqrt(2.0 / N)
        for k in range(N):
            for n in range(N):
                M[k, n] = s * math.cos(math.pi * (n + 0.5) * (k + 0.5) / N)
        return M

    @staticmethod
    def _dst2_matrix(N: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=float)
        s = math.sqrt(2.0 / N)
        for k in range(N):
            for n in range(N):
                M[k, n] = s * math.sin(math.pi * (n + 0.5) * (k + 1) / N)
        return M

    @staticmethod
    def _haar_like_matrix(N: int) -> np.ndarray:
        # Build piecewise-constant rows, then orthonormalize deterministically via QR on transpose
        rows: List[np.ndarray] = []
        # constant row
        rows.append(np.ones(N, dtype=float))
        # step rows at dyadic scales
        for s in [1, 2, 4, 8, 16, 32]:
            m = 2 * s
            for start in range(0, N, m):
                v = np.zeros(N, dtype=float)
                a = start
                b = min(start + s, N)
                c = min(start + m, N)
                if a < b:
                    v[a:b] = 1.0
                if b < c:
                    v[b:c] = -1.0
                if np.any(v != 0.0):
                    rows.append(v)
        # pad with DCT-II style rows to reach N
        k = 1
        while len(rows) < N:
            v = np.array([math.cos(math.pi * (n + 0.5) * k / N) for n in range(N)], dtype=float)
            rows.append(v)
            k += 1
        W0 = np.vstack(rows[:N])  # N x N
        # normalize rows before QR to improve stability
        for i in range(N):
            ni = float(np.linalg.norm(W0[i, :]))
            if ni > 0:
                W0[i, :] /= ni
        # QR on transpose -> orthonormal rows
        Qm, Rm = np.linalg.qr(W0.T)
        W = Qm.T  # N x N
        # enforce deterministic sign: positive diagonal of R on the same QR (use Rm's diag)
        d = np.sign(np.diag(Rm))
        d[d == 0.0] = 1.0
        W = W * d[np.newaxis, :]
        return W

    # ----------------------
    # Chirps and QR helpers
    # ----------------------
    @staticmethod
    def _balanced_chirp(N: int) -> np.ndarray:
        d = np.ones(N, dtype=float)
        d[N // 2 :] = -1.0
        return d

    def _build_chirps(self, n_layers: int, N: int, strides: Dict[str, int]) -> Dict[str, List[np.ndarray]]:
        chirps: Dict[str, List[np.ndarray]] = {k: [] for k in strides.keys()}
        base = self._balanced_chirp(N)
        for l in range(n_layers):
            for ch, s in strides.items():
                shift = (s * l) % N
                chirps[ch].append(np.roll(base, shift))
        return chirps

    @staticmethod
    def _tri_qr(V: np.ndarray) -> np.ndarray:
        # V: (N x 3) -> return U with orthonormal columns (N x 3), deterministic sign
        Qm, Rm = np.linalg.qr(V)
        d = np.sign(np.diag(Rm))
        d[d == 0.0] = 1.0
        return Qm * d  # broadcast over columns

    def _project_orth(self, U: np.ndarray, w: np.ndarray) -> np.ndarray:
        # Project w onto orthogonal complement of span(U) with deterministic tiny regularization
        # U: (N x 3) with orthonormal cols, w: (N,)
        proj = U @ (U.T @ w)
        p = w - proj
        n = float(np.linalg.norm(p))
        if n < self._eps_tol:
            p = p + self._alpha_reg * self._h_fixed
            n = float(np.linalg.norm(p))
            if n < self._eps_tol:
                # final guard
                return self._h_fixed.copy()
        v = p / n
        # sign convention: ensure the index with largest |v_j| is positive
        j = int(np.argmax(np.abs(v)))
        if v[j] < 0:
            v = -v
        return v

    # ----------------------
    # Quantum feature map
    # ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0, 1].
        """
        if self.n_qubits <= 0:
            return

        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] < self.n_features:
            raise ValueError("Input must have at least 80 features")
        x_tilde = x[: self.n_features] - 0.5

        Q = self.n_qubits
        N = self.n_features
        L = self.n_layers

        Bz = self.B_z
        By = self.B_y
        Bb = self.B_beta
        Be = self.B_e
        Bt = self.B_theta
        off = self._row_offsets

        for l in range(L):
            # single-qubit blocks
            for q in range(Q):
                pos = l * Q + q
                theta_z1 = 0.0
                theta_y = 0.0
                theta_z2 = 0.0

                if pos < N:
                    r_z1 = (pos + off["z1"]) % N
                    r_y = (pos + off["y"]) % N
                    r_z2 = (pos + off["z2"]) % N

                    # apply balanced chirps (element-wise multiply by chirp vector)
                    v_z1 = Bz[r_z1, :] * self.chirps["z1"][l]
                    v_y = By[r_y, :] * self.chirps["y"][l]
                    v_z2 = Bz[r_z2, :] * self.chirps["z2"][l]

                    # Tri-QR for orthonormal local axes
                    V = np.stack([v_z1, v_y, v_z2], axis=1)  # (N x 3)
                    U = self._tri_qr(V)
                    u1 = U[:, 0]
                    u2 = U[:, 1]
                    u3 = U[:, 2]

                    theta_z1 = 2.0 * math.pi * self.c_z1 * float(u1 @ x_tilde)
                    theta_y = 0.0 if self.number_conserving else (2.0 * math.pi * self.c_y * float(u2 @ x_tilde))
                    theta_z2 = 2.0 * math.pi * self.c_z2 * float(u3 @ x_tilde)

                    # cache U for two-qubit projections at this position
                    U_local = U
                else:
                    # if no features left, use identity U for projections (no effect)
                    U_local = np.zeros((N, 3), dtype=float)

                # Single-qubit ZYZ with RX pre-rotation
                qml.RX(phi=np.pi / 2.0, wires=q)
                qml.RZ(phi=theta_z1, wires=q)
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z2, wires=q)

            # ring entanglers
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

                        # reconstruct U for this pos to project two-qubit rows
                        r_z1 = (pos + off["z1"]) % N
                        r_y = (pos + off["y"]) % N
                        r_z2 = (pos + off["z2"]) % N
                        v_z1 = Bz[r_z1, :] * self.chirps["z1"][l]
                        v_y = By[r_y, :] * self.chirps["y"][l]
                        v_z2 = Bz[r_z2, :] * self.chirps["z2"][l]
                        U = self._tri_qr(np.stack([v_z1, v_y, v_z2], axis=1))

                        w_beta = Bb[r_beta, :] * self.chirps["beta"][l]
                        w_theta = Bt[r_theta, :] * self.chirps["theta"][l]
                        w_edge = Be[r_edge, :] * self.chirps["edge"][l]

                        v_beta_orth = self._project_orth(U, w_beta)
                        v_theta_orth = self._project_orth(U, w_theta)
                        v_edge_orth = self._project_orth(U, w_edge)

                        beta = 2.0 * math.pi * self.c_beta * float(v_beta_orth @ x_tilde)
                        delta_theta = 2.0 * math.pi * self.c_theta * float(v_theta_orth @ x_tilde)
                        phi_edge = 2.0 * math.pi * self.c_edge * float(v_edge_orth @ x_tilde)

                    if self.use_xy:
                        theta_ent = self.base_theta0 + delta_theta
                        # exact XY with explicit Z wrappers on target q2
                        qml.RZ(phi=beta, wires=q2)
                        qml.IsingXY(phi=-2.0 * theta_ent, wires=[q, q2])
                        qml.RZ(phi=-beta, wires=q2)

                    if self.use_zz:
                        qml.MultiRZ(theta=phi_edge, wires=[q, q2])
