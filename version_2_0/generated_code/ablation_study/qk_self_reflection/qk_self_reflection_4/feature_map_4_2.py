import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple


class CWHIPDCSRmixXYEdgeZZFeatureMap(BaseFeatureMap):
    """C‑WHIP‑DCS‑Rmix‑XY+EdgeZZ feature map (Q-agnostic, deterministic, non-trainable).

    Two-axis DCT/DST projections with layer-rotated orthogonal mixer, balanced chirps,
    whitening + conservative global scaling via max-angle bound, XY(β, θ) ring entanglers,
    and data-dependent ZZ edge phases. All preprocessing is deterministic.

    Args:
        n_qubits (int): number of qubits Q (circuit adapts to any Q >= 1).
        theta_target (float, optional): per-axis maximum target angle bound (rad) for single-qubit encodings.
        theta_ring (float, optional): XY(β, θ) ring entangler strength θ (rad).
        theta_skip (float, optional): XY(β, θ) skip entangler strength θ (rad).
        use_skip_xy (bool, optional): include skip-distance XY ring if True.
        beta0 (float, optional): base phase for XY β schedule.
        beta_skip_offset (float, optional): additional β offset for skip ring.
        mixer_seed (int, optional): seed for deterministic orthogonal mixer R via QR.
        training_data (Optional[np.ndarray], optional): reference set (N, 80) in [0,1] to compute whitening and scales.
    """

    INPUT_DIM: int = 80

    def __init__(
        self,
        n_qubits: int,
        theta_target: float = np.pi / 3.0,
        theta_ring: float = np.pi / 4.0,
        theta_skip: float = np.pi / 8.0,
        use_skip_xy: bool = True,
        beta0: float = 0.0,
        beta_skip_offset: float = np.pi / 7.0,
        mixer_seed: int = 4123,
        training_data: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.D: int = int(self.INPUT_DIM)
        self.Q: int = int(n_qubits)
        self.L: int = int(np.ceil(self.D / self.Q))

        # encoding/entanglement params
        self.theta_target: float = float(theta_target)
        self.theta_ring: float = float(theta_ring)
        self.theta_skip: float = float(theta_skip)
        self.use_skip_xy: bool = bool(use_skip_xy)
        self.beta0: float = float(beta0)
        self.beta_skip_offset: float = float(beta_skip_offset)
        self.mixer_seed: int = int(mixer_seed)

        # pre-RX angle cycle per layer
        self._alpha_cycle = (np.pi / 3.0, np.pi / 2.0, 2.0 * np.pi / 3.0)

        # row scheduling offsets (coprime to promote coverage/diversity)
        self._off_z = 0
        self._off_y = 37 % self.D
        self._off_e = 53 % self.D

        # bases
        self.B_z: np.ndarray = self._dct2_ortho(self.D)
        self.B_y: np.ndarray = self._dst2_ortho(self.D)
        self.B_e: np.ndarray = self._dct3_from_dct2(self.B_z)

        # deterministic orthogonal mixer R via QR of seeded random matrix
        self.R: np.ndarray = self._build_orthogonal_mixer(self.D, seed=self.mixer_seed)
        self.R_powers: Tuple[np.ndarray, ...] = self._precompute_R_powers(self.L)

        # balanced chirps per layer
        self.chirps: Tuple[np.ndarray, ...] = tuple(self._chirp_diag(l) for l in range(self.L))

        # row maps
        self.rows_z, self.rows_y, self.rows_e = self._build_row_maps()

        # whiteners from reference data (deterministic)
        self.mu_ref, self.w_diag = self._compute_whitener(training_data)
        self.scale_s: float = 1.0  # global scalar kept at 1.0; bound is enforced via c_*

        # precompute projection rows P_a[l, q, :]
        self.P_z, self.P_y, self.P_e = self._build_projection_rows()

        # compute deterministic scales via max-angle bound over reference set
        self.c_z, self.c_y, self.c_e = self._compute_scales(training_data)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x.shape[0] != self.D:
            raise ValueError(f"Expected x shape ({self.D},), got {x.shape}.")

        # whitened, centered, scaled input x̂
        x_hat = (x.astype(np.float64, copy=False) - self.mu_ref) * self.w_diag * self.scale_s

        for l in range(self.L):
            alpha_l = self._alpha_cycle[l % len(self._alpha_cycle)]

            # single-qubit encodings and collect ZZ phases
            phi_edges = np.empty(self.Q, dtype=np.float64)
            for q in range(self.Q):
                dot_z = float(np.dot(self.P_z[l, q], x_hat))
                dot_y = float(np.dot(self.P_y[l, q], x_hat))
                dot_e = float(np.dot(self.P_e[l, q], x_hat))

                theta_z = 2.0 * np.pi * self.c_z * dot_z
                theta_y = 2.0 * np.pi * self.c_y * dot_y
                phi_edges[q] = 2.0 * np.pi * self.c_e * dot_e

                qml.RX(phi=alpha_l, wires=q)
                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # XY(β, θ) ring using RZ wrappers: XY(β, θ) = (I⊗RZ(β))·IsingXY(-2θ)·(I⊗RZ(-β))
            for q in range(self.Q):
                qn = (q + 1) % self.Q
                beta = self._xy_beta(l, q)
                qml.RZ(phi=beta, wires=qn)
                qml.IsingXY(phi=-2.0 * self.theta_ring, wires=[q, qn])
                qml.RZ(phi=-beta, wires=qn)

            if self.use_skip_xy and self.Q > 2:
                for q in range(self.Q):
                    qn = (q + 2) % self.Q
                    beta = self._xy_beta(l, q) + self.beta_skip_offset
                    qml.RZ(phi=beta, wires=qn)
                    qml.IsingXY(phi=-2.0 * self.theta_skip, wires=[q, qn])
                    qml.RZ(phi=-beta, wires=qn)

            # data-dependent ZZ edges
            for q in range(self.Q):
                qml.IsingZZ(phi=phi_edges[q], wires=[q, (q + 1) % self.Q])

    # ============================ helpers and builders ===========================
    def _dct2_ortho(self, N: int) -> np.ndarray:
        k = np.arange(N, dtype=np.float64)[:, None]
        n = np.arange(N, dtype=np.float64)[None, :]
        C = np.cos(np.pi * (n + 0.5) * k / N)
        C *= np.sqrt(2.0 / N)
        C[0, :] *= 1.0 / np.sqrt(2.0)
        return C

    def _dct3_from_dct2(self, C2: np.ndarray) -> np.ndarray:
        return C2.T.copy()

    def _dst2_ortho(self, N: int) -> np.ndarray:
        k = (np.arange(N, dtype=np.float64) + 1.0)[:, None]
        n = (np.arange(N, dtype=np.float64) + 0.5)[None, :]
        S = np.sin(np.pi * n * k / N)
        S *= np.sqrt(2.0 / N)
        return S

    def _build_orthogonal_mixer(self, N: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        M = rng.standard_normal((N, N))
        Q, R = np.linalg.qr(M)
        d = np.sign(np.diag(R))
        d[d == 0.0] = 1.0
        Q = Q @ np.diag(d)
        return Q

    def _precompute_R_powers(self, L: int) -> Tuple[np.ndarray, ...]:
        R_pows = [np.eye(self.D, dtype=np.float64)]
        for _ in range(1, L):
            R_pows.append(R_pows[-1] @ self.R)
        return tuple(R_pows)

    def _chirp_diag(self, layer_idx: int) -> np.ndarray:
        # Balanced +/-1 blocks with cyclic shift sigma = (layer_idx * 29) mod D
        # block sizes cycle through a fixed list
        block_sizes = [40, 20, 16, 10, 8, 5, 4, 2]
        bs = block_sizes[layer_idx % len(block_sizes)]
        sigma = (layer_idx * 29) % self.D
        idx = (np.arange(self.D, dtype=np.int64) - sigma) % self.D
        blocks = (idx // bs) % 2
        return np.where(blocks == 0, 1.0, -1.0).astype(np.float64)

    def _build_row_maps(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        base = (np.arange(self.L * self.Q, dtype=np.int64) % self.D).reshape(self.L, self.Q)
        rows_z = (base + self._off_z) % self.D
        rows_y = (base + self._off_y) % self.D
        rows_e = (base + self._off_e) % self.D
        return rows_z, rows_y, rows_e

    def _compute_whitener(self, training_data: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        eps = 1e-9
        if training_data is not None:
            X = np.asarray(training_data, dtype=np.float64)
            if X.ndim != 2 or X.shape[1] != self.D:
                raise ValueError(f"training_data must have shape (N, {self.D}).")
            mu = np.mean(X, axis=0)
            var = np.var(X, axis=0, ddof=0)
        else:
            mu = np.full(self.D, 0.5, dtype=np.float64)
            var = np.full(self.D, 1.0 / 12.0, dtype=np.float64)
        var = np.maximum(var, eps)
        w_diag = 1.0 / np.sqrt(var)
        return mu.astype(np.float64), w_diag.astype(np.float64)

    def _build_projection_rows(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        P_z = np.zeros((self.L, self.Q, self.D), dtype=np.float64)
        P_y = np.zeros((self.L, self.Q, self.D), dtype=np.float64)
        P_e = np.zeros((self.L, self.Q, self.D), dtype=np.float64)
        for l in range(self.L):
            Br_z = self.B_z @ self.R_powers[l]
            Br_y = self.B_y @ self.R_powers[l]
            Br_e = self.B_e @ self.R_powers[l]
            d = self.chirps[l]
            for q in range(self.Q):
                rz = int(self.rows_z[l, q])
                ry = int(self.rows_y[l, q])
                re = int(self.rows_e[l, q])
                P_z[l, q, :] = Br_z[rz, :] * d
                P_y[l, q, :] = Br_y[ry, :] * d
                P_e[l, q, :] = Br_e[re, :] * d
        return P_z, P_y, P_e

    def _reference_dataset(self, N: int = 256) -> np.ndarray:
        # Deterministic quasi-random reference over [0,1]^D
        phi = (np.sqrt(5.0) - 1.0) / 2.0  # ~0.618...
        j = np.arange(1, self.D + 1, dtype=np.float64)
        base = (j * phi) % 1.0
        i = np.arange(1, N + 1, dtype=np.float64)[:, None]
        X = (i * base[None, :]) % 1.0
        return X.astype(np.float64)

    def _compute_scales(self, training_data: Optional[np.ndarray]) -> Tuple[float, float, float]:
        # build reference set and whiten/center
        if training_data is not None:
            Xref = np.asarray(training_data, dtype=np.float64)
        else:
            Xref = self._reference_dataset(N=256)
        Xhat = (Xref - self.mu_ref[None, :]) * self.w_diag[None, :] * self.scale_s

        def max_abs_proj(P: np.ndarray) -> float:
            M = P.reshape(-1, self.D)
            Proj = Xhat @ M.T  # (N, M)
            return float(np.max(np.abs(Proj))) if Proj.size > 0 else 1.0

        Mz = max_abs_proj(self.P_z)
        Me = max_abs_proj(self.P_e)
        two_pi = 2.0 * np.pi
        eps = 1e-12
        c_z = self.theta_target / (two_pi * max(Mz, eps))
        c_y = c_z / np.sqrt(2.0)
        c_e_bound = self.theta_target / (two_pi * max(Me, eps))
        c_e = min(0.06, c_e_bound)
        return float(c_z), float(c_y), float(c_e)

    def _xy_beta(self, l: int, q: int) -> float:
        idx = (l * self.Q + q) % self.D
        return float(self.beta0 + 2.0 * np.pi * (idx / self.D))
