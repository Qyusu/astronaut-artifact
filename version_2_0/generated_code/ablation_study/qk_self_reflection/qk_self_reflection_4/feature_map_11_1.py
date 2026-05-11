import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Optional, Tuple


class CWHIP_ZYZ_TriQROrth_ExactXY_PostRZ(BaseFeatureMap):
    """C-WHIP-ZYZ-TriQR⊥ + Exact-XYθ + PostRZ feature map (MAD-calibrated, canonical bases).

    This implementation follows the provided design with canonical, deterministic bases,
    balanced ±1 chirps, Tri-QR orthonormalization for single-qubit axes, complement projection
    for two-qubit/post channels, and small-angle calibration constants.

    - Single-qubit local block per position: RX(pi/2) → RZ(θ_z1) → RY(θ_y) → RZ(θ_z2)
    - Two-qubit edges per position: RZ(β) on target → IsingXY(-2·θ_ent) → RZ(-β) on target
    - ZZ edge phase: IsingZZ(φ_edge)
    - Post single-qubit injection: RZ(θ_post)

    Angles are linear in the centered input x̃ = x - μ_train and computed via
    per-position orthonormal rows obtained from deterministic transforms.

    Args:
        n_qubits (int): number of qubits.
        theta0 (float, optional): nominal entangler angle center for XY; default π/4.
        ring_entanglement (bool, optional): if True, periodic ring edges; else linear chain.

    Notes:
        - Input x must be of shape (80,). The circuit depth scales with 80 logical positions
          and works for any n_qubits.
        - No measurements are included.
    """

    # fixed feature dimension after PCA
    N_FEATURES: int = 80

    # deterministic offsets for row selection per channel
    OFFSETS: Dict[str, int] = {
        "z1": 0,
        "y": 37,
        "z2": 53,
        "beta": 17,
        "e": 23,
        "theta": 61,
        "post": 43,
    }

    # chirp seeds (coprime with 80) for deterministic 50/50 ±1 masks; z2 has independent family
    CHIRP_SEEDS: Dict[str, int] = {
        "z1": 1,
        "y": 3,
        "z2": 5,
        "beta": 7,
        "theta": 9,
        "e": 11,
        "post": 13,
    }

    # strides (coprime with 80) for deterministic row-hop fallbacks
    HOP_STRIDES: Dict[str, int] = {
        "beta": 7,
        "theta": 9,
        "e": 11,
        "post": 13,
    }

    # tiny numerical thresholds and perturbations
    TAU_PERP: float = 1e-12
    HOP_MAX: int = 8
    ALPHA_JITTER: float = 1e-9

    # target small angles t_a (radians) and default sigma guess for MAD calibration
    T_DEFAULTS: Dict[str, float] = {
        "z1": 0.20,
        "y": 0.14,
        "z2": 0.11,
        "beta": 0.12,
        "e": 0.11,
        "theta": 0.10,  # conservative default for δθ
        "post": 0.07,
    }
    SIGMA_GUESS: float = 0.289  # ~std of centered U[0,1], used when no offline MAD is provided
    C_MIN: float = 1e-4

    def __init__(self, n_qubits: int, theta0: float = np.pi / 4, ring_entanglement: bool = True) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.theta0: float = float(theta0)
        self.ring_entanglement: bool = bool(ring_entanglement)

        # set centered mean; default to 0.5 for normalized [0,1] PCA features
        self.mu_train: np.ndarray = np.full(self.N_FEATURES, 0.5, dtype=np.float64)

        # build canonical deterministic orthonormal bases for each channel
        self.B_z1: np.ndarray = self._dct_ii(self.N_FEATURES)
        self.B_y: np.ndarray = self._dst_ii(self.N_FEATURES)
        self.B_z2: np.ndarray = self._dct_ii(self.N_FEATURES)  # independent chirp family distinguishes z2
        self.B_beta: np.ndarray = self._dct_iv(self.N_FEATURES)
        self.B_e: np.ndarray = self._dct_iii(self.N_FEATURES)
        self.B_theta: np.ndarray = self._haar_qr_basis(self.N_FEATURES)
        self.B_post: np.ndarray = self._square_wave_qr_basis(self.N_FEATURES)

        # freeze channel scales c_a via small-angle targets and sigma guess (MAD-calibrated default)
        self.c_scales: Dict[str, float] = self._default_channel_scales()

        # cache edges
        self.edges: Tuple[Tuple[int, int], ...] = self._build_edges(self.n_qubits, self.ring_entanglement)

    # -------------------- Public encoding --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure proper shape and dtype
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.N_FEATURES:
            raise ValueError(f"Expected x shape ({self.N_FEATURES},), got {x.shape}")

        # centered input
        x_tilde = x - self.mu_train

        # iterate over logical positions
        for pos in range(self.N_FEATURES):
            # build raw rows with chirps
            v_z1 = self._row_with_chirp(self.B_z1, pos, channel="z1")
            v_y = self._row_with_chirp(self.B_y, pos, channel="y")
            v_z2 = self._row_with_chirp(self.B_z2, pos, channel="z2")

            # Tri-QR for single-qubit axes
            U3 = self._tri_qr_columns(v_z1, v_y, v_z2)  # shape (N,3)
            u1 = U3[:, 0]
            u2 = U3[:, 1]
            u3 = U3[:, 2]

            # complement-projected unit vectors for two-qubit/post channels
            u_beta = self._complement_unit(U3, self._row_with_chirp(self.B_beta, pos, channel="beta"), channel="beta", base=self.B_beta, pos=pos)
            u_theta = self._complement_unit(U3, self._row_with_chirp(self.B_theta, pos, channel="theta"), channel="theta", base=self.B_theta, pos=pos)
            u_e = self._complement_unit(U3, self._row_with_chirp(self.B_e, pos, channel="e"), channel="e", base=self.B_e, pos=pos)
            u_post = self._complement_unit(U3, self._row_with_chirp(self.B_post, pos, channel="post"), channel="post", base=self.B_post, pos=pos)

            # linear projections
            a_z1 = float(np.dot(u1, x_tilde))
            a_y = float(np.dot(u2, x_tilde))
            a_z2 = float(np.dot(u3, x_tilde))
            a_beta = float(np.dot(u_beta, x_tilde))
            a_theta = float(np.dot(u_theta, x_tilde))
            a_e = float(np.dot(u_e, x_tilde))
            a_post = float(np.dot(u_post, x_tilde))

            # angles (2π c_a α)
            two_pi = 2.0 * np.pi
            theta_z1 = two_pi * self.c_scales["z1"] * a_z1
            theta_y = two_pi * self.c_scales["y"] * a_y
            theta_z2 = two_pi * self.c_scales["z2"] * a_z2
            beta = two_pi * self.c_scales["beta"] * a_beta
            dtheta = two_pi * self.c_scales["theta"] * a_theta
            theta_ent = self.theta0 + dtheta
            phi_edge = two_pi * self.c_scales["e"] * a_e
            theta_post = two_pi * self.c_scales["post"] * a_post

            # local single-qubit block on each wire
            for q in range(self.n_qubits):
                qml.RX(phi=np.pi / 2.0, wires=q)
                qml.RZ(phi=theta_z1, wires=q)
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z2, wires=q)

            # two-qubit edges: exact XY via IsingXY(-2θ_ent) with β wrappers; plus ZZ
            phi_xy = -2.0 * theta_ent
            for q0, q1 in self.edges:
                qml.RZ(phi=beta, wires=q1)
                qml.IsingXY(phi=phi_xy, wires=(q0, q1))
                qml.RZ(phi=-beta, wires=q1)
                qml.IsingZZ(phi=phi_edge, wires=(q0, q1))

            # post single-qubit injection
            for q in range(self.n_qubits):
                qml.RZ(phi=theta_post, wires=q)

    # -------------------- Helpers (deterministic linear algebra) --------------------
    def _default_channel_scales(self) -> Dict[str, float]:
        c = {}
        for k, t in self.T_DEFAULTS.items():
            val = t / (2.0 * np.pi * self.SIGMA_GUESS)
            c[k] = float(max(self.C_MIN, val))
        return c

    def _build_edges(self, n_qubits: int, ring: bool) -> Tuple[Tuple[int, int], ...]:
        if n_qubits <= 1:
            return tuple()
        edges = []
        for i in range(n_qubits - 1):
            edges.append((i, i + 1))
        if ring and n_qubits > 2:
            edges.append((n_qubits - 1, 0))
        return tuple(edges)

    def _row_with_chirp(self, B: np.ndarray, pos: int, channel: str) -> np.ndarray:
        # deterministic row index with channel-specific offset
        r = (pos + self.OFFSETS[channel]) % self.N_FEATURES
        row = B[r, :].copy()
        # apply deterministic balanced ±1 chirp mask
        mask = self._chirp_mask(channel=channel, pos=pos, N=self.N_FEATURES)
        row *= mask
        return row

    def _chirp_mask(self, channel: str, pos: int, N: int) -> np.ndarray:
        # 50/50 +1/-1 mask with a deterministic circular shift per position
        seed = self.CHIRP_SEEDS[channel]
        shift = (pos * seed) % N
        idx = (np.arange(N, dtype=int) + shift) % N
        mask = np.ones(N, dtype=np.float64)
        mask[idx >= (N // 2)] = -1.0
        return mask

    def _tri_qr_columns(self, v1: np.ndarray, v2: np.ndarray, v3: np.ndarray) -> np.ndarray:
        # Stack as columns and perform deterministic QR with positive diagonals
        M = np.stack([v1, v2, v3], axis=1)  # shape (N,3)
        Q, R = np.linalg.qr(M, mode="reduced")
        # enforce positive diagonal on R (deterministic sign convention)
        d = np.sign(np.diag(R))
        d[d == 0.0] = 1.0
        Q = Q * d  # broadcast column-wise
        # normalize columns as a precaution
        Q = Q / np.linalg.norm(Q, axis=0, keepdims=True)
        return Q

    def _complement_unit(
        self,
        U3: np.ndarray,
        w: np.ndarray,
        channel: str,
        base: np.ndarray,
        pos: int,
    ) -> np.ndarray:
        # project onto complement of span(U3)
        proj = U3 @ (U3.T @ w)
        w_tilde = w - proj
        nrm = float(np.linalg.norm(w_tilde))
        if nrm >= self.TAU_PERP:
            return w_tilde / nrm
        # deterministic row-hop fallback with fixed stride
        stride = self.HOP_STRIDES[channel]
        r0 = (pos + self.OFFSETS[channel]) % self.N_FEATURES
        r = r0
        for _ in range(self.HOP_MAX):
            r = (r + stride) % self.N_FEATURES
            w2 = base[r, :] * self._chirp_mask(channel=channel, pos=pos, N=self.N_FEATURES)
            proj2 = U3 @ (U3.T @ w2)
            w_tilde2 = w2 - proj2
            nrm2 = float(np.linalg.norm(w_tilde2))
            if nrm2 >= self.TAU_PERP:
                return w_tilde2 / nrm2
        # final tiny deterministic perturbation orthogonal to U3
        h = self._fixed_orthogonal_seed(U3)
        w_pert = w_tilde + self.ALPHA_JITTER * h
        return w_pert / float(np.linalg.norm(w_pert))

    def _fixed_orthogonal_seed(self, U3: np.ndarray) -> np.ndarray:
        # choose a fixed canonical seed orthogonal to span(U3)
        N = U3.shape[0]
        for k in range(min(5, N)):
            e = np.zeros(N, dtype=np.float64)
            e[k] = 1.0
            proj = U3 @ (U3.T @ e)
            h = e - proj
            nrm = float(np.linalg.norm(h))
            if nrm >= self.TAU_PERP:
                return h / nrm
        # fallback to a deterministic smooth vector
        s = np.sin(2.0 * np.pi * (np.arange(N) + 0.5) / N)
        proj = U3 @ (U3.T @ s)
        h = s - proj
        return h / float(np.linalg.norm(h))

    # -------------------- Deterministic bases --------------------
    @staticmethod
    def _dct_ii(N: int) -> np.ndarray:
        n = np.arange(N, dtype=np.float64)
        k = np.arange(N, dtype=np.float64)[:, None]
        mat = np.cos(np.pi * (n + 0.5) * k / N)
        mat *= np.sqrt(2.0 / N)
        mat[0, :] *= 1.0 / np.sqrt(2.0)
        return mat

    @staticmethod
    def _dct_iii(N: int) -> np.ndarray:
        # orthonormal DCT-III is the transpose of DCT-II
        return CWHIP_ZYZ_TriQROrth_ExactXY_PostRZ._dct_ii(N).T

    @staticmethod
    def _dct_iv(N: int) -> np.ndarray:
        n = np.arange(N, dtype=np.float64)
        k = np.arange(N, dtype=np.float64)[:, None]
        mat = np.cos(np.pi * (n + 0.5) * (k + 0.5) / N)
        mat *= np.sqrt(2.0 / N)
        return mat

    @staticmethod
    def _dst_ii(N: int) -> np.ndarray:
        n = np.arange(N, dtype=np.float64)
        k = np.arange(N, dtype=np.float64)[:, None]
        mat = np.sin(np.pi * (n + 0.5) * (k + 1.0) / N)
        mat *= np.sqrt(2.0 / N)
        return mat

    @staticmethod
    def _haar_qr_basis(N: int) -> np.ndarray:
        # build step-like localized seeds and QR-orthonormalize deterministically
        seeds = []
        # DC component
        seeds.append(np.ones(N, dtype=np.float64))
        # dyadic scales with boundary fits to N (non power-of-two handled by rounding)
        L = N
        while L >= 2 and len(seeds) < N:
            half = max(1, L // 2)
            step = max(1, N // L)
            for start in range(0, N, L):
                vec = np.zeros(N, dtype=np.float64)
                a = start
                b = min(N, start + half)
                c = min(N, start + L)
                vec[a:b] = 1.0
                vec[b:c] = -1.0
                seeds.append(vec)
                if len(seeds) >= N:
                    break
            L //= 2
        # pad with localized boxes if needed
        k = 2
        while len(seeds) < N:
            width = max(1, N // (k * 2))
            for start in range(0, N, max(1, width * 3)):
                vec = np.zeros(N, dtype=np.float64)
                vec[start : min(N, start + width)] = 1.0
                vec[min(N, start + width) : min(N, start + 2 * width)] = -1.0
                seeds.append(vec)
                if len(seeds) >= N:
                    break
            k += 1
        M = np.stack(seeds[:N], axis=0)
        Q, R = np.linalg.qr(M.T)
        # enforce positive diag and return as rows
        d = np.sign(np.diag(R))
        d[d == 0.0] = 1.0
        Q = Q * d
        Q = Q / np.linalg.norm(Q, axis=0, keepdims=True)
        return Q.T

    @staticmethod
    def _square_wave_qr_basis(N: int) -> np.ndarray:
        # generate square waves of various periods/phases and QR-orthonormalize
        seeds = []
        periods = [2, 4, 5, 8, 10, 16, 20, 32, 40, 80]
        for P in periods:
            for phase in range(P):
                idx = (np.arange(N) + phase) % P
                vec = np.ones(N, dtype=np.float64)
                vec[idx >= (P // 2)] = -1.0
                seeds.append(vec)
                if len(seeds) >= N:
                    break
            if len(seeds) >= N:
                break
        # if still not enough, add sin/cos thresholded variants
        f = 1
        while len(seeds) < N:
            s = np.sin(2.0 * np.pi * f * (np.arange(N) + 0.5) / N)
            vec = np.where(s >= 0, 1.0, -1.0)
            seeds.append(vec)
            f += 1
        M = np.stack(seeds[:N], axis=0)
        Q, R = np.linalg.qr(M.T)
        d = np.sign(np.diag(R))
        d[d == 0.0] = 1.0
        Q = Q * d
        Q = Q / np.linalg.norm(Q, axis=0, keepdims=True)
        return Q.T
