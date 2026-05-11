import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Optional, Tuple


class CWHIP_ZYZ_TriQROrth_ExactXYHaar_PostRZ(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑TriQR⊥ + Exact‑XYθ(Haar‑Wavelet) + PostRZ (MAD‑Calibrated, Chirp‑Tight, Phase‑Consistent).

    Deterministic, Q‑agnostic feature map implementing per‑position linear encodings with
    Tri‑QR orthonormal single‑qubit axes, complement projection for two‑qubit/post channels,
    symmetric RZ phase wrappers for IsingXY, small ZZ edge phases, and post RZ injections.

    Angles are linear in x̃ = x − μ_train. Bases and masks are fixed and non‑trainable.

    Args:
        n_qubits (int): number of qubits (works for any Q; default evaluation Q=10).
        theta0 (float, optional): nominal entangler center angle (rad). Default: π/4.
        ring_entanglement (bool, optional): if True, ring coupling; else linear chain. Default: True.
    """

    # fixed feature dimension after PCA
    N_FEATURES: int = 80

    # row offsets per channel (deterministic, coprime spread)
    OFFSETS: Dict[str, int] = {
        "z1": 0,
        "y": 37,
        "z2": 53,
        "beta": 17,
        "e": 23,
        "theta": 61,
        "post": 43,
    }

    # chirp seeds for balanced 40/40 ±1 masks (deterministic)
    CHIRP_SEEDS: Dict[str, int] = {
        "z1": 1,
        "y": 3,
        "z2": 5,
        "beta": 7,
        "theta": 9,
        "e": 11,
        "post": 13,
    }

    # strides for deterministic row-hops (coprime with 80)
    HOP_STRIDES: Dict[str, int] = {
        "beta": 7,
        "theta": 9,
        "e": 11,
        "post": 13,
    }

    # numerical policy
    TAU_PERP: float = 1e-10
    HOP_MAX: int = 3
    ALPHA_JITTER: float = 1e-9

    # small-angle targets (radians)
    T_DEFAULTS: Dict[str, float] = {
        "z1": 0.20,
        "y": 0.14,
        "z2": 0.11,
        "beta": 0.12,
        "e": 0.11,
        "theta": 0.10,  # ensures |δθ| ≤ ~π/24 under typical scales
        "post": 0.07,
    }

    # default robust scale guess if offline MAD is unavailable
    SIGMA_GUESS: float = 0.30
    C_MIN: float = 1e-4

    def __init__(self, n_qubits: int, theta0: float = np.pi / 4, ring_entanglement: bool = True) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta0: float = float(theta0)
        self.ring_entanglement: bool = bool(ring_entanglement)

        # centered mean: [0,1] normalized PCA → center at 0.5 by default
        self.mu_train: np.ndarray = np.full(self.N_FEATURES, 0.5, dtype=np.float64)

        # deterministic orthonormal bases
        self.B_z1: np.ndarray = self._dct_ii(self.N_FEATURES)
        self.B_y: np.ndarray = self._dst_ii(self.N_FEATURES)
        self.B_z2: np.ndarray = self._dct_iv(self.N_FEATURES)
        self.B_beta: np.ndarray = self._dct_iii(self.N_FEATURES)
        self.B_e: np.ndarray = self._dct_iii(self.N_FEATURES)
        self.B_theta: np.ndarray = self._haar_wavelet_qr_basis(self.N_FEATURES)
        self.B_post: np.ndarray = self._square_wave_qr_basis(self.N_FEATURES)

        # freeze channel scales via small-angle targets and scale guess
        self.c_scales: Dict[str, float] = self._default_channel_scales()

        # edge list (neighbors); optionally ring
        self.edges: Tuple[Tuple[int, int], ...] = self._build_edges(self.n_qubits, self.ring_entanglement)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.N_FEATURES:
            raise ValueError(f"Expected x shape ({self.N_FEATURES},), got {x.shape}")

        x_tilde = x - self.mu_train

        # tiling over layers so each of the 80 positions is used exactly once
        Q = self.n_qubits
        L = int(np.ceil(self.N_FEATURES / max(1, Q)))

        # cache for per-position u-vectors to avoid recomputation
        u_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        for layer in range(L):
            # per-qubit local angles and per-qubit edge params
            theta_z1_arr = np.zeros(Q, dtype=np.float64)
            theta_y_arr = np.zeros(Q, dtype=np.float64)
            theta_z2_arr = np.zeros(Q, dtype=np.float64)
            beta_arr = np.zeros(Q, dtype=np.float64)
            dtheta_arr = np.zeros(Q, dtype=np.float64)
            theta_post_arr = np.zeros(Q, dtype=np.float64)
            phi_edge_arr = np.zeros(Q, dtype=np.float64)

            valid_mask = np.zeros(Q, dtype=bool)

            for q in range(Q):
                pos = layer * Q + q
                if pos >= self.N_FEATURES:
                    continue  # no data assigned this slot; keep zeros
                valid_mask[q] = True

                # obtain per-position orthonormal rows
                if pos not in u_cache:
                    v_z1 = self._row_with_chirp(self.B_z1, pos, channel="z1")
                    v_y = self._row_with_chirp(self.B_y, pos, channel="y")
                    v_z2 = self._row_with_chirp(self.B_z2, pos, channel="z2")
                    U3 = self._tri_qr_columns(v_z1, v_y, v_z2)  # (N,3)
                    u1, u2, u3 = U3[:, 0], U3[:, 1], U3[:, 2]
                    u_beta = self._complement_unit(U3, self._row_with_chirp(self.B_beta, pos, channel="beta"), channel="beta", base=self.B_beta, pos=pos)
                    u_theta = self._complement_unit(U3, self._row_with_chirp(self.B_theta, pos, channel="theta"), channel="theta", base=self.B_theta, pos=pos)
                    u_e = self._complement_unit(U3, self._row_with_chirp(self.B_e, pos, channel="e"), channel="e", base=self.B_e, pos=pos)
                    u_post = self._complement_unit(U3, self._row_with_chirp(self.B_post, pos, channel="post"), channel="post", base=self.B_post, pos=pos)
                    u_cache[pos] = (u1, u2, u3, u_beta, u_theta, u_e, u_post)
                else:
                    u1, u2, u3, u_beta, u_theta, u_e, u_post = u_cache[pos]

                # projections
                a_z1 = float(np.dot(u1, x_tilde))
                a_y = float(np.dot(u2, x_tilde))
                a_z2 = float(np.dot(u3, x_tilde))
                a_beta = float(np.dot(u_beta, x_tilde))
                a_theta = float(np.dot(u_theta, x_tilde))
                a_e = float(np.dot(u_e, x_tilde))
                a_post = float(np.dot(u_post, x_tilde))

                # angles per qubit
                two_pi = 2.0 * np.pi
                theta_z1_arr[q] = two_pi * self.c_scales["z1"] * a_z1
                theta_y_arr[q] = two_pi * self.c_scales["y"] * a_y
                theta_z2_arr[q] = two_pi * self.c_scales["z2"] * a_z2
                beta_arr[q] = two_pi * self.c_scales["beta"] * a_beta
                dtheta_arr[q] = two_pi * self.c_scales["theta"] * a_theta
                phi_edge_arr[q] = two_pi * self.c_scales["e"] * a_e
                theta_post_arr[q] = two_pi * self.c_scales["post"] * a_post

            # local single-qubit ZYZ for each wire
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
                qml.RZ(phi=theta_z1_arr[q], wires=q)
                qml.RY(phi=theta_y_arr[q], wires=q)
                qml.RZ(phi=theta_z2_arr[q], wires=q)

            # two-qubit edges: symmetric β wrappers + IsingXY(-2 θ_ent) + ZZ(φ_edge)
            for q0, q1 in self.edges:
                beta_edge = 0.5 * (beta_arr[q0] + beta_arr[q1])
                theta_ent_edge = self.theta0 + 0.5 * (dtheta_arr[q0] + dtheta_arr[q1])
                phi_xy = -2.0 * theta_ent_edge
                phi_edge = 0.5 * (phi_edge_arr[q0] + phi_edge_arr[q1])

                # symmetric wrappers
                qml.RZ(phi=+0.5 * beta_edge, wires=q0)
                qml.RZ(phi=-0.5 * beta_edge, wires=q1)
                qml.IsingXY(phi=phi_xy, wires=(q0, q1))
                qml.RZ(phi=-0.5 * beta_edge, wires=q0)
                qml.RZ(phi=+0.5 * beta_edge, wires=q1)

                # small ZZ phase
                qml.IsingZZ(phi=phi_edge, wires=(q0, q1))

            # post single-qubit injection
            for q in range(Q):
                qml.RZ(phi=theta_post_arr[q], wires=q)

    # -------------------- helpers --------------------
    def _default_channel_scales(self) -> Dict[str, float]:
        c: Dict[str, float] = {}
        for k, t in self.T_DEFAULTS.items():
            val = t / (2.0 * np.pi * self.SIGMA_GUESS)
            c[k] = float(max(self.C_MIN, val))
        return c

    def _build_edges(self, n_qubits: int, ring: bool) -> Tuple[Tuple[int, int], ...]:
        if n_qubits <= 1:
            return tuple()
        edges = [(i, i + 1) for i in range(n_qubits - 1)]
        if ring and n_qubits > 2:
            edges.append((n_qubits - 1, 0))
        return tuple(edges)

    def _row_with_chirp(self, B: np.ndarray, pos: int, channel: str) -> np.ndarray:
        r = (pos + self.OFFSETS[channel]) % self.N_FEATURES
        row = B[r, :].copy()
        mask = self._chirp_mask(channel=channel, pos=pos, N=self.N_FEATURES)
        row *= mask
        return row

    def _chirp_mask(self, channel: str, pos: int, N: int) -> np.ndarray:
        # exact 40/40 ±1 by threshold after deterministic circular shift
        seed = self.CHIRP_SEEDS[channel]
        shift = (pos * seed) % N
        idx = (np.arange(N, dtype=int) + shift) % N
        mask = np.ones(N, dtype=np.float64)
        mask[idx >= (N // 2)] = -1.0
        return mask

    def _tri_qr_columns(self, v1: np.ndarray, v2: np.ndarray, v3: np.ndarray) -> np.ndarray:
        M = np.stack([v1, v2, v3], axis=1)
        Qm, Rm = np.linalg.qr(M, mode="reduced")
        d = np.sign(np.diag(Rm))
        d[d == 0.0] = 1.0
        Qm = Qm * d
        Qm = Qm / np.linalg.norm(Qm, axis=0, keepdims=True)
        return Qm

    def _complement_unit(self, U3: np.ndarray, w: np.ndarray, channel: str, base: np.ndarray, pos: int) -> np.ndarray:
        proj = U3 @ (U3.T @ w)
        w_tilde = w - proj
        nrm = float(np.linalg.norm(w_tilde))
        if nrm >= self.TAU_PERP:
            return w_tilde / nrm
        # deterministic row-hop retries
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
        # tiny deterministic perturbation using low-frequency DCT seed projected to complement
        h = self._lowfreq_dct_seed(U3)
        w_pert = w_tilde + self.ALPHA_JITTER * h
        return w_pert / float(np.linalg.norm(w_pert))

    def _lowfreq_dct_seed(self, U3: np.ndarray) -> np.ndarray:
        N = U3.shape[0]
        B = self._dct_ii(N)
        h0 = B[1, :].copy()  # first non-DC mode
        proj = U3 @ (U3.T @ h0)
        h = h0 - proj
        nrm = float(np.linalg.norm(h))
        if nrm < self.TAU_PERP:
            s = np.sin(2.0 * np.pi * (np.arange(N) + 0.5) / N)
            proj2 = U3 @ (U3.T @ s)
            h = s - proj2
            nrm = float(np.linalg.norm(h))
        return h / nrm

    # -------------------- deterministic bases --------------------
    @staticmethod
    def _dct_ii(N: int) -> np.ndarray:
        n = np.arange(N, dtype=np.float64)
        k = np.arange(N, dtype=np.float64)[:, None]
        M = np.cos(np.pi * (n + 0.5) * k / N)
        M *= np.sqrt(2.0 / N)
        M[0, :] *= 1.0 / np.sqrt(2.0)
        return M

    @staticmethod
    def _dct_iii(N: int) -> np.ndarray:
        return CWHIP_ZYZ_TriQROrth_ExactXYHaar_PostRZ._dct_ii(N).T

    @staticmethod
    def _dct_iv(N: int) -> np.ndarray:
        n = np.arange(N, dtype=np.float64)
        k = np.arange(N, dtype=np.float64)[:, None]
        M = np.cos(np.pi * (n + 0.5) * (k + 0.5) / N)
        M *= np.sqrt(2.0 / N)
        return M

    @staticmethod
    def _dst_ii(N: int) -> np.ndarray:
        n = np.arange(N, dtype=np.float64)
        k = np.arange(N, dtype=np.float64)[:, None]
        M = np.sin(np.pi * (n + 0.5) * (k + 1.0) / N)
        M *= np.sqrt(2.0 / N)
        return M

    @staticmethod
    def _haar_wavelet_qr_basis(N: int) -> np.ndarray:
        # build deterministic localized step-like wavelet seeds and QR-orthonormalize
        seeds = []
        seeds.append(np.ones(N, dtype=np.float64))  # DC
        L = N
        while L >= 2 and len(seeds) < N:
            half = max(1, L // 2)
            for start in range(0, N, L):
                v = np.zeros(N, dtype=np.float64)
                a, b, c = start, min(N, start + half), min(N, start + L)
                v[a:b] = 1.0
                v[b:c] = -1.0
                seeds.append(v)
                if len(seeds) >= N:
                    break
            L //= 2
        # pad with localized boxes if needed
        step = max(1, N // 16)
        for s in range(0, N, step):
            if len(seeds) >= N:
                break
            v = np.zeros(N, dtype=np.float64)
            m = min(N, s + step // 2)
            v[s:m] = 1.0
            v[m:min(N, s + step)] = -1.0
            seeds.append(v)
        M = np.stack(seeds[:N], axis=0)
        Qm, Rm = np.linalg.qr(M.T)
        d = np.sign(np.diag(Rm))
        d[d == 0.0] = 1.0
        Qm = Qm * d
        Qm = Qm / np.linalg.norm(Qm, axis=0, keepdims=True)
        return Qm.T  # rows orthonormal as well (orthogonal matrix)

    @staticmethod
    def _square_wave_qr_basis(N: int) -> np.ndarray:
        seeds = []
        periods = [2, 4, 5, 8, 10, 16, 20, 32, 40, 80]
        for P in periods:
            for phase in range(P):
                idx = (np.arange(N) + phase) % P
                v = np.ones(N, dtype=np.float64)
                v[idx >= (P // 2)] = -1.0
                seeds.append(v)
                if len(seeds) >= N:
                    break
            if len(seeds) >= N:
                break
        # pad with sign(sin) harmonics if needed
        freq = 1
        while len(seeds) < N:
            s = np.sin(2.0 * np.pi * freq * (np.arange(N) + 0.5) / N)
            v = np.where(s >= 0.0, 1.0, -1.0)
            seeds.append(v)
            freq += 1
        M = np.stack(seeds[:N], axis=0)
        Qm, Rm = np.linalg.qr(M.T)
        d = np.sign(np.diag(Rm))
        d[d == 0.0] = 1.0
        Qm = Qm * d
        Qm = Qm / np.linalg.norm(Qm, axis=0, keepdims=True)
        return Qm.T
