import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Optional, Tuple


class CWHIPZYZTriQRMixFeatureMap(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑TriQR⊥+C4‑Mix feature map (deterministic, Q‑agnostic).

    Core:
    - Local block: RX(pi/2) -> RZ(theta_z1) -> RY(theta_y) -> RZ(theta_z2) -> RZ(theta_post)
    - Two‑qubit block per brickwork pattern: symmetric RZ wrappers around IsingXY plus small ZZ edge phase
    - Tri‑QR for local axes; complement projection + regularized orthonormalization for {beta, theta, e, post}
    - Layer mixer R_mix^(ell) rotates complement basis deterministically across layers

    Args:
        n_qubits (int): number of qubits
        repeats (int, optional): number of deterministic re‑upload passes. Defaults to 1.
        cov_matrix (Optional[np.ndarray], optional): empirical covariance (80x80). If None, uses (1/12)I. Defaults to None.
        # target phase norms (per-channel)
        t_z1 (float, optional): target phase norm for z1. Defaults to 0.20.
        t_y (float, optional): target phase norm for y. Defaults to 0.14.
        t_z2 (float, optional): target phase norm for z2. Defaults to 0.11.
        t_beta (float, optional): target phase norm for XY beta phase. Defaults to 0.12.
        t_theta (float, optional): target phase norm for entangler delta. Defaults to 0.08.
        t_edge (float, optional): target phase norm for ZZ edge. Defaults to 0.11.
        t_post (float, optional): target phase norm for post RZ. Defaults to 0.07.
        c_min (float, optional): minimum encoding scale safeguard. Defaults to 1e-4.
    """

    def __init__(
        self,
        n_qubits: int,
        repeats: int = 1,
        cov_matrix: Optional[np.ndarray] = None,
        t_z1: float = 0.20,
        t_y: float = 0.14,
        t_z2: float = 0.11,
        t_beta: float = 0.12,
        t_theta: float = 0.08,
        t_edge: float = 0.11,
        t_post: float = 0.07,
        c_min: float = 1e-4,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.N: int = 80
        self.repeats: int = int(max(1, repeats))

        # Channel target norms
        self.t_z1: float = float(t_z1)
        self.t_y: float = float(t_y)
        self.t_z2: float = float(t_z2)
        self.t_beta: float = float(t_beta)
        self.t_theta: float = float(t_theta)
        self.t_edge: float = float(t_edge)
        self.t_post: float = float(t_post)
        self.c_min: float = float(c_min)

        # Covariance for scale proxy
        if cov_matrix is None:
            self.Sigma: np.ndarray = (1.0 / 12.0) * np.eye(self.N)
        else:
            cov = np.array(cov_matrix, dtype=float)
            if cov.shape != (self.N, self.N):
                self.Sigma = (1.0 / 12.0) * np.eye(self.N)
            else:
                self.Sigma = 0.5 * (cov + cov.T)

        # Deterministic channel row offsets (Q-agnostic canonical packaging)
        self._offsets: Dict[str, int] = {
            'z1': 0,
            'y': 37,
            'z2': 53,
            'beta': 17,
            'e': 23,
            'theta': 61,
            'post': 43,
        }
        # Deterministic chirp strides per channel
        self._chirp_stride: Dict[str, int] = {
            'z1': 3,
            'y': 5,
            'z2': 7,
            'beta': 11,
            'theta': 13,
            'e': 17,
            'post': 19,
        }

        # Conditioning parameters
        self._tau_proj: float = 1e-8
        self._hop_shift: int = 7
        self._max_hops: int = 3
        self._svd_cond_threshold: float = 1e-8

        # Precompute deterministic orthonormal dictionaries per channel
        self._B_dict: Dict[str, np.ndarray] = self._build_channel_bases(self.N)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map using the C‑WHIP‑ZYZ‑TriQR⊥+C4‑Mix design.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.N:
            if x.size > self.N:
                x = x[: self.N]
            else:
                x = np.pad(x, (0, self.N - x.size))
        xt = x - 0.5  # centered to [-0.5, 0.5]

        L = int(np.ceil(self.N / self.n_qubits))

        for r in range(self.repeats):
            for ell in range(L):
                ell1 = ell + 1  # 1-based layer index
                active: List[int] = []
                angles_per_q: Dict[int, Tuple[float, float, float]] = {}

                # Local and per-qubit channel angles
                for q in range(self.n_qubits):
                    pos = ell * self.n_qubits + q
                    if pos >= self.N:
                        continue
                    active.append(q)

                    # Build channel vectors (Tri-QR + complement + layer mixer)
                    U = self._compute_channel_vectors(pos=pos, layer_index=ell1)

                    # Local angles
                    th_z1 = self._angle_linear(U['z1'], xt, channel='z1')
                    th_y = self._angle_linear(U['y'], xt, channel='y')
                    th_z2 = self._angle_linear(U['z2'], xt, channel='z2')
                    th_post = self._angle_linear(U['post'], xt, channel='post')

                    # Two-qubit channel angles (per-qubit preliminary)
                    beta_raw = self._angle_linear(U['beta'], xt, channel='beta')
                    beta_off = (ell1 * np.pi) / 17.0
                    beta = beta_raw + beta_off
                    dtheta = self._angle_linear(U['theta'], xt, channel='theta')
                    phi_edge = self._angle_linear(U['e'], xt, channel='e')

                    # Apply local block
                    qml.RX(phi=np.pi / 2.0, wires=q)
                    qml.RZ(phi=th_z1, wires=q)
                    qml.RY(phi=th_y, wires=q)
                    qml.RZ(phi=th_z2, wires=q)
                    qml.RZ(phi=th_post, wires=q)

                    angles_per_q[q] = (beta, dtheta, phi_edge)

                # Two-qubit brickwork entanglers (only among active wires)
                if len(active) >= 2:
                    pairs: List[Tuple[int, int]] = []
                    if ell1 % 2 == 1:
                        # (0,1), (2,3), ...
                        for i in range(0, self.n_qubits - 1, 2):
                            if i in active and (i + 1) in active:
                                pairs.append((i, i + 1))
                    else:
                        # (1,2), (3,4), ..., (Q-1,0)
                        for i in range(1, self.n_qubits - 1, 2):
                            if i in active and (i + 1) in active:
                                pairs.append((i, i + 1))
                        # wrap-around pair (Q-1,0)
                        if (self.n_qubits - 1) in active and 0 in active:
                            pairs.append((self.n_qubits - 1, 0))

                    for qa, qb in pairs:
                        if qa not in angles_per_q or qb not in angles_per_q:
                            continue
                        beta_a, dtheta_a, phi_a = angles_per_q[qa]
                        beta_b, dtheta_b, phi_b = angles_per_q[qb]
                        # Symmetric edge parameters (averaged)
                        beta_edge = 0.5 * (beta_a + beta_b)
                        theta_ent = (np.pi / 4.0) + 0.5 * (dtheta_a + dtheta_b)
                        phi_edge = 0.5 * (phi_a + phi_b)

                        # Symmetric RZ wrappers around IsingXY and ZZ edge phase
                        qml.RZ(phi=+0.5 * beta_edge, wires=qa)
                        qml.RZ(phi=-0.5 * beta_edge, wires=qb)
                        qml.IsingXY(phi=-2.0 * theta_ent, wires=[qa, qb])
                        qml.RZ(phi=-0.5 * beta_edge, wires=qa)
                        qml.RZ(phi=+0.5 * beta_edge, wires=qb)
                        qml.IsingZZ(phi=phi_edge, wires=[qa, qb])

    # ---------------------------
    # Internal helpers
    # ---------------------------
    def _build_channel_bases(self, N: int) -> Dict[str, np.ndarray]:
        # Seed matrices
        D2 = self._dct2_seed(N)
        D3 = self._dct3_seed(N)
        D4 = self._dct4_seed(N)
        S2 = self._dst2_seed(N)
        # Mixed seeds for extra diversity (deterministic)
        Mix1 = 0.7 * D4 + 0.3 * S2
        Mix2 = 0.6 * D2 + 0.4 * S2

        def qr_cols(M: np.ndarray) -> np.ndarray:
            Q, _ = np.linalg.qr(M)
            return Q[:, : M.shape[1]]

        B_dict: Dict[str, np.ndarray] = {
            'z1': qr_cols(D2),
            'y': qr_cols(S2),
            'z2': qr_cols(D3),
            'beta': qr_cols(D4),
            'e': qr_cols(np.fliplr(D3)),
            'theta': qr_cols(Mix1),
            'post': qr_cols(np.roll(Mix2, shift=5, axis=1)),
        }
        return B_dict

    def _dct2_seed(self, N: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=float)
        n = np.arange(N, dtype=float)
        for k in range(N):
            alpha = np.sqrt(1.0 / N) if k == 0 else np.sqrt(2.0 / N)
            M[:, k] = alpha * np.cos(np.pi * (n + 0.5) * k / N)
        return M

    def _dct3_seed(self, N: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=float)
        k = np.arange(N, dtype=float)
        for n in range(N):
            alpha = np.sqrt(1.0 / N) if n == 0 else np.sqrt(2.0 / N)
            M[n, :] = alpha * np.cos(np.pi * (n + 0.5) * k / N)
        return M

    def _dct4_seed(self, N: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=float)
        n = np.arange(N, dtype=float)
        for k in range(N):
            # Orthonormal DCT-IV
            M[:, k] = np.sqrt(2.0 / N) * np.cos(np.pi * (n + 0.5) * (k + 0.5) / N)
        return M

    def _dst2_seed(self, N: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=float)
        n = np.arange(N, dtype=float)
        for k in range(N):
            M[:, k] = np.sqrt(2.0 / (N + 1.0)) * np.sin(np.pi * (n + 1.0) * (k + 1.0) / (N + 1.0))
        return M

    def _chirp_mask(self, channel: str, layer_index: int) -> np.ndarray:
        # Balanced base: first half +1, second half -1
        mask = np.ones(self.N, dtype=float)
        mask[self.N // 2 :] = -1.0
        stride = self._chirp_stride.get(channel, 1)
        shift = (layer_index * stride) % self.N
        out = np.roll(mask, shift)
        # Alternate global sign for extra diversity
        if ((layer_index + stride) % 2) == 1:
            out = -out
        return out

    def _row_index(self, channel: str, pos: int) -> int:
        return (pos + self._offsets.get(channel, 0)) % self.N

    def _compute_channel_vectors(self, pos: int, layer_index: int) -> Dict[str, np.ndarray]:
        # Build raw rows (after chirp Hadamard across coordinates)
        v: Dict[str, np.ndarray] = {}
        for ch in ['z1', 'y', 'z2', 'beta', 'theta', 'e', 'post']:
            B = self._B_dict[ch]
            r = self._row_index(ch, pos)
            mask = self._chirp_mask(ch, layer_index)
            v[ch] = B[r, :] * mask

        # Tri-QR for local axes
        M3 = np.vstack([v['z1'], v['y'], v['z2']]).T  # (N,3)
        U3, _ = np.linalg.qr(M3)
        U3 = U3[:, :3]
        u1, u2, u3 = U3[:, 0], U3[:, 1], U3[:, 2]

        # Complement projections for {beta, theta, e, post}
        def proj_perp(w: np.ndarray) -> np.ndarray:
            return w - U3 @ (U3.T @ w)

        w_beta = proj_perp(v['beta'])
        w_theta = proj_perp(v['theta'])
        w_e = proj_perp(v['e'])
        w_post = proj_perp(v['post'])

        M = np.vstack([w_beta, w_theta, w_e, w_post]).T  # (N,4)
        # Conditioning check and deterministic remediation
        norms = np.array([np.linalg.norm(w_beta), np.linalg.norm(w_theta), np.linalg.norm(w_e), np.linalg.norm(w_post)])
        eps = 1e-6 * float(np.median(norms))

        def well_conditioned(M_: np.ndarray) -> bool:
            G = M_.T @ M_ + eps * np.eye(4)
            s = np.linalg.svd(G, compute_uv=False)
            return bool(s.min() >= self._svd_cond_threshold)

        M_work = M.copy()
        hops = 0
        while not well_conditioned(M_work) and hops < self._max_hops:
            pos = (pos + self._hop_shift) % self.N
            # rebuild with hopped rows
            v_h: Dict[str, np.ndarray] = {}
            for ch in ['beta', 'theta', 'e', 'post']:
                B = self._B_dict[ch]
                r = self._row_index(ch, pos)
                mask = self._chirp_mask(ch, layer_index)
                v_h[ch] = B[r, :] * mask
            w_beta = proj_perp(v_h['beta'])
            w_theta = proj_perp(v_h['theta'])
            w_e = proj_perp(v_h['e'])
            w_post = proj_perp(v_h['post'])
            M_work = np.vstack([w_beta, w_theta, w_e, w_post]).T
            hops += 1

        # Orthonormalize to U4
        if well_conditioned(M_work):
            U4 = self._mgs_orthonormalize([M_work[:, 0], M_work[:, 1], M_work[:, 2], M_work[:, 3]])
            U4_mat = np.vstack(U4).T  # (N,4)
        else:
            # SVD fallback
            U_svd, _, _ = np.linalg.svd(M_work, full_matrices=False)
            # Ensure (N,4)
            if U_svd.shape[1] < 4:
                pad = np.eye(self.N)[:, : (4 - U_svd.shape[1])]
                U4_mat = np.hstack([U_svd, pad])[:, :4]
            else:
                U4_mat = U_svd[:, :4]

        # Layer orthogonal mixer R_mix^(ell)
        Rmix = self._layer_mixer_matrix(layer_index)
        U4_rot = U4_mat @ Rmix  # rotated columns

        u_beta, u_theta, u_e, u_post = U4_rot[:, 0], U4_rot[:, 1], U4_rot[:, 2], U4_rot[:, 3]
        return {'z1': u1, 'y': u2, 'z2': u3, 'beta': u_beta, 'theta': u_theta, 'e': u_e, 'post': u_post}

    def _mgs_orthonormalize(self, vecs: List[np.ndarray]) -> List[np.ndarray]:
        U: List[np.ndarray] = []
        for v in vecs:
            w = v.astype(float).copy()
            for u in U:
                w = w - (u @ w) * u
            nrm = np.linalg.norm(w)
            if nrm < 1e-12:
                # deterministic small fallback direction
                # use a simple ramp then orthogonalize
                ramp = np.linspace(-1.0, 1.0, self.N)
                for u in U:
                    ramp = ramp - (u @ ramp) * u
                nrm2 = np.linalg.norm(ramp)
                w = ramp / (nrm2 if nrm2 > 0 else 1.0)
            else:
                w = w / nrm
            U.append(w)
        return U

    def _layer_mixer_matrix(self, layer_index: int) -> np.ndarray:
        # Givens rotations on column space indices (0,1),(1,2),(2,3),(0,3)
        pairs = [(0, 1), (1, 2), (2, 3), (0, 3)]
        alphas = [1, 2, 1, 1]
        sign = -1.0 if (layer_index % 2 == 1) else 1.0
        angles = [sign * a * np.pi / 13.0 for a in alphas]
        R = np.eye(4)
        for (i, j), phi in zip(pairs, angles):
            G = np.eye(4)
            c = np.cos(phi)
            s = np.sin(phi)
            G[i, i] = c
            G[j, j] = c
            G[i, j] = -s
            G[j, i] = s
            R = R @ G
        return R

    def _angle_linear(self, u: np.ndarray, xt: np.ndarray, channel: str) -> float:
        # channel target
        if channel == 'z1':
            t = self.t_z1
        elif channel == 'y':
            t = self.t_y
        elif channel == 'z2':
            t = self.t_z2
        elif channel == 'beta':
            t = self.t_beta
        elif channel == 'theta':
            t = self.t_theta
        elif channel == 'e':
            t = self.t_edge
        elif channel == 'post':
            t = self.t_post
        else:
            t = self.t_z1
        # covariance-weighted norm proxy for std(u^T x)
        us = self.Sigma @ u
        denom = float(np.sqrt(max(u @ us, 1e-18)))
        c = max(self.c_min, t / (2.0 * np.pi * denom))
        return 2.0 * np.pi * c * float(u @ xt)
