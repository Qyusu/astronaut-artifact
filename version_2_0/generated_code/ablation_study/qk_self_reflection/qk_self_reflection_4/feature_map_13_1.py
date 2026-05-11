import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Dict, List, Tuple


class CWHIPZYZTriQROrthoC4FeatureMap(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑TriQR⊥+C4‑ORTHO feature map (deterministic, Q‑agnostic).

    - Local single‑qubit block: RX(pi/2) -> RZ(theta_z1) -> RY(theta_y) -> RZ(theta_z2) -> RZ(theta_post)
    - Two‑qubit block: symmetric RZ wrappers around IsingXY plus small ZZ phase per active edge
    - Deterministic re‑upload with balanced chirp masks
    - Tri‑QR for local axes, C4‑ORTHO (modified Gram‑Schmidt) on complement for entangler/post channels
    - Optional equivariance projection via twirling over block‑cyclic permutations

    Args:
        n_qubits (int): number of qubits
        repeats (int, optional): deterministic re‑upload repeats R. Defaults to 2.
        use_equivariance (bool, optional): enable equivariance twirling. Defaults to False.
        equivariance_block (int, optional): block size for cyclic twirling when enabled. Defaults to 8.
        cov_matrix (Optional[np.ndarray], optional): empirical covariance (80x80). If None, uses (1/12)I. Defaults to None.
        t_local (float, optional): target phase norm for local angles (z1,y,z2). Defaults to 0.45.
        t_beta (float, optional): target phase norm for entangler frame rot beta. Defaults to 0.25.
        t_theta (float, optional): target phase norm for entangler delta (small). Defaults to 0.07.
        t_edge (float, optional): target phase norm for ZZ edge. Defaults to 0.05.
        t_post (float, optional): target phase norm for post RZ injection. Defaults to 0.20.
        lmax_local (float, optional): Lipschitz cap for local angles. Defaults to 0.60.
        lmax_ent (float, optional): Lipschitz cap for entangler delta. Defaults to 0.15.
        lmax_edge (float, optional): Lipschitz cap for ZZ edge. Defaults to 0.12.
        c_min (float, optional): minimum encoding scale. Defaults to 1e-4.
        ring_entanglement (bool, optional): use ring entanglement among active wires per layer. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        repeats: int = 2,
        use_equivariance: bool = False,
        equivariance_block: int = 8,
        cov_matrix: Optional[np.ndarray] = None,
        t_local: float = 0.45,
        t_beta: float = 0.25,
        t_theta: float = 0.07,
        t_edge: float = 0.05,
        t_post: float = 0.20,
        lmax_local: float = 0.60,
        lmax_ent: float = 0.15,
        lmax_edge: float = 0.12,
        c_min: float = 1e-4,
        ring_entanglement: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.N: int = 80  # number of PCA features
        self.repeats: int = int(max(1, repeats))
        self.use_equivariance: bool = bool(use_equivariance)
        self.equivariance_block: int = int(max(1, equivariance_block))
        self.ring_entanglement: bool = bool(ring_entanglement)

        # Target norms (t_a) and Lipschitz caps (L_a^{max})
        self.t_local: float = float(t_local)
        self.t_beta: float = float(t_beta)
        self.t_theta: float = float(t_theta)
        self.t_edge: float = float(t_edge)
        self.t_post: float = float(t_post)
        self.lmax_local: float = float(lmax_local)
        self.lmax_ent: float = float(lmax_ent)
        self.lmax_edge: float = float(lmax_edge)
        self.c_min: float = float(c_min)

        # Covariance proxy for Lipschitz caps (fallback to (1/12)I)
        if cov_matrix is None:
            self.Sigma: np.ndarray = (1.0 / 12.0) * np.eye(self.N)
        else:
            cov = np.array(cov_matrix, dtype=float)
            if cov.shape != (self.N, self.N):
                # fallback to identity-scaled if shape mismatch
                self.Sigma = (1.0 / 12.0) * np.eye(self.N)
            else:
                # ensure symmetry and PSD-ish (simple symmetrization)
                self.Sigma = 0.5 * (cov + cov.T)

        # Precompute channel basis (orthonormal columns); single deterministic DCT basis used for all channels
        B = self._dct_basis(self.N)
        if self.use_equivariance:
            B = self._equivariance_twirling(B, block=self.equivariance_block)
        # Orthonormalize columns after optional twirling (QR)
        self.B: np.ndarray = self._qr_orthonormalize_columns(B)

        # Deterministic parameters for complement projection and fallback
        self._row_hops: List[int] = [7, 11, 13, 17, 19]
        self._max_hops: int = 5
        self._tau_proj: float = 1e-8
        self._alpha_fallback: float = 1e-3
        self._h_fixed: np.ndarray = self._hann_vector(self.N)

        # Deterministic per-channel chirp strides (pairwise coprime-ish within 80)
        self._chirp_stride: Dict[str, int] = {
            'z1': 3,
            'y': 5,
            'z2': 7,
            'beta': 11,
            'theta': 13,
            'e': 17,
            'post': 19,
        }

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data decomposed into 80 PCA features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Center to x̃ in [-0.5, 0.5]^80
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.N:
            # Gracefully handle size mismatch by truncation/padding with zeros
            if x.size > self.N:
                x = x[: self.N]
            else:
                x = np.pad(x, (0, self.N - x.size))
        xt = x - 0.5

        L = int(np.ceil(self.N / self.n_qubits))
        # Iterate deterministic re‑uploads
        for r in range(self.repeats):
            for ell in range(L):
                # Local single‑qubit blocks
                active_wires: List[int] = []
                ent_params: Dict[int, Tuple[float, float, float]] = {}

                for q in range(self.n_qubits):
                    pos = ell * self.n_qubits + q
                    if pos >= self.N:
                        continue
                    active_wires.append(q)

                    # Compute channel vectors via Tri‑QR and C4‑ORTHO with chirps
                    layer_slot = r * L + ell
                    U = self._channel_vectors(pos=pos, layer_slot=layer_slot)

                    # Angles (linear in x)
                    theta_z1 = self._angle_from_channel(U['z1'], xt, channel='z1')
                    theta_y = self._angle_from_channel(U['y'], xt, channel='y')
                    theta_z2 = self._angle_from_channel(U['z2'], xt, channel='z2')
                    theta_post = self._angle_from_channel(U['post'], xt, channel='post')
                    beta = self._angle_from_channel(U['beta'], xt, channel='beta')
                    dtheta = self._angle_from_channel(U['theta'], xt, channel='theta')
                    phi_edge = self._angle_from_channel(U['e'], xt, channel='e')
                    theta_ent = (np.pi / 4.0) + dtheta

                    # Local block (compiler‑friendly pattern)
                    qml.RX(phi=np.pi / 2.0, wires=q)
                    qml.RZ(phi=theta_z1, wires=q)
                    qml.RY(phi=theta_y, wires=q)
                    qml.RZ(phi=theta_z2, wires=q)
                    qml.RZ(phi=theta_post, wires=q)

                    ent_params[q] = (beta, theta_ent, phi_edge)

                # Two‑qubit entanglers on active edges
                if len(active_wires) >= 2:
                    pairs: List[Tuple[int, int]] = []
                    if self.ring_entanglement:
                        for i in range(len(active_wires)):
                            a = active_wires[i]
                            b = active_wires[(i + 1) % len(active_wires)]
                            # Skip wrap if layer is incomplete and ring would connect to self
                            if len(active_wires) != self.n_qubits and (i + 1) % len(active_wires) == 0:
                                # Avoid connecting last incomplete to first to keep locality
                                continue
                            pairs.append((a, b))
                    else:
                        for i in range(len(active_wires) - 1):
                            pairs.append((active_wires[i], active_wires[i + 1]))

                    for (qa, qb) in pairs:
                        if qa not in ent_params or qb not in ent_params:
                            continue
                        beta, theta_ent, phi_edge = ent_params[qa]
                        # Symmetric RZ wrappers around IsingXY and small ZZ edge phase
                        qml.RZ(phi=+0.5 * beta, wires=qa)
                        qml.RZ(phi=-0.5 * beta, wires=qb)
                        qml.IsingXY(phi=-2.0 * theta_ent, wires=[qa, qb])
                        qml.RZ(phi=-0.5 * beta, wires=qa)
                        qml.RZ(phi=+0.5 * beta, wires=qb)
                        qml.IsingZZ(phi=phi_edge, wires=[qa, qb])

    # ---------------------------
    # Internal helpers
    # ---------------------------
    def _dct_basis(self, N: int) -> np.ndarray:
        """Create an orthonormal DCT-II basis (columns) of size N x N."""
        B = np.zeros((N, N), dtype=float)
        n = np.arange(N, dtype=float)
        for k in range(N):
            alpha = np.sqrt(1.0 / N) if k == 0 else np.sqrt(2.0 / N)
            B[:, k] = alpha * np.cos(np.pi * (n + 0.5) * k / N)
        return B

    def _equivariance_twirling(self, B: np.ndarray, block: int = 8) -> np.ndarray:
        """Equivariance projection via deterministic twirling over block‑cyclic permutations.
        Acts on length‑N vectors by cyclically rotating within blocks of size 'block'.
        """
        N = B.shape[0]
        if N % block != 0:
            return B  # if not divisible, skip
        nblocks = N // block
        # Twirl columns of B
        B_t = np.zeros_like(B)
        for col in range(B.shape[1]):
            v = B[:, col].copy()
            acc = np.zeros_like(v)
            for s in range(block):  # full cyclic subgroup within each block
                w = v.reshape(nblocks, block).copy()
                w = np.roll(w, shift=s, axis=1)
                acc += w.reshape(N)
            acc /= float(block)
            B_t[:, col] = acc
        return B_t

    def _qr_orthonormalize_columns(self, M: np.ndarray) -> np.ndarray:
        Q, _ = np.linalg.qr(M)
        return Q[:, : M.shape[1]]

    def _hann_vector(self, N: int) -> np.ndarray:
        if N == 1:
            return np.array([1.0])
        n = np.arange(N, dtype=float)
        h = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / (N - 1))
        # normalize
        nrm = np.linalg.norm(h)
        return h / (nrm if nrm > 0 else 1.0)

    def _chirp_mask(self, channel: str, layer_slot: int) -> np.ndarray:
        """Deterministic balanced chirp mask in {±1}^N with exactly N/2 positives and N/2 negatives.
        Base pattern: first half +1, second half -1; then rotate and optionally flip sign.
        """
        base = np.ones(self.N, dtype=float)
        base[self.N // 2 :] = -1.0
        stride = self._chirp_stride.get(channel, 1)
        shift = (layer_slot * stride) % self.N
        mask = np.roll(base, shift)
        # Alternate global sign to diversify across slots
        if (layer_slot + stride) % 2 == 1:
            mask = -mask
        return mask

    def _row_index(self, channel: str, pos: int) -> int:
        # 0-based indices from formulas
        if channel == 'z1':
            return pos % self.N
        if channel == 'y':
            return (pos + 37) % self.N
        if channel == 'z2':
            return (pos + 53) % self.N
        if channel == 'beta':
            return (pos + 17) % self.N
        if channel == 'e':
            return (pos + 23) % self.N
        if channel == 'theta':
            return (pos + 61) % self.N
        if channel == 'post':
            return (pos + 43) % self.N
        return pos % self.N

    def _channel_vectors(self, pos: int, layer_slot: int) -> Dict[str, np.ndarray]:
        """Compute orthonormal channel vectors for a given logical position and layer slot.
        - Tri‑QR on {z1,y,z2}
        - Complement projection and C4‑ORTHO on {beta,theta,e,post}
        """
        B = self.B
        # Raw rows with chirp masks applied
        v = {}
        for ch in ['z1', 'y', 'z2', 'beta', 'theta', 'e', 'post']:
            r = self._row_index(ch, pos)
            mask = self._chirp_mask(ch, layer_slot)
            v_raw = B[r, :] * mask  # row with elementwise chirp
            v[ch] = v_raw

        # Tri‑QR for local single‑qubit axes
        M3 = np.vstack([v['z1'], v['y'], v['z2']]).T  # shape (N,3)
        U3, _ = np.linalg.qr(M3)  # (N,3)
        U3 = U3[:, :3]
        u1 = U3[:, 0]
        u2 = U3[:, 1]
        u3 = U3[:, 2]

        # Complement projection for remaining channels
        def proj_complement(w: np.ndarray) -> np.ndarray:
            return w - U3 @ (U3.T @ w)

        vecs = []
        order = ['beta', 'theta', 'e', 'post']
        for ch in order:
            w = proj_complement(v[ch])
            nrm = np.linalg.norm(w)
            if nrm < self._tau_proj:
                # deterministic row‑hopping fallback
                r0 = self._row_index(ch, pos)
                rcur = r0
                for k in range(min(self._max_hops, len(self._row_hops))):
                    rcur = (rcur + self._row_hops[k]) % self.N
                    w_try = proj_complement(B[rcur, :] * self._chirp_mask(ch, layer_slot))
                    if np.linalg.norm(w_try) >= self._tau_proj:
                        w = w_try
                        break
                # final fallback
                if np.linalg.norm(w) < self._tau_proj:
                    h = self._hann_vector(self.N)
                    h = proj_complement(h)
                    hn = np.linalg.norm(h)
                    if hn > 0:
                        h = h / hn
                    w = w + self._alpha_fallback * h
            vecs.append(w)

        # C4‑ORTHO via modified Gram‑Schmidt
        U4 = self._mgs_orthonormalize(vecs)
        u_beta, u_theta, u_e, u_post = U4[0], U4[1], U4[2], U4[3]

        return {
            'z1': u1,
            'y': u2,
            'z2': u3,
            'beta': u_beta,
            'theta': u_theta,
            'e': u_e,
            'post': u_post,
        }

    def _mgs_orthonormalize(self, vecs: List[np.ndarray]) -> List[np.ndarray]:
        U: List[np.ndarray] = []
        for v in vecs:
            w = v.astype(float).copy()
            for u in U:
                w = w - (u @ w) * u
            nrm = np.linalg.norm(w)
            if nrm < 1e-12:
                # deterministic small fallback direction
                u_fb = self._hann_vector(self.N)
                for u in U:
                    u_fb = u_fb - (u @ u_fb) * u
                nrm2 = np.linalg.norm(u_fb)
                w = (u_fb / (nrm2 if nrm2 > 0 else 1.0))
            else:
                w = w / nrm
            U.append(w)
        return U

    def _angle_from_channel(self, u: np.ndarray, xt: np.ndarray, channel: str) -> float:
        # Covariance‑weighted norm ||u||_Sigma
        us = self.Sigma @ u
        u_norm_S = float(np.sqrt(max(u @ us, 0.0)))
        denom = max(u_norm_S, 1e-12)

        # Target norms and Lipschitz caps per channel
        if channel in ('z1', 'y', 'z2'):
            t = self.t_local
            Lcap = self.lmax_local
        elif channel == 'beta':
            t = self.t_beta
            Lcap = self.lmax_local
        elif channel == 'theta':
            t = self.t_theta
            Lcap = self.lmax_ent
        elif channel == 'e':
            t = self.t_edge
            Lcap = self.lmax_edge
        elif channel == 'post':
            t = self.t_post
            Lcap = self.lmax_local
        else:
            t = self.t_local
            Lcap = self.lmax_local

        # MAD‑calibrated candidate approximated via covariance proxy (std ≈ ||u||_Sigma)
        c_mad = t / (2.0 * np.pi * denom)
        c_cap = Lcap / (2.0 * np.pi * denom)
        c = float(max(min(c_mad, c_cap), self.c_min))

        val = float(u @ xt)
        return 2.0 * np.pi * c * val
