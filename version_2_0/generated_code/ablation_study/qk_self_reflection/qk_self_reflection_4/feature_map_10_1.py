import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Tuple


class CWHIPZYZTriQRXYPostRZFeatureMap(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑TriQR⊥ + XYθ + PostRZ (MAD‑Calibrated, Column‑Chirps) feature map.

    Implements a dynamic feature map for any number of qubits using:
    - Per-qubit RX(pi/2) -> RZ(θz1) -> RY(θy) -> RZ(θz2) with Tri-QR orthonormalization.
    - Ring of IsingXY entanglers with Z-wrappers, small ZZ edge terms, and post-entangler RZ reinjection.
    - Deterministic, balanced chirp masks and orthonormal bases.

    Notes:
    - Works for arbitrary self.n_qubits and input x of shape (80,).
    - Defaults provide small-angle conditioning expected to be effective on normalized PCA features in [0,1].
    - A simple deterministic calibration-free variant is implemented (center at 0.5 and fixed scales derived from target angles).
      If external calibration is available, users can set self.mu_train and self.c_scale per channel before usage.
    """

    def __init__(
        self,
        n_qubits: int,
        reps: int = 2,
        xy_base_angle: float = np.pi / 4,
        target_angles: Dict[str, float] = None,
        sigma_est: float = 0.30,
        c_clip: float = 1.0,
        eps_rel: float = 1e-7,
        hop_K: int = 3,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            reps (int, optional): layer repetition multiplier. Defaults to 2.
            xy_base_angle (float, optional): base XY rotation (radians). Defaults to pi/4.
            target_angles (Dict[str,float], optional): per-channel small-angle targets (radians). Defaults chosen for stability.
            sigma_est (float, optional): nominal std estimator for inner products after normalization. Defaults to 0.30.
            c_clip (float, optional): clip factor for worst-case angle. Defaults to 1.0.
            eps_rel (float, optional): relative threshold for numerical stability. Defaults to 1e-7.
            hop_K (int, optional): max deterministic row hops for complement rescue. Defaults to 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = int(max(1, reps))
        self.xy_base_angle: float = float(xy_base_angle)
        self.sigma_est: float = float(sigma_est)
        self.c_clip: float = float(c_clip)
        self.eps_rel: float = float(eps_rel)
        self.hop_K: int = int(max(1, hop_K))

        # channels
        self.channels: Tuple[str, ...] = ("z1", "y", "z2", "beta", "e", "theta", "post")

        # default small-angle targets (radians)
        if target_angles is None:
            target_angles = {
                "z1": 0.20,
                "y": 0.14,
                "z2": 0.11,
                "beta": 0.12,
                "e": 0.11,
                "theta": 0.08,
                "post": 0.07,
            }
        # ensure all channels present
        for k in self.channels:
            if k not in target_angles:
                target_angles[k] = 0.10
        self.target_angles: Dict[str, float] = target_angles

        # scaling factors per channel (calibration-free default)
        # c_a = min( t / (2π σ), t*c_clip / (2π*q99) ). Here we approximate q99≈3σ and use c_clip default.
        self.c_scale: Dict[str, float] = {}
        for k in self.channels:
            t = self.target_angles[k]
            sigma = self.sigma_est
            c_mad = t / (2.0 * np.pi * sigma)
            c_clip_term = (t * self.c_clip) / (2.0 * np.pi * (3.0 * sigma))
            self.c_scale[k] = float(min(c_mad, c_clip_term))

        # robust center (training median/mean). Default to 0.5 for normalized [0,1]
        self.mu_train: np.ndarray = np.full((80,), 0.5, dtype=float)

        # deterministic orthonormal bases for all channels (re-use same base, different row schedules)
        self.B: np.ndarray = self._build_orthonormal_basis_80()

        # per-channel strides (coprime with 80), chirp shifts, and hop strides
        self.row_stride: Dict[str, int] = {
            "z1": 7,
            "y": 9,
            "z2": 11,
            "beta": 13,
            "e": 17,
            "theta": 19,
            "post": 23,
        }
        self.chirp_shift: Dict[str, int] = {
            "z1": 3,
            "y": 5,
            "z2": 7,
            "beta": 9,
            "e": 11,
            "theta": 13,
            "post": 15,
        }
        self.hop_stride: Dict[str, int] = {
            "z1": 29,
            "y": 31,
            "z2": 33,
            "beta": 35,
            "e": 37,
            "theta": 39,
            "post": 41,
        }

        # per-channel base chirps: balanced +/-1 sequences, deterministic
        self.base_chirp: Dict[str, np.ndarray] = {}
        base_perm = self._deterministic_permutation(80, seed=57721)
        base_mask = np.empty(80, dtype=int)
        base_mask[:40] = 1
        base_mask[40:] = -1
        base_mask = base_mask[base_perm]
        # derive per-channel masks via channel-specific permutations (deterministic)
        channel_seeds = {
            "z1": 101,
            "y": 211,
            "z2": 307,
            "beta": 401,
            "e": 503,
            "theta": 601,
            "post": 709,
        }
        for k in self.channels:
            p = self._deterministic_permutation(80, seed=channel_seeds[k])
            self.base_chirp[k] = base_mask[p].astype(float)

    # -------------------- helper builders --------------------
    def _build_orthonormal_basis_80(self) -> np.ndarray:
        # Build deterministic full-rank matrix and QR to get 80x80 orthonormal basis
        n = 80
        i = np.arange(1, n + 1, dtype=float)[:, None]
        j = np.arange(1, n + 1, dtype=float)[None, :]
        alpha = 0.039788735772973836  # irrational-like constants
        beta = 0.07194244604316545
        M = np.sin(alpha * i * j) + np.cos(beta * (i + 2.0 * j))
        # small diagonal bump for numerical stability
        M += np.eye(n) * 1e-6
        Q, _ = np.linalg.qr(M)
        # ensure right-handed sign consistency
        # normalize rows (they are orthonormal columns; use Q^T to get row-orthonormal). We'll work with rows of B.
        B = Q.T.copy()
        return B

    def _deterministic_permutation(self, n: int, seed: int) -> np.ndarray:
        # Simple LCG-based permutation (Knuth multiplicative method variant)
        perm = np.arange(n, dtype=int)
        state = seed & 0xFFFFFFFF
        a = 1664525
        c = 1013904223
        for k in range(n):
            state = (a * state + c) & 0xFFFFFFFF
            r = state % n
            # swap
            perm[k], perm[r] = perm[r], perm[k]
        return perm

    def _roll_chirp(self, base: np.ndarray, shift: int) -> np.ndarray:
        return np.roll(base, shift)

    def _get_row(self, channel: str, pos: int, layer: int) -> np.ndarray:
        # Select row index with stride and apply layer-dependent chirp
        idx = (pos * self.row_stride[channel]) % 80
        chirp = self._roll_chirp(self.base_chirp[channel], (layer * self.chirp_shift[channel]) % 80)
        v = self.B[idx, :] * chirp
        return v

    def _mgs_orthonormalize(self, vectors: List[np.ndarray]) -> List[np.ndarray]:
        U: List[np.ndarray] = []
        for v in vectors:
            u = v.astype(float).copy()
            for prev in U:
                u = u - np.dot(prev, u) * prev
            nrm = np.linalg.norm(u)
            if nrm <= self.eps_rel * (np.linalg.norm(v) + 1e-12):
                # near-dependent; return zero vector; caller handles rescue
                U.append(np.zeros_like(u))
            else:
                U.append(u / nrm)
        return U

    def _tri_qr_rescue(self, v1: np.ndarray, v2: np.ndarray, v3: np.ndarray, layer: int, pos: int) -> List[np.ndarray]:
        # Modified Gram-Schmidt with deterministic rescue when near-dependent
        U = self._mgs_orthonormalize([v1, v2, v3])
        # rescue any zero-like vectors deterministically from pool via hops
        pool_stride = 43  # coprime with 80
        for k in range(3):
            if np.linalg.norm(U[k]) < self.eps_rel:
                # attempt K hops on the corresponding channel order
                ch = ("z1", "y", "z2")[k]
                base_idx = (pos * self.row_stride[ch]) % 80
                for h in range(1, self.hop_K + 1):
                    idx = (base_idx + h * pool_stride) % 80
                    chirp = self._roll_chirp(self.base_chirp[ch], (layer * self.chirp_shift[ch]) % 80)
                    cand = self.B[idx, :] * chirp
                    # re-orth against existing U
                    u = cand.copy()
                    for t in range(k):
                        u = u - np.dot(U[t], u) * U[t]
                    nrm = np.linalg.norm(u)
                    if nrm > self.eps_rel * (np.linalg.norm(cand) + 1e-12):
                        U[k] = u / nrm
                        break
                # if still too small, use a fixed deterministic rescue vector
                if np.linalg.norm(U[k]) < self.eps_rel:
                    idx = (base_idx + 17) % 80
                    chirp = self._roll_chirp(self.base_chirp[ch], (layer * self.chirp_shift[ch]) % 80)
                    r_res = self.B[idx, :] * chirp
                    u = r_res.copy()
                    for t in range(k):
                        u = u - np.dot(U[t], u) * U[t]
                    nrm = np.linalg.norm(u) + 1e-12
                    U[k] = u / nrm
        return U

    def _project_complement(self, w: np.ndarray, U3: List[np.ndarray], channel: str, layer: int, pos: int) -> np.ndarray:
        # Project onto orthogonal complement of span(U3) with deterministic rescue
        u = w.copy()
        for b in U3:
            u = u - np.dot(b, u) * b
        base_norm = np.linalg.norm(w) + 1e-12
        nrm = np.linalg.norm(u)
        if nrm <= self.eps_rel * base_norm:
            # deterministic row hops
            base_idx = (pos * self.row_stride[channel]) % 80
            for h in range(1, self.hop_K + 1):
                idx = (base_idx + h * self.hop_stride[channel]) % 80
                chirp = self._roll_chirp(self.base_chirp[channel], (layer * self.chirp_shift[channel]) % 80)
                cand = self.B[idx, :] * chirp
                u2 = cand.copy()
                for b in U3:
                    u2 = u2 - np.dot(b, u2) * b
                nrm2 = np.linalg.norm(u2)
                if nrm2 > self.eps_rel * (np.linalg.norm(cand) + 1e-12):
                    u = u2
                    nrm = nrm2
                    break
            # final deterministic rescue if needed
            if nrm <= self.eps_rel * base_norm:
                idx = (base_idx + 23) % 80
                chirp = self._roll_chirp(self.base_chirp[channel], (layer * self.chirp_shift[channel]) % 80)
                r_res = self.B[idx, :] * chirp
                u = u + 1e-6 * r_res
                for b in U3:
                    u = u - np.dot(b, u) * b
                nrm = np.linalg.norm(u) + 1e-12
        return u / (nrm + 1e-12)

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # center and clip to guard against numerical outliers
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != 80:
            raise ValueError("Input x must have shape (80,)")
        x_tilde = x - self.mu_train

        Q = self.n_qubits
        L_base = int(np.ceil(80 / max(1, Q)))
        L_total = L_base * self.reps

        # For each layer, compute U3 per qubit first, then apply local and entangling gates
        for layer in range(L_total):
            U3_per_qubit: List[List[np.ndarray]] = []
            thetas_local: List[Tuple[float, float, float]] = []

            # build local bases and angles per qubit
            for q in range(Q):
                pos = layer * Q + q
                if pos < 80:
                    v_z1 = self._get_row("z1", pos=pos, layer=layer)
                    v_y = self._get_row("y", pos=pos, layer=layer)
                    v_z2 = self._get_row("z2", pos=pos, layer=layer)

                    U1, U2, U3 = self._tri_qr_rescue(v_z1, v_y, v_z2, layer=layer, pos=pos)
                    U3_per_qubit.append([U1, U2, U3])

                    s1 = float(np.dot(U1, x_tilde))
                    s2 = float(np.dot(U2, x_tilde))
                    s3 = float(np.dot(U3, x_tilde))

                    th_z1 = 2.0 * np.pi * self.c_scale["z1"] * s1
                    th_y = 2.0 * np.pi * self.c_scale["y"] * s2
                    th_z2 = 2.0 * np.pi * self.c_scale["z2"] * s3
                else:
                    # positions beyond 80 carry zero data dependence
                    U3_per_qubit.append([np.eye(80)[0], np.eye(80)[1], np.eye(80)[2]])  # dummy orthonormal set
                    th_z1 = 0.0
                    th_y = 0.0
                    th_z2 = 0.0

                thetas_local.append((th_z1, th_y, th_z2))

            # Apply local single-qubit blocks
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
                th_z1, th_y, th_z2 = thetas_local[q]
                qml.RZ(phi=th_z1, wires=q)
                qml.RY(phi=th_y, wires=q)
                qml.RZ(phi=th_z2, wires=q)

            # Prepare entangler parameters and post-RZ
            beta_list: List[float] = []
            dtheta_list: List[float] = []
            phi_edge_list: List[float] = []
            theta_post_list: List[float] = []

            for q in range(Q):
                pos = layer * Q + q
                U_local = U3_per_qubit[q]
                if pos < 80:
                    # beta wrapper
                    w_beta = self._get_row("beta", pos=pos, layer=layer)
                    u_beta = self._project_complement(w_beta, U_local, channel="beta", layer=layer, pos=pos)
                    s_beta = float(np.dot(u_beta, x_tilde))
                    beta = 2.0 * np.pi * self.c_scale["beta"] * s_beta

                    # delta theta for XY
                    w_theta = self._get_row("theta", pos=pos, layer=layer)
                    u_theta = self._project_complement(w_theta, U_local, channel="theta", layer=layer, pos=pos)
                    s_theta = float(np.dot(u_theta, x_tilde))
                    dtheta = 2.0 * np.pi * self.c_scale["theta"] * s_theta

                    # small ZZ edge
                    w_e = self._get_row("e", pos=pos, layer=layer)
                    u_e = self._project_complement(w_e, U_local, channel="e", layer=layer, pos=pos)
                    s_e = float(np.dot(u_e, x_tilde))
                    phi_edge = 2.0 * np.pi * self.c_scale["e"] * s_e

                    # post RZ
                    w_post = self._get_row("post", pos=pos, layer=layer)
                    u_post = self._project_complement(w_post, U_local, channel="post", layer=layer, pos=pos)
                    s_post = float(np.dot(u_post, x_tilde))
                    theta_post = 2.0 * np.pi * self.c_scale["post"] * s_post
                else:
                    beta = 0.0
                    dtheta = 0.0
                    phi_edge = 0.0
                    theta_post = 0.0

                beta_list.append(beta)
                dtheta_list.append(dtheta)
                phi_edge_list.append(phi_edge)
                theta_post_list.append(theta_post)

            # Apply ring of XY with Z wrappers and ZZ edges
            for q in range(Q):
                q_next = (q + 1) % Q
                # Z wrapper on q_next, XY on (q, q_next), then inverse Z on q_next
                qml.RZ(phi=beta_list[q], wires=q_next)
                qml.IsingXY(phi=self.xy_base_angle + dtheta_list[q], wires=[q, q_next])
                qml.RZ(phi=-beta_list[q], wires=q_next)
                # small ZZ edge
                qml.IsingZZ(phi=phi_edge_list[q], wires=[q, q_next])

            # Post-entangler RZ on each qubit
            for q in range(Q):
                qml.RZ(phi=theta_post_list[q], wires=q)
