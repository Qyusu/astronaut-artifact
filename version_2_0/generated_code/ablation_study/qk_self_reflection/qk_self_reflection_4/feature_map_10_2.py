import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Tuple


class CWHIPZYZTriQRHaarXYPostRZFeatureMap(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑TriQR⊥ + XYθ(Haar) + PostRZ (Deterministic Complement Seeds, MAD Scales).

    - Per qubit: RX(pi/2) -> RZ(θ_z1) -> RY(θ_y) -> RZ(θ_z2)
    - Entanglers: ring of IsingXY with RZ wrappers (β) and small IsingZZ edge phases, then post RZ
    - Deterministic bases with balanced chirps, Householder (QR) Tri-QR, deterministic complement seeds
    - Scales default from small-angle MAD heuristic (dataset-agnostic); can be overridden via setters
    """

    def __init__(
        self,
        n_qubits: int,
        reps: int = 2,
        xy_base_angle: float = np.pi / 4,
        target_angles: Dict[str, float] = None,
        sigma_est: float = 0.30,
        eps_rel: float = 1e-7,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits.
            reps (int, optional): repetition multiplier for L=ceil(80/Q). Defaults to 2.
            xy_base_angle (float, optional): base XY entangler angle (radians). Defaults to pi/4.
            target_angles (Dict[str,float], optional): per-channel small-angle targets. Defaults chosen below.
            sigma_est (float, optional): nominal std estimator for inner products. Defaults to 0.30.
            eps_rel (float, optional): relative threshold for stability checks. Defaults to 1e-7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = int(max(1, reps))
        self.xy_base_angle: float = float(xy_base_angle)
        self.sigma_est: float = float(sigma_est)
        self.eps_rel: float = float(eps_rel)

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
        for k in self.channels:
            if k not in target_angles:
                target_angles[k] = 0.10
        self.target_angles: Dict[str, float] = target_angles

        # robust center (default for normalized [0,1] PCA features)
        self.mu_train: np.ndarray = np.full((80,), 0.5, dtype=float)

        # Build deterministic orthonormal bases per channel
        self.B: Dict[str, np.ndarray] = {}
        self.B["z1"] = self._dct2(80)
        self.B["y"] = self._dst2(80)
        self.B["z2"] = self._dct2(80)  # reuse DCT-II with different row schedule/chirps
        self.B["beta"] = self._dct4(80)
        self.B["e"] = self._dct3(80)
        self.B["theta"] = self._haar80()
        # placeholder for post, set after seeds are built

        # strides (coprime w.r.t. 80 except z1 which uses identity stride=1 per spec '0' -> sequential)
        self.row_stride: Dict[str, int] = {
            "z1": 1,
            "y": 37,
            "z2": 53,
            "beta": 17,
            "e": 23,
            "theta": 61,
            "post": 43,
        }

        # deterministic balanced chirps (40/40), per-channel shifts
        self.base_chirp: Dict[str, np.ndarray] = {}
        base_perm = self._deterministic_permutation(80, seed=424242)
        base_mask = np.empty(80, dtype=float)
        base_mask[:40] = 1.0
        base_mask[40:] = -1.0
        base_mask = base_mask[base_perm]
        channel_seeds = {"z1": 101, "y": 211, "z2": 307, "beta": 401, "e": 503, "theta": 601, "post": 709}
        for k in self.channels:
            p = self._deterministic_permutation(80, seed=channel_seeds[k])
            self.base_chirp[k] = base_mask[p].copy()
        self.chirp_shift: Dict[str, int] = {"z1": 3, "y": 5, "z2": 7, "beta": 9, "e": 11, "theta": 13, "post": 15}

        # seed pool for deterministic complement rescue (build from concatenated bases -> orthonormal via QR)
        C = np.concatenate(
            [self.B["z1"].T, self.B["y"].T, self.B["z2"].T, self.B["beta"].T, self.B["e"].T, self.B["theta"].T],
            axis=1,
        )  # shape (80, 480)
        Q_seeds, _ = np.linalg.qr(C)
        Q_seeds = self._fix_sign_columns(Q_seeds)
        self.seed_pool: np.ndarray = Q_seeds  # columns are 80-d orthonormal seeds
        # post basis uses low-coherence seeds as rows
        self.B["post"] = Q_seeds.T.copy()

        # default MAD-based scales (approximate: q99 ~ 3*sigma)
        self.c_scale: Dict[str, float] = {}
        for k in self.channels:
            t = float(self.target_angles[k])
            sigma = self.sigma_est
            c_mad = t / (2.0 * np.pi * sigma)
            c_clip = t / (2.0 * np.pi * (3.0 * sigma))
            self.c_scale[k] = float(min(c_mad, c_clip))

        # identity tri-basis fallback for padding positions (first three std. basis vectors)
        self._E3: List[np.ndarray] = [self._std_basis_vec(80, i) for i in range(3)]

    # -------------------- public optional setters --------------------
    def set_center(self, mu: np.ndarray) -> None:
        mu = np.asarray(mu, dtype=float).reshape(-1)
        if mu.shape[0] == 80:
            self.mu_train = mu.copy()

    def set_scales(self, scales: Dict[str, float]) -> None:
        for k, v in scales.items():
            if k in self.channels:
                self.c_scale[k] = float(v)

    # -------------------- math helpers --------------------
    def _std_basis_vec(self, n: int, i: int) -> np.ndarray:
        v = np.zeros((n,), dtype=float)
        v[i] = 1.0
        return v

    def _fix_sign_rows(self, B: np.ndarray) -> np.ndarray:
        B = B.copy()
        for r in range(B.shape[0]):
            idx = int(np.argmax(np.abs(B[r, :])))
            if B[r, idx] < 0:
                B[r, :] *= -1.0
        return B

    def _fix_sign_columns(self, Q: np.ndarray) -> np.ndarray:
        Q = Q.copy()
        for c in range(Q.shape[1]):
            idx = int(np.argmax(np.abs(Q[:, c])))
            if Q[idx, c] < 0:
                Q[:, c] *= -1.0
        return Q

    def _deterministic_permutation(self, n: int, seed: int) -> np.ndarray:
        perm = np.arange(n, dtype=int)
        state = seed & 0xFFFFFFFF
        a = 1664525
        c = 1013904223
        for k in range(n):
            state = (a * state + c) & 0xFFFFFFFF
            r = int(state % n)
            perm[k], perm[r] = perm[r], perm[k]
        return perm

    def _roll_chirp(self, base: np.ndarray, shift: int) -> np.ndarray:
        return np.roll(base, shift)

    # -------------------- orthonormal bases --------------------
    def _dct2(self, n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        alpha = np.sqrt(2.0 / n) * np.ones((n, 1))
        alpha[0, 0] = np.sqrt(1.0 / n)
        B = alpha * np.cos(np.pi * (j + 0.5) * k / n)
        return self._fix_sign_rows(B)

    def _dct3(self, n: int) -> np.ndarray:
        return self._fix_sign_rows(self._dct2(n).T)

    def _dct4(self, n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        B = np.sqrt(2.0 / n) * np.cos(np.pi * (j + 0.5) * (k + 0.5) / n)
        return self._fix_sign_rows(B)

    def _dst2(self, n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        B = np.sqrt(2.0 / n) * np.sin(np.pi * (j + 0.5) * (k + 1.0) / n)
        return self._fix_sign_rows(B)

    def _haar_pow2(self, n: int) -> np.ndarray:
        # Orthonormal Haar matrix of size n=2^m (rows and columns orthonormal)
        H = np.array([[1.0]])
        while H.shape[0] < n:
            a = np.kron(H, np.array([1.0, 1.0]))
            b = np.kron(np.eye(H.shape[0]), np.array([1.0, -1.0]))
            H = (1.0 / np.sqrt(2.0)) * np.vstack([a, b])
        return H

    def _haar80(self) -> np.ndarray:
        # Construct Haar basis via 128x128 Haar, restrict to 80x80 and orthonormalize (QR)
        H128 = self._haar_pow2(128)
        M = H128[:80, :80]  # deterministic sub-block
        Q, _ = np.linalg.qr(M)
        Q = self._fix_sign_rows(Q.T).T  # ensure row sign convention
        return self._fix_sign_rows(Q)

    # -------------------- row accessors and projections --------------------
    def _get_row(self, channel: str, pos: int, layer: int) -> np.ndarray:
        idx = (pos * self.row_stride[channel]) % 80
        chirp = self._roll_chirp(self.base_chirp[channel], (layer * self.chirp_shift[channel]) % 80)
        return self.B[channel][idx, :] * chirp

    def _tri_qr(self, v1: np.ndarray, v2: np.ndarray, v3: np.ndarray) -> List[np.ndarray]:
        # Householder QR on stacked columns (80x3), deterministic sign/ordering
        A = np.stack([v1, v2, v3], axis=1)  # 80 x 3
        Q, R = np.linalg.qr(A)
        # fix column signs
        Q = self._fix_sign_columns(Q)
        # order columns by index of largest magnitude element (ascending)
        max_idx = [int(np.argmax(np.abs(Q[:, i]))) for i in range(3)]
        order = np.argsort(max_idx)
        Qord = Q[:, order]
        return [Qord[:, 0], Qord[:, 1], Qord[:, 2]]

    def _project_complement(self, w: np.ndarray, U3: List[np.ndarray]) -> np.ndarray:
        # u = (I - U3 U3^T) w, deterministic seed rescue if near-zero
        U = np.stack(U3, axis=1)  # 80 x 3
        proj = U @ (U.T @ w)
        u = w - proj
        base_norm = np.linalg.norm(w) + 1e-12
        nrm = np.linalg.norm(u)
        if nrm <= self.eps_rel * base_norm:
            # deterministic seed scan
            for j in range(self.seed_pool.shape[1]):
                s = self.seed_pool[:, j]
                u2 = s - U @ (U.T @ s)
                nrm2 = np.linalg.norm(u2)
                if nrm2 > self.eps_rel:
                    u = u2
                    nrm = nrm2
                    break
            if nrm <= self.eps_rel:
                # final regularized fallback (deterministic)
                s = self.seed_pool[:, 0]
                u = (w + 1e-3 * s) - U @ (U.T @ (w + 1e-3 * s))
                nrm = np.linalg.norm(u) + 1e-12
        return u / (nrm + 1e-12)

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != 80:
            raise ValueError("Input x must have shape (80,)")
        x_tilde = x - self.mu_train

        Q = self.n_qubits
        L_base = int(np.ceil(80 / max(1, Q)))
        L_total = L_base * self.reps

        for layer in range(L_total):
            U3_list: List[List[np.ndarray]] = []
            local_angles: List[Tuple[float, float, float]] = []

            # build local U3 and angles per qubit
            for q in range(Q):
                pos = layer * Q + q
                if pos < 80:
                    v_z1 = self._get_row("z1", pos=pos, layer=layer)
                    v_y = self._get_row("y", pos=pos, layer=layer)
                    v_z2 = self._get_row("z2", pos=pos, layer=layer)
                    u1, u2, u3 = self._tri_qr(v_z1, v_y, v_z2)
                    U3_list.append([u1, u2, u3])

                    th_z1 = 2.0 * np.pi * self.c_scale["z1"] * float(np.dot(u1, x_tilde))
                    th_y = 2.0 * np.pi * self.c_scale["y"] * float(np.dot(u2, x_tilde))
                    th_z2 = 2.0 * np.pi * self.c_scale["z2"] * float(np.dot(u3, x_tilde))
                else:
                    U3_list.append(self._E3)
                    th_z1 = 0.0
                    th_y = 0.0
                    th_z2 = 0.0
                local_angles.append((th_z1, th_y, th_z2))

            # local single-qubit blocks
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
                th_z1, th_y, th_z2 = local_angles[q]
                qml.RZ(phi=th_z1, wires=q)
                qml.RY(phi=th_y, wires=q)
                qml.RZ(phi=th_z2, wires=q)

            # entangler parameters per qubit position
            beta_arr = []
            dtheta_arr = []
            phi_edge_arr = []
            post_arr = []
            for q in range(Q):
                pos = layer * Q + q
                U3 = U3_list[q]
                if pos < 80:
                    w_beta = self._get_row("beta", pos=pos, layer=layer)
                    u_beta = self._project_complement(w_beta, U3)
                    beta = 2.0 * np.pi * self.c_scale["beta"] * float(np.dot(u_beta, x_tilde))

                    w_theta = self._get_row("theta", pos=pos, layer=layer)
                    u_theta = self._project_complement(w_theta, U3)
                    dtheta = 2.0 * np.pi * self.c_scale["theta"] * float(np.dot(u_theta, x_tilde))

                    w_e = self._get_row("e", pos=pos, layer=layer)
                    u_e = self._project_complement(w_e, U3)
                    phi_edge = 2.0 * np.pi * self.c_scale["e"] * float(np.dot(u_e, x_tilde))

                    w_post = self._get_row("post", pos=pos, layer=layer)
                    u_post = self._project_complement(w_post, U3)
                    th_post = 2.0 * np.pi * self.c_scale["post"] * float(np.dot(u_post, x_tilde))
                else:
                    beta = 0.0
                    dtheta = 0.0
                    phi_edge = 0.0
                    th_post = 0.0
                beta_arr.append(beta)
                dtheta_arr.append(dtheta)
                phi_edge_arr.append(phi_edge)
                post_arr.append(th_post)

            # ring of XY with Z wrappers and ZZ edges
            for q in range(Q):
                qn = (q + 1) % Q
                qml.RZ(phi=beta_arr[q], wires=qn)
                qml.IsingXY(phi=self.xy_base_angle + dtheta_arr[q], wires=[q, qn])
                qml.RZ(phi=-beta_arr[q], wires=qn)
                qml.IsingZZ(phi=phi_edge_arr[q], wires=[q, qn])

            # post reinjection
            for q in range(Q):
                qml.RZ(phi=post_arr[q], wires=q)
