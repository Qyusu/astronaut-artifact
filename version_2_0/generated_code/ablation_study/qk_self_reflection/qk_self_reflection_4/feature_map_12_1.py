import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Optional, Tuple


class CWHIPZYZTriQRSYMpackFeatureMap(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑TriQR⊥‑SYMpack feature map (MAD‑Calibrated defaults, Symmetric XY, Canonical Packaging).

    Deterministic, Q-agnostic implementation following the provided design. Angles are linear
    inner products with fixed, non-trainable bases and chirps. Calibration constants default to
    target small-angle scales assuming unit-MAD. If training-time calibration is desired, users can
    set self.mu and self.c_map prior to circuit use.

    Args:
        n_qubits (int): number of qubits
        repeat (int, optional): number of times to repeat the full L-layer tiling. Defaults to 1.
        tau (float, optional): acceptance threshold for complement norm in greedy row selection. Defaults to 1e-8.
        K_candidates (int, optional): max candidate attempts in greedy row selection. Defaults to 12.
        alpha_reg (float, optional): small regularizer added if complement norm remains too small. Defaults to 1e-7.
        delta_theta_max (float, optional): clamp for |δθ| around π/4; default π/24. Defaults to np.pi/24.
    """

    def __init__(
        self,
        n_qubits: int,
        repeat: int = 1,
        tau: float = 1e-8,
        K_candidates: int = 12,
        alpha_reg: float = 1e-7,
        delta_theta_max: float = np.pi / 24.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.repeat: int = int(max(1, repeat))
        self.tau: float = float(tau)
        self.K_candidates: int = int(max(1, K_candidates))
        self.alpha_reg: float = float(alpha_reg)
        self.delta_theta_max: float = float(delta_theta_max)

        # fixed design constants
        self.N: int = 80  # PCA feature count
        self.theta0: float = np.pi / 4.0

        # target small-angle scales (t_a), deterministic defaults
        self.t_map: Dict[str, float] = {
            "z1": 0.20,
            "y": 0.14,
            "z2": 0.11,
            "beta": 0.12,
            "e": 0.11,
            "post": 0.07,
            # θ channel target kept small; design clamps by delta_theta_max as well
            "theta": 0.08,
        }
        # default non-trainable linear scale coefficients assuming unit-MAD (σ=1)
        # c_a = t_a / (2π σ_a); here σ_a=1 by default
        self.c_map: Dict[str, float] = {k: self.t_map[k] / (2.0 * np.pi) for k in self.t_map}

        # mean for centering x (can be replaced by training mean)
        self.mu: np.ndarray = np.zeros(self.N, dtype=float)

        # fixed, deterministic unit regularizer direction h_fixed
        h = np.sin(2 * np.pi * np.arange(self.N) / self.N) + 0.3 * np.cos(2 * np.pi * 3 * np.arange(self.N) / self.N)
        h_norm = np.linalg.norm(h)
        self.h_fixed: np.ndarray = h / (h_norm if h_norm > 0 else 1.0)

        # deterministic bases (80x80) with low mutual coherence mix
        self.B: Dict[str, np.ndarray] = {
            # local ZYZ block
            "z1": self._build_dct2(self.N),
            "y": self._build_dst2(self.N),
            "z2": self._build_dct4(self.N),
            # two-qubit/post channels
            "beta": self._build_dst4(self.N),
            "e": self._build_dct2(self.N),
            # θ localized block basis and post QR will be constructed deterministically
        }
        self.B["theta"] = self._build_localized_theta_basis(self.N)
        self.B["post"] = self._build_post_basis(self.N)

        # canonical per-channel row-offsets (r_a = (pos + offset[a]) mod N)
        self.row_offset: Dict[str, int] = {
            "z1": 0,
            "y": 11,
            "z2": 23,
            "beta": 5,
            "theta": 37,
            "e": 41,
            "post": 53,
        }
        # coprime layer strides for chirp rolls (w.r.t. 80)
        self.chirp_stride: Dict[str, int] = {
            "z1": 1,
            "y": 3,
            "z2": 7,
            "beta": 9,
            "theta": 11,
            "e": 13,
            "post": 17,
        }
        # candidate row stride for greedy selection (coprime to 80)
        self.candidate_stride: int = 19

    # --------------- Basis builders (orthonormal rows) ---------------
    def _build_dct2(self, N: int) -> np.ndarray:
        B = np.zeros((N, N), dtype=float)
        for k in range(N):
            norm = np.sqrt(1.0 / N) if k == 0 else np.sqrt(2.0 / N)
            for n in range(N):
                B[k, n] = norm * np.cos(np.pi / N * (n + 0.5) * k)
        return B

    def _build_dst2(self, N: int) -> np.ndarray:
        B = np.zeros((N, N), dtype=float)
        norm = np.sqrt(2.0 / N)
        for k in range(N):
            for n in range(N):
                B[k, n] = norm * np.sin(np.pi / N * (n + 0.5) * (k + 1))
        return B

    def _build_dct4(self, N: int) -> np.ndarray:
        B = np.zeros((N, N), dtype=float)
        norm = np.sqrt(2.0 / N)
        for k in range(N):
            for n in range(N):
                B[k, n] = norm * np.cos(np.pi / N * (n + 0.5) * (k + 0.5))
        return B

    def _build_dst4(self, N: int) -> np.ndarray:
        B = np.zeros((N, N), dtype=float)
        norm = np.sqrt(2.0 / N)
        for k in range(N):
            for n in range(N):
                B[k, n] = norm * np.sin(np.pi / N * (n + 0.5) * (k + 0.5))
        return B

    def _build_localized_theta_basis(self, N: int) -> np.ndarray:
        # 8 blocks of 10; deterministic seeds -> QR (Modified GS) to orthonormal rows
        B = np.zeros((N, N), dtype=float)
        rows: List[np.ndarray] = []
        for b in range(8):
            start = b * 10
            idx = np.arange(N)
            # localized window
            w = np.zeros(N)
            w[start : start + 10] = 1.0
            # seeds: low-freq cos/sin localized
            s1 = w * np.cos(2 * np.pi * (idx - start + 0.5) / 20.0)
            s2 = w * np.sin(2 * np.pi * (idx - start + 0.5) / 20.0)
            s3 = w * np.cos(2 * np.pi * (idx - start + 0.5) / 10.0)
            s4 = w * np.sin(2 * np.pi * (idx - start + 0.5) / 10.0)
            block_seeds = [w, s1, s2, s3, s4]
            # fill remaining with shifted cos seeds deterministically
            for m in range(5):
                block_seeds.append(w * np.cos(2 * np.pi * (m + 1) * (idx - start + 0.5) / 30.0))
            # Orthonormalize block rows and append
            block_rows = self._mgs(block_seeds, prior=None, target_count=10)
            rows.extend(block_rows)
        # rows now has 80 vectors; stack as rows
        for k in range(N):
            B[k, :] = rows[k]
        return B

    def _build_post_basis(self, N: int) -> np.ndarray:
        # Deterministic seeds: square waves + low-frequency cosines, then MGS to orthonormal rows
        idx = np.arange(N)
        seeds: List[np.ndarray] = []
        # square waves at different duty cycles/phases
        for duty in [0.5, 0.25, 0.75]:
            sw = ((idx % int(1.0 / (1e-9 + (1 - duty)))) < int(duty * (1.0 / (1e-9 + (1 - duty))))) * 2 - 1
            # ensure zero-mean and unit-norm after MGS
            seeds.append(sw.astype(float))
        # deterministic cosines
        for f in [1, 2, 3, 5, 7, 11, 13, 17]:
            seeds.append(np.cos(2 * np.pi * f * (idx + 0.5) / N))
        # add some sines
        for f in [1, 3, 4, 6, 9, 10]:
            seeds.append(np.sin(2 * np.pi * f * (idx + 0.5) / N))
        # complete with DCT-II rows to span
        dct2 = self._build_dct2(N)
        for k in range(N):
            seeds.append(dct2[k, :].copy())
        B = np.zeros((N, N), dtype=float)
        rows = self._mgs(seeds, prior=None, target_count=N)
        for k in range(N):
            B[k, :] = rows[k]
        return B

    # --------------- Linear algebra utilities ---------------
    def _mgs(
        self,
        vectors: List[np.ndarray],
        prior: Optional[List[np.ndarray]] = None,
        target_count: Optional[int] = None,
    ) -> List[np.ndarray]:
        # Deterministic Modified Gram-Schmidt with sign rule
        ortho: List[np.ndarray] = []
        added = 0
        for v in vectors:
            w = v.astype(float).copy()
            if prior is not None:
                for u in prior:
                    w = w - np.dot(u, w) * u
            for u in ortho:
                w = w - np.dot(u, w) * u
            nrm = np.linalg.norm(w)
            if nrm <= 1e-14:
                # inject a small deterministic component along h_fixed and continue
                w = w + 1e-9 * self.h_fixed
                if prior is not None:
                    for u in prior:
                        w = w - np.dot(u, w) * u
                for u in ortho:
                    w = w - np.dot(u, w) * u
                nrm = np.linalg.norm(w)
                if nrm <= 1e-14:
                    continue
            w = w / nrm
            # sign rule: largest magnitude element positive
            idx_max = int(np.argmax(np.abs(w)))
            if w[idx_max] < 0:
                w = -w
            ortho.append(w)
            added += 1
            if target_count is not None and added >= target_count:
                break
        return ortho

    def _chirp(self, channel: str, layer_index: int) -> np.ndarray:
        # balanced +/-1 mask with 40 ones and 40 minus ones, rolled by coprime stride
        base = np.ones(self.N)
        base[40:] = -1.0
        shift = ((layer_index - 1) * self.chirp_stride[channel]) % self.N
        return np.roll(base, shift)

    def _row_index(self, channel: str, pos: int) -> int:
        return int((pos + self.row_offset[channel]) % self.N)

    def _project_to_complement(self, w: np.ndarray, U3: List[np.ndarray]) -> np.ndarray:
        v = w.copy()
        for u in U3:
            v = v - np.dot(u, v) * u
        return v

    def _greedy_select(
        self,
        channel: str,
        pos: int,
        layer_index: int,
        U3: List[np.ndarray],
    ) -> Tuple[np.ndarray, float]:
        # Greedy deterministic candidate search for a vector with sufficient complement norm
        B = self.B[channel]
        chirp = self._chirp(channel, layer_index)
        r0 = self._row_index(channel, pos)
        best_vec = None
        best_norm = -1.0
        for k in range(self.K_candidates):
            r = (r0 + k * self.candidate_stride) % self.N
            w = B[r, :] * chirp
            v = self._project_to_complement(w, U3)
            nrm = np.linalg.norm(v)
            if nrm >= self.tau:
                return v, nrm
            if nrm > best_norm:
                best_norm = nrm
                best_vec = v
        # if not accepted, add small regularizer
        v = (best_vec if best_vec is not None else np.zeros(self.N)) + self.alpha_reg * self.h_fixed
        v = self._project_to_complement(v, U3)
        return v, np.linalg.norm(v)

    def _compute_u_vectors(self, pos: int, layer_index: int) -> Dict[str, np.ndarray]:
        # Build Tri-QR for local ZYZ
        vz1 = self.B["z1"][self._row_index("z1", pos), :] * self._chirp("z1", layer_index)
        vy = self.B["y"][self._row_index("y", pos), :] * self._chirp("y", layer_index)
        vz2 = self.B["z2"][self._row_index("z2", pos), :] * self._chirp("z2", layer_index)
        U3 = self._mgs([vz1, vy, vz2], prior=None, target_count=3)
        # two-qubit/post candidates: greedy, then orthonormalize among themselves with respect to U3
        vb_raw, nb = self._greedy_select("beta", pos, layer_index, U3)
        vt_raw, nt = self._greedy_select("theta", pos, layer_index, U3)
        ve_raw, ne = self._greedy_select("e", pos, layer_index, U3)
        vp_raw, npst = self._greedy_select("post", pos, layer_index, U3)
        # order by decreasing raw norm for numerical stability
        items = [("beta", vb_raw, nb), ("theta", vt_raw, nt), ("e", ve_raw, ne), ("post", vp_raw, npst)]
        items.sort(key=lambda t: t[2], reverse=True)
        # orthonormalize
        U = {"u1": U3[0], "u2": U3[1], "u3": U3[2]}
        prior = [U3[0], U3[1], U3[2]]
        u_rest = self._mgs([it[1] for it in items], prior=prior, target_count=4)
        # map back to names
        for name, vec in zip([it[0] for it in items], u_rest):
            U[name] = vec
        # ensure all present (fallback in extremely degenerate cases)
        for name in ["beta", "theta", "e", "post"]:
            if name not in U:
                # orthonormalize h_fixed against U3
                v = self._project_to_complement(self.h_fixed, U3)
                n = np.linalg.norm(v)
                U[name] = v / (n if n > 0 else 1.0)
        return U

    # --------------- Circuit ---------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        N = self.N
        L = int(np.ceil(N / Q))
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != N:
            # if unexpected size, pad/truncate deterministically
            if x.size < N:
                pad = np.zeros(N - x.size)
                x = np.concatenate([x, pad])
            else:
                x = x[:N]
        x_tilde = x - self.mu

        # repeat full tiling if requested
        for _rep in range(self.repeat):
            for layer in range(1, L + 1):
                # precompute angles per qubit for this layer
                thetas_local: List[Tuple[float, float, float, float]] = []  # (z1,y,z2,post)
                beta_list: List[float] = []
                dtheta_list: List[float] = []
                phi_edge_list: List[float] = []

                for q in range(Q):
                    pos = (layer - 1) * Q + q
                    if pos >= N:
                        thetas_local.append((0.0, 0.0, 0.0, 0.0))
                        beta_list.append(0.0)
                        dtheta_list.append(0.0)
                        phi_edge_list.append(0.0)
                        continue
                    U = self._compute_u_vectors(pos=pos, layer_index=layer)
                    # linear embeddings
                    th_z1 = 2.0 * np.pi * self.c_map["z1"] * float(np.dot(U["u1"], x_tilde))
                    th_y = 2.0 * np.pi * self.c_map["y"] * float(np.dot(U["u2"], x_tilde))
                    th_z2 = 2.0 * np.pi * self.c_map["z2"] * float(np.dot(U["u3"], x_tilde))
                    th_post = 2.0 * np.pi * self.c_map["post"] * float(np.dot(U["post"], x_tilde))
                    beta = 2.0 * np.pi * self.c_map["beta"] * float(np.dot(U["beta"], x_tilde))
                    dtheta = 2.0 * np.pi * self.c_map["theta"] * float(np.dot(U["theta"], x_tilde))
                    # clamp δθ for safety
                    dtheta = float(np.clip(dtheta, -self.delta_theta_max, self.delta_theta_max))
                    phi_edge = 2.0 * np.pi * self.c_map["e"] * float(np.dot(U["e"], x_tilde))

                    thetas_local.append((th_z1, th_y, th_z2, th_post))
                    beta_list.append(beta)
                    dtheta_list.append(dtheta)
                    phi_edge_list.append(phi_edge)

                # single-qubit local ZYZ(+post) block per qubit
                for q in range(Q):
                    th_z1, th_y, th_z2, th_post = thetas_local[q]
                    qml.RX(phi=np.pi / 2.0, wires=q)
                    if th_z1 != 0.0:
                        qml.RZ(phi=th_z1, wires=q)
                    if th_y != 0.0:
                        qml.RY(phi=th_y, wires=q)
                    if th_z2 != 0.0:
                        qml.RZ(phi=th_z2, wires=q)
                    if th_post != 0.0:
                        qml.RZ(phi=th_post, wires=q)

                # two-qubit entanglers (symmetric XY wrappers + ZZ), linear chain
                for q in range(Q - 1):
                    pos_q = (layer - 1) * Q + q
                    if pos_q >= N:
                        continue
                    beta = beta_list[q]
                    dtheta = dtheta_list[q]
                    phi_edge = phi_edge_list[q]

                    # symmetric RZ wrappers around IsingXY
                    if beta != 0.0:
                        qml.RZ(phi=+beta / 2.0, wires=q)
                        qml.RZ(phi=-beta / 2.0, wires=q + 1)
                    # IsingXY core: our desired exp(-i θ/2 (XX+YY)) maps to qml.IsingXY with phi = -2θ
                    theta_ent = self.theta0 + dtheta
                    qml.IsingXY(phi=-2.0 * theta_ent, wires=[q, q + 1])
                    if beta != 0.0:
                        qml.RZ(phi=-beta / 2.0, wires=q)
                        qml.RZ(phi=+beta / 2.0, wires=q + 1)
                    # trailing ZZ phase
                    if phi_edge != 0.0:
                        qml.IsingZZ(phi=phi_edge, wires=[q, q + 1])
