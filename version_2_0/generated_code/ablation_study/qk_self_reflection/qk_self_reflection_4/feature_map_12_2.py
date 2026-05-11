import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Optional, Tuple


class CWHIPZYZTriQRSymXYQShiftFeatureMap(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑TriQR⊥‑SymXY+QShift feature map (MAD‑Calibrated, Qubit‑Shifted Rows, Chirp‑Tight).

    Deterministic, device-agnostic feature map with:
    - Local RX(π/2) + Z–Y–Z + post-Z per qubit
    - IsingXY entanglers with symmetric RZ(±β/2) wrappers and ZZ edge phase
    - Tri‑QR orthonormalization for local channels, complement-projected two-qubit/post channels
    - Balanced ±1 chirp masks, deterministic row-hopping, qubit-shifted row indexing
    - Optional spectral smoothing (linear, non-trainable)
    - Deterministic Lipschitz-aware scale tuning of frozen encoding strengths

    Args:
        n_qubits (int): number of qubits
        repeat (int, optional): number of repetitions of the full L-layer tiling. Defaults to 1.
        tau (float, optional): acceptance threshold for complement norm. Defaults to 1e-8.
        K_candidates (int, optional): max greedy hops for row selection. Defaults to 5.
        alpha_reg (float, optional): small regularizer for degenerate complements. Defaults to 1e-6.
        delta_theta_max (float, optional): clamp for |δθ| added to π/4 in IsingXY. Defaults to np.pi/24.
        L_state_target (float, optional): target upper bound for state Lipschitz constant used to uniformly
            scale t_a after MAD calibration (deterministic). Defaults to 1.0.
        apply_smoothing (bool, optional): if True, apply deterministic spectral smoothing to rows. Defaults to False.
        smoothing_len (int, optional): odd length of Hamming window used for smoothing. Defaults to 9.
        seed_mask (int, optional): deterministic seed controlling chirp/offset jitters. Defaults to 2025.
    """

    def __init__(
        self,
        n_qubits: int,
        repeat: int = 1,
        tau: float = 1e-8,
        K_candidates: int = 5,
        alpha_reg: float = 1e-6,
        delta_theta_max: float = np.pi / 24.0,
        L_state_target: float = 1.0,
        apply_smoothing: bool = False,
        smoothing_len: int = 9,
        seed_mask: int = 2025,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.repeat: int = int(max(1, repeat))
        self.tau: float = float(tau)
        self.K_candidates: int = int(max(1, K_candidates))
        self.alpha_reg: float = float(alpha_reg)
        self.delta_theta_max: float = float(delta_theta_max)
        self.L_state_target: float = float(max(0.0, L_state_target))
        self.apply_smoothing: bool = bool(apply_smoothing)
        self.smoothing_len: int = int(max(3, smoothing_len if smoothing_len % 2 == 1 else smoothing_len + 1))
        self.seed_mask: int = int(seed_mask)

        # constants
        self.N: int = 80  # PCA feature count
        self.theta0: float = np.pi / 4.0

        # Default centering (x in [0,1])
        self.mu: np.ndarray = np.full(self.N, 0.5, dtype=float)

        # Per-channel target small-angle scales t_a (pre-Lipschitz scaling)
        self.t_map: Dict[str, float] = {
            "z1": 0.20,
            "y": 0.14,
            "z2": 0.11,
            "beta": 0.12,
            "e": 0.11,
            "post": 0.07,
            # ensure |δθ| ≤ θ0/6 nominally
            "theta": 0.08,
        }

        # Deterministic sigma estimate if not calibrated from data: std of Uniform[0,1] centered -> 1/sqrt(12)
        sigma_est = 1.0 / np.sqrt(12.0)
        self.sigma_map: Dict[str, float] = {k: sigma_est for k in self.t_map}

        # Deterministic Lipschitz scaling of t_a
        self._apply_lipschitz_scaling()

        # Freeze c_a = t_a/(2πσ_a)
        self.c_map: Dict[str, float] = {k: self.t_map[k] / (2.0 * np.pi * self.sigma_map[k]) for k in self.t_map}

        # fixed deterministic unit regularizer direction (must be defined before any _mgs calls)
        h = np.sin(2 * np.pi * np.arange(self.N) / self.N) + 0.3 * np.cos(2 * np.pi * 3 * np.arange(self.N) / self.N)
        h_norm = np.linalg.norm(h)
        self.h_fixed: np.ndarray = h / (h_norm if h_norm > 0 else 1.0)

        # Bases
        self.B: Dict[str, np.ndarray] = {
            "z1": self._build_dct2(self.N),
            "y": self._build_dst2(self.N),
            "z2": self._build_dct4(self.N),
            "beta": self._build_dst4(self.N),
            "e": self._build_dct2(self.N),
        }
        self.B["theta"] = self._build_localized_theta_basis(self.N)
        self.B["post"] = self._build_post_basis(self.N)

        # Optional spectral smoothing kernel (time-domain Hamming convolution)
        if self.apply_smoothing:
            win = np.hamming(self.smoothing_len)
            win = win / np.sum(win)
            self.smooth_kernel = win
        else:
            self.smooth_kernel = None

        # canonical row offsets, chirp strides (coprime to 80), and qubit-shift primes
        self.row_offset: Dict[str, int] = {
            "z1": 0,
            "y": 11,
            "z2": 23,
            "beta": 5,
            "theta": 37,
            "e": 41,
            "post": 53,
        }
        self.chirp_stride: Dict[str, int] = {
            "z1": 1,
            "y": 3,
            "z2": 7,
            "beta": 9,
            "theta": 11,
            "e": 13,
            "post": 17,
        }
        self.qubit_shift_prime: Dict[str, int] = {
            "z1": 3,
            "y": 7,
            "z2": 11,
            "beta": 13,
            "theta": 17,
            "e": 19,
            "post": 23,
        }
        # candidate hopping stride
        self.candidate_stride: int = 29

        # deterministic jitter from seed_mask
        self._compute_mask_jitters()

    # ------------------- Lipschitz control -------------------
    def _apply_lipschitz_scaling(self) -> None:
        # Compute S_ratio = sum_a t_a / sigma_a and enforce S_ratio <= L_state_target/40
        if self.L_state_target <= 0:
            return
        S_ratio = sum(self.t_map[k] / self.sigma_map[k] for k in self.t_map)
        eps_target = self.L_state_target / 40.0
        if S_ratio > eps_target and S_ratio > 0:
            scale = eps_target / S_ratio
            for k in self.t_map:
                self.t_map[k] *= scale

    # ------------------- Basis builders -------------------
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
        # 8 blocks of 10 localized orthonormal rows via deterministic MGS
        rows: List[np.ndarray] = []
        idx = np.arange(N)
        for b in range(8):
            start = b * 10
            w = np.zeros(N)
            w[start : start + 10] = 1.0
            s1 = w * np.cos(2 * np.pi * (idx - start + 0.5) / 20.0)
            s2 = w * np.sin(2 * np.pi * (idx - start + 0.5) / 20.0)
            s3 = w * np.cos(2 * np.pi * (idx - start + 0.5) / 10.0)
            s4 = w * np.sin(2 * np.pi * (idx - start + 0.5) / 10.0)
            seeds = [w, s1, s2, s3, s4]
            for m in range(5):
                seeds.append(w * np.cos(2 * np.pi * (m + 1) * (idx - start + 0.5) / 30.0))
            block_rows = self._mgs(seeds, prior=None, target_count=10)
            rows.extend(block_rows)
        B = np.zeros((N, N), dtype=float)
        for k in range(N):
            B[k, :] = rows[k]
        return B

    def _build_post_basis(self, N: int) -> np.ndarray:
        idx = np.arange(N)
        seeds: List[np.ndarray] = []
        # deterministic square-like patterns
        for f in [2, 4, 8]:
            sq = np.sign(np.sin(2 * np.pi * f * (idx + 0.5) / N))
            seeds.append(sq.astype(float))
        # cos/sin bank
        for f in [1, 2, 3, 5, 7, 11, 13, 17]:
            seeds.append(np.cos(2 * np.pi * f * (idx + 0.5) / N))
        for f in [1, 3, 4, 6, 9, 10]:
            seeds.append(np.sin(2 * np.pi * f * (idx + 0.5) / N))
        # pad with DCT-II rows
        dct2 = self._build_dct2(N)
        for k in range(N):
            seeds.append(dct2[k, :].copy())
        rows = self._mgs(seeds, prior=None, target_count=N)
        B = np.zeros((N, N), dtype=float)
        for k in range(N):
            B[k, :] = rows[k]
        return B

    # ------------------- Deterministic utilities -------------------
    def _compute_mask_jitters(self) -> None:
        # derive per-channel jitters from a fixed seed via primes
        rng_val = int(abs(self.seed_mask))
        self.offset_jitter: Dict[str, int] = {}
        self.chirp_jitter: Dict[str, int] = {}
        for ch, p in self.qubit_shift_prime.items():
            self.offset_jitter[ch] = (rng_val * (p + 1)) % self.N
            self.chirp_jitter[ch] = (rng_val * (p + 3)) % self.N

    def _smooth(self, v: np.ndarray) -> np.ndarray:
        if self.smooth_kernel is None:
            return v
        # circular convolution via FFT
        N = v.size
        H = np.fft.rfft(self.smooth_kernel, n=N)
        V = np.fft.rfft(v, n=N)
        vs = np.fft.irfft(H * V, n=N).real
        return vs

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
            if self.apply_smoothing:
                w = self._smooth(w)
            if prior is not None:
                for u in prior:
                    w = w - np.dot(u, w) * u
            for u in ortho:
                w = w - np.dot(u, w) * u
            nrm = np.linalg.norm(w)
            if nrm <= 1e-14:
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
            idx_max = int(np.argmax(np.abs(w)))
            if w[idx_max] < 0:
                w = -w
            ortho.append(w)
            added += 1
            if target_count is not None and added >= target_count:
                break
        return ortho

    def _chirp(self, channel: str, layer_index: int) -> np.ndarray:
        base = np.ones(self.N)
        base[40:] = -1.0
        shift = (self.chirp_jitter[channel] + (layer_index - 1) * self.chirp_stride[channel]) % self.N
        return np.roll(base, shift)

    def _row_index(self, channel: str, pos: int, q: int) -> int:
        # qubit-shifted rows with deterministic offset jitter
        idx = (pos + self.row_offset[channel] + self.offset_jitter[channel] + (q * self.qubit_shift_prime[channel])) % self.N
        return int(idx)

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
        q: int,
    ) -> Tuple[np.ndarray, float]:
        B = self.B[channel]
        chirp = self._chirp(channel, layer_index)
        r0 = self._row_index(channel, pos, q)
        best_vec = None
        best_norm = -1.0
        for k in range(self.K_candidates):
            r = (r0 + k * self.candidate_stride) % self.N
            w = B[r, :] * chirp
            if self.apply_smoothing:
                w = self._smooth(w)
            v = self._project_to_complement(w, U3)
            nrm = np.linalg.norm(v)
            if nrm >= self.tau:
                return v, nrm
            if nrm > best_norm:
                best_norm = nrm
                best_vec = v
        v = (best_vec if best_vec is not None else np.zeros(self.N)) + self.alpha_reg * self.h_fixed
        v = self._project_to_complement(v, U3)
        return v, np.linalg.norm(v)

    def _compute_u_vectors(self, pos: int, layer_index: int, q: int) -> Dict[str, np.ndarray]:
        # Local ZYZ rows with chirps
        vz1 = self.B["z1"][self._row_index("z1", pos, q), :] * self._chirp("z1", layer_index)
        vy = self.B["y"][self._row_index("y", pos, q), :] * self._chirp("y", layer_index)
        vz2 = self.B["z2"][self._row_index("z2", pos, q), :] * self._chirp("z2", layer_index)
        U3 = self._mgs([vz1, vy, vz2], prior=None, target_count=3)
        # Two-qubit/post rows
        vb_raw, nb = self._greedy_select("beta", pos, layer_index, U3, q)
        vt_raw, nt = self._greedy_select("theta", pos, layer_index, U3, q)
        ve_raw, ne = self._greedy_select("e", pos, layer_index, U3, q)
        vp_raw, npst = self._greedy_select("post", pos, layer_index, U3, q)
        items = [("beta", vb_raw, nb), ("theta", vt_raw, nt), ("e", ve_raw, ne), ("post", vp_raw, npst)]
        items.sort(key=lambda t: t[2], reverse=True)
        U: Dict[str, np.ndarray] = {"u1": U3[0], "u2": U3[1], "u3": U3[2]}
        prior = [U3[0], U3[1], U3[2]]
        u_rest = self._mgs([it[1] for it in items], prior=prior, target_count=4)
        for name, vec in zip([it[0] for it in items], u_rest):
            U[name] = vec
        for name in ["beta", "theta", "e", "post"]:
            if name not in U:
                v = self._project_to_complement(self.h_fixed, U3)
                n = np.linalg.norm(v)
                U[name] = v / (n if n > 0 else 1.0)
        return U

    # ------------------- Circuit -------------------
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
            if x.size < N:
                x = np.pad(x, (0, N - x.size), mode="constant")
            else:
                x = x[:N]
        x_tilde = x - self.mu

        for _rep in range(self.repeat):
            for layer in range(1, L + 1):
                # precompute embeddings per qubit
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
                    U = self._compute_u_vectors(pos=pos, layer_index=layer, q=q)
                    th_z1 = 2.0 * np.pi * self.c_map["z1"] * float(np.dot(U["u1"], x_tilde))
                    th_y = 2.0 * np.pi * self.c_map["y"] * float(np.dot(U["u2"], x_tilde))
                    th_z2 = 2.0 * np.pi * self.c_map["z2"] * float(np.dot(U["u3"], x_tilde))
                    th_post = 2.0 * np.pi * self.c_map["post"] * float(np.dot(U["post"], x_tilde))
                    beta = 2.0 * np.pi * self.c_map["beta"] * float(np.dot(U["beta"], x_tilde))
                    dtheta = 2.0 * np.pi * self.c_map["theta"] * float(np.dot(U["theta"], x_tilde))
                    dtheta = float(np.clip(dtheta, -self.delta_theta_max, self.delta_theta_max))
                    phi_edge = 2.0 * np.pi * self.c_map["e"] * float(np.dot(U["e"], x_tilde))

                    thetas_local.append((th_z1, th_y, th_z2, th_post))
                    beta_list.append(beta)
                    dtheta_list.append(dtheta)
                    phi_edge_list.append(phi_edge)

                # local blocks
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

                # entanglers on a linear chain
                for q in range(Q - 1):
                    pos_q = (layer - 1) * Q + q
                    if pos_q >= N:
                        continue
                    beta = beta_list[q]
                    dtheta = dtheta_list[q]
                    phi_edge = phi_edge_list[q]

                    if beta != 0.0:
                        qml.RZ(phi=+beta / 2.0, wires=q)
                        qml.RZ(phi=-beta / 2.0, wires=q + 1)
                    theta_ent = self.theta0 + dtheta
                    # qml.IsingXY implements exp(i*phi/4*(XX+YY)); set phi=-2*theta_ent to match exp(-i*theta_ent/2*(XX+YY))
                    qml.IsingXY(phi=-2.0 * theta_ent, wires=[q, q + 1])
                    if beta != 0.0:
                        qml.RZ(phi=-beta / 2.0, wires=q)
                        qml.RZ(phi=+beta / 2.0, wires=q + 1)
                    if phi_edge != 0.0:
                        qml.IsingZZ(phi=phi_edge, wires=[q, q + 1])
