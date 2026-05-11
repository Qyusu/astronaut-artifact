import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Dict, Tuple


class CWHIP_ZYZ_C4_BrickMix(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑C4‑BrickMix (Layer‑Rotated Complement, MAD‑Calibrated, Canonical, Q‑agnostic)

    Qubit-agnostic, non-trainable feature map with:
    - Z-Y-Z local encodings from linear projections (Tri‑QR orthonormalized)
    - Brickwork IsingXY entanglers with exact RZ phase-tracking wrappers
    - Per-layer, fixed orthogonal 4x4 mixer for complement channels (β, δθ, edge, post)
    - Deterministic dictionaries + balanced chirp masks; robust MAD scaling and angle caps

    Defaults are tuned for 10-qubit noiseless simulators.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of brickwork layers. Defaults to 3.
        theta_cap (float, optional): hard cap for any angle magnitude [rad]. Defaults to np.pi/4.
        stride (int, optional): canonical modular row stride (coprime to 80). Defaults to 13.
        seed (int, optional): deterministic seed for any orthogonalization/matrix generation. Defaults to 7.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        theta_cap: float = np.pi / 4,
        stride: int = 13,
        seed: int = 7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.theta_cap: float = float(theta_cap)
        self.stride: int = int(stride)
        self.seed: int = int(seed)

        # constants
        self.n_features: int = 80
        self._eps: float = 1e-10
        self._rng = np.random.default_rng(self.seed)

        # robust stats defaults for [0,1]
        self._median: np.ndarray = np.full(self.n_features, 0.5, dtype=float)
        self._mad: np.ndarray = np.full(self.n_features, 0.25, dtype=float)

        # offets (0-based as per implementation)
        self._offsets: Dict[str, int] = {
            "z1": 0,
            "y": 37,
            "z2": 53,
            "beta": 17,
            "e": 23,
            "theta": 61,
            "post": 43,
        }

        # dictionaries B_a (orthonormal 80x80)
        self._B: Optional[Dict[str, np.ndarray]] = None

        # per-layer chirp masks (balanced)
        self._chirp_bases: Optional[Dict[str, np.ndarray]] = None

        # precomputed per-(layer, qubit) orthonormal directions
        self._U3_cols: Optional[np.ndarray] = None  # shape (L, Q, 3, 80)
        self._U4_cols: Optional[np.ndarray] = None  # shape (L, Q, 4, 80) after layer mixing

        # per-channel scales (set by heuristic; can be refined by calibrate_stats)
        self._c: Dict[str, float] = {}
        self._set_default_channel_scales()

    # ---------------- public: optional robust calibration ----------------
    def calibrate_stats(self, X: np.ndarray) -> None:
        """Calibrate per-feature median and MAD from data; update scaling.

        Args:
            X (np.ndarray): shape (n_samples, 80), values in [0,1].
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"X must have shape (n_samples, {self.n_features}).")
        # winsorize (1%..99%) then robust stats
        q_lo = np.quantile(X, 0.01, axis=0)
        q_hi = np.quantile(X, 0.99, axis=0)
        Xw = np.clip(X, q_lo, q_hi)
        med = np.median(Xw, axis=0)
        mad = np.median(np.abs(Xw - med), axis=0)
        mad = np.where(mad < 1e-6, 0.25, mad)
        self._median = med
        self._mad = mad
        # keep same target regime; recompute scales
        self._set_default_channel_scales()

    # ---------------- main feature map (quantum circuit) ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        self._ensure_ready()
        xt = self._preprocess_x(x)  # centered and MAD-scaled

        # compute angles for all (layer, qubit)
        # arrays shape (L, Q)
        z1 = self._angles_from(self._U3_cols[:, :, 0, :], self._c["z1"], xt)
        yy = self._angles_from(self._U3_cols[:, :, 1, :], self._c["y"], xt)
        z2 = self._angles_from(self._U3_cols[:, :, 2, :], self._c["z2"], xt)
        be = self._angles_from(self._U4_cols[:, :, 0, :], self._c["beta"], xt)
        dth = self._angles_from(self._U4_cols[:, :, 1, :], self._c["theta"], xt)
        edg = self._angles_from(self._U4_cols[:, :, 2, :], self._c["e"], xt)
        pst = self._angles_from(self._U4_cols[:, :, 3, :], self._c["post"], xt)

        wires = list(range(self.n_qubits))
        for l in range(self.depth):
            # local RX(π/2) + ZYZ per qubit
            for q in wires:
                qml.RX(phi=np.pi / 2.0, wires=q)
                qml.RZ(phi=float(z1[l, q]), wires=q)
                qml.RY(phi=float(yy[l, q]), wires=q)
                qml.RZ(phi=float(z2[l, q]), wires=q)

            # brickwork entanglers with exact RZ sandwich and extra edge phases
            start = 0 if (l % 2 == 0) else 1
            for i in range(start, self.n_qubits - 1, 2):
                j = i + 1
                # antisymmetric pairwise beta and edge phases
                beta_ij = float(be[l, i] - be[l, j])
                edge_i = float(edg[l, i])
                edge_j = float(edg[l, j])
                # pre edge phase
                qml.RZ(phi=edge_i, wires=i)
                qml.RZ(phi=-edge_j, wires=j)
                # XY wrappers
                qml.RZ(phi=+0.5 * beta_ij, wires=i)
                qml.RZ(phi=-0.5 * beta_ij, wires=j)
                # entangling angle (average δθ on the edge)
                delta_ij = 0.5 * float(dth[l, i] + dth[l, j])
                theta_ent = (np.pi / 4.0) + delta_ij
                phi_xy = -2.0 * theta_ent
                qml.IsingXY(phi=phi_xy, wires=[i, j])
                # post wrappers
                qml.RZ(phi=-0.5 * beta_ij, wires=i)
                qml.RZ(phi=+0.5 * beta_ij, wires=j)

            # post single-qubit Z
            for q in wires:
                qml.RZ(phi=float(pst[l, q]), wires=q)

    # ---------------- internal helpers ----------------
    def _ensure_ready(self) -> None:
        if self._B is None:
            self._build_bases()
        if self._chirp_bases is None:
            self._build_chirps()
        if self._U3_cols is None or self._U4_cols is None:
            self._precompute_projections()

    def _preprocess_x(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.n_features:
            raise ValueError(f"x must have shape ({self.n_features},), got {x.shape}.")
        # winsorize to [1%, 99%] for single sample, then center and MAD-scale
        q_lo = 0.01
        q_hi = 0.99
        # approximate per-sample winsor with constants (data in [0,1])
        xw = np.clip(x, q_lo, q_hi)
        xc = xw - self._median
        xs = xc / (self._mad + self._eps)
        return xs

    def _angles_from(self, U: np.ndarray, c: float, xt: np.ndarray) -> np.ndarray:
        # U shape (L, Q, 80); return (L, Q)
        # compute 2π c * U dot xt, with hard caps
        L, Q, _ = U.shape
        vec = (U @ xt.reshape(-1, 1)).reshape(L, Q)
        a = (2.0 * np.pi * c) * vec
        cap = float(self.theta_cap)
        a = np.clip(a, -cap, +cap)
        return a

    # ---------------- dictionaries and chirps ----------------
    def _build_bases(self) -> None:
        N = self.n_features
        B = {}
        B["z1"] = self._dct2(N)
        B["y"] = self._dst2(N)
        B["z2"] = self._dct4(N)
        B_beta = self._dct3(N)
        B["beta"] = B_beta
        # edge: row-reversed DCT-III
        B["e"] = B_beta[::-1, :]
        # theta: localized Haar-like orthonormal (via QR of step/difference atoms)
        B["theta"] = self._haar_localized(N)
        # post: deterministic orthogonal via QR of seeded Gaussian
        B["post"] = self._random_orthogonal(N, seed=self.seed + 101)
        self._B = B

    def _build_chirps(self) -> None:
        N = self.n_features
        base = {}
        base["z1"] = self._chirp_alt(N, start=+1)
        base["y"] = self._chirp_alt(N, start=-1)
        base["z2"] = self._chirp_block(N, block=4)
        base["beta"] = self._chirp_qr(N, p=79)
        base["e"] = self._chirp_half(N)
        base["theta"] = self._chirp_block(N, block=8)
        base["post"] = self._chirp_block(N, block=5)
        # enforce exact 40/40 balance deterministically
        for k in list(base.keys()):
            base[k] = self._balance_mask(base[k])
        self._chirp_bases = base

    # ---------------- projections (Tri-QR, complement + layer mixer) ----------------
    def _precompute_projections(self) -> None:
        assert self._B is not None and self._chirp_bases is not None
        L = self.depth
        Q = self.n_qubits
        N = self.n_features
        U3 = np.zeros((L, Q, 3, N), dtype=float)
        U4 = np.zeros((L, Q, 4, N), dtype=float)

        for l in range(L):
            # per-layer chirp masks (rotated by stride*l)
            D = {k: np.roll(self._chirp_bases[k], (l * self.stride) % N) for k in self._chirp_bases}
            # layer mixer (4x4 orthogonal)
            Rmix = self._layer_mixer(l)

            for q in range(Q):
                idx = {
                    k: (self._offsets[k] + l * self.stride + q) % N
                    for k in self._offsets
                }
                # raw rows (masked)
                vz1 = self._B["z1"][idx["z1"], :] * D["z1"]
                vy = self._B["y"][idx["y"], :] * D["y"]
                vz2 = self._B["z2"][idx["z2"], :] * D["z2"]
                # stack as columns for Tri-QR
                V3 = np.stack([vz1, vy, vz2], axis=1)  # (N, 3)
                U3_cols = self._orthonormalize_cols(V3)
                U3[l, q, 0, :] = U3_cols[:, 0]
                U3[l, q, 1, :] = U3_cols[:, 1]
                U3[l, q, 2, :] = U3_cols[:, 2]

                # complement channels
                vb = self._B["beta"][idx["beta"], :] * D["beta"]
                vt = self._B["theta"][idx["theta"], :] * D["theta"]
                ve = self._B["e"][idx["e"], :] * D["e"]
                vp = self._B["post"][idx["post"], :] * D["post"]
                W = np.stack([vb, vt, ve, vp], axis=1)  # (N, 4)
                # project to orthogonal complement of span(U3)
                P = U3_cols @ U3_cols.T
                W_perp = W - (P @ W)
                U4_cols = self._orthonormalize_cols(W_perp)
                # layer-rotated complement
                U4_mixed = U4_cols @ Rmix
                for k in range(4):
                    U4[l, q, k, :] = U4_mixed[:, k]

        self._U3_cols = U3
        self._U4_cols = U4

    # ---------------- math utils ----------------
    def _orthonormalize_cols(self, V: np.ndarray) -> np.ndarray:
        # Modified Gram-Schmidt with deterministic fallback
        N, K = V.shape
        U = np.zeros_like(V, dtype=float)
        for i in range(K):
            v = V[:, i].astype(float)
            for j in range(i):
                r = float(np.dot(U[:, j], v))
                v = v - r * U[:, j]
            nrm = float(np.linalg.norm(v))
            if nrm < 1e-10:
                # fallback: pick deterministic standard basis vector not in span
                idx = (17 * (i + 1)) % N
                v = np.zeros(N, dtype=float)
                v[idx] = 1.0
                for j in range(i):
                    r = float(np.dot(U[:, j], v))
                    v = v - r * U[:, j]
                nrm = float(np.linalg.norm(v)) + self._eps
            U[:, i] = v / nrm
        return U

    def _layer_mixer(self, l: int) -> np.ndarray:
        # 4x4 orthogonal via chained Givens with φ = π/13 and cyclic schedule
        phi = np.pi / 13.0
        angs = np.array([
            ((l + 1) % 13 + 1) * phi,
            ((2 * l + 3) % 13 + 1) * phi,
            ((3 * l + 5) % 13 + 1) * phi,
            ((5 * l + 7) % 13 + 1) * phi,
        ], dtype=float)
        R = np.eye(4)
        R = self._givens(R, 0, 1, angs[0])
        R = self._givens(R, 1, 2, angs[1])
        R = self._givens(R, 2, 3, angs[2])
        R = self._givens(R, 0, 2, angs[3])
        return R

    def _givens(self, R: np.ndarray, i: int, j: int, angle: float) -> np.ndarray:
        G = np.eye(R.shape[0])
        c = np.cos(angle)
        s = np.sin(angle)
        G[i, i] = c
        G[j, j] = c
        G[i, j] = -s
        G[j, i] = s
        return R @ G

    # ---------------- bases and chirps ----------------
    def _dct2(self, N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        M = np.cos(np.pi / N * (n + 0.5) * k)
        M[0, :] *= np.sqrt(1.0 / N)
        M[1:, :] *= np.sqrt(2.0 / N)
        return M

    def _dct3(self, N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        M = np.cos(np.pi / N * (k + 0.5) * (n + 1.0))
        M *= np.sqrt(2.0 / N)
        M[0, :] *= np.sqrt(0.5)
        return M

    def _dct4(self, N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        M = np.cos(np.pi / N * (n + 0.5) * (k + 0.5))
        M *= np.sqrt(2.0 / N)
        return M

    def _dst2(self, N: int) -> np.ndarray:
        k = np.arange(1, N + 1)[:, None]
        n = np.arange(N)[None, :]
        M = np.sin(np.pi / (N + 1) * k * (n + 1))
        M *= np.sqrt(2.0 / (N + 1))
        return M

    def _haar_localized(self, N: int) -> np.ndarray:
        # Build localized step/difference atoms across multiple scales, then QR
        atoms = []
        # DC atom
        atoms.append(np.ones(N, dtype=float) / np.sqrt(N))
        # localized differences at scales
        for s in [2, 4, 5, 8, 10, 16]:
            w = max(1, N // (2 * s))
            pos = 0
            toggle = 1.0
            while pos + 2 * w <= N and len(atoms) < N:
                v = np.zeros(N, dtype=float)
                v[pos : pos + w] = +1.0
                v[pos + w : pos + 2 * w] = -1.0
                # normalize
                nrm = np.linalg.norm(v)
                if nrm > 0:
                    atoms.append(v / nrm)
                pos += 2 * w
                toggle *= -1.0
            if len(atoms) >= N:
                break
        # pad with shifted pulses if needed
        k = 0
        while len(atoms) < N:
            v = np.zeros(N, dtype=float)
            i = (3 * k) % N
            v[i] = 1.0
            atoms.append(v)
            k += 1
        A = np.stack(atoms[:N], axis=1)  # (N, N)
        Q, _ = np.linalg.qr(A)
        # deterministic sign fix
        for i in range(N):
            col = Q[:, i]
            nz = np.flatnonzero(np.abs(col) > 1e-12)
            if nz.size > 0 and col[nz[0]] < 0:
                Q[:, i] = -col
        return Q.T  # as rows like other dictionaries

    def _random_orthogonal(self, N: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((N, N))
        Q, _ = np.linalg.qr(A)
        # deterministic sign fix
        for i in range(N):
            if Q[0, i] < 0:
                Q[:, i] = -Q[:, i]
        return Q.T  # rows

    # chirps
    def _chirp_alt(self, N: int, start: int = +1) -> np.ndarray:
        s = np.array([1 if (i % 2 == 0) else -1 for i in range(N)], dtype=float)
        if start < 0:
            s = -s
        return s

    def _chirp_block(self, N: int, block: int) -> np.ndarray:
        s = np.ones(N, dtype=float)
        sign = 1.0
        for i in range(0, N, block):
            s[i : i + block] = sign
            sign *= -1.0
        return s

    def _chirp_half(self, N: int) -> np.ndarray:
        s = np.ones(N, dtype=float)
        s[N // 2 :] = -1.0
        return s

    def _chirp_qr(self, N: int, p: int = 79) -> np.ndarray:
        s = np.ones(N, dtype=float)
        qr = set([(k * k) % p for k in range(1, p)])
        for i in range(N):
            m = i % p
            s[i] = 1.0 if (m in qr or m == 0) else -1.0
        return s

    def _balance_mask(self, s: np.ndarray) -> np.ndarray:
        # enforce exactly N/2 ones and N/2 minus ones by flipping last indices if needed
        N = s.size
        pos = int(np.sum(s > 0))
        target = N // 2
        s_bal = s.copy()
        if pos > target:
            # flip excess positives at the end
            idx = np.where(s_bal > 0)[0][-(pos - target) :]
            s_bal[idx] = -1.0
        elif pos < target:
            idx = np.where(s_bal < 0)[0][-(target - pos) :]
            s_bal[idx] = +1.0
        return s_bal

    # ---------------- scaling ----------------
    def _set_default_channel_scales(self) -> None:
        # target regime to keep angles within theta_cap with high probability
        q_est = 2.0
        base = self.theta_cap / (2.0 * np.pi * q_est)
        self._c = {
            "z1": 1.00 * base,
            "y": 1.10 * base,
            "z2": 1.00 * base,
            "beta": 0.75 * base,
            "theta": 0.35 * base,
            "e": 0.50 * base,
            "post": 0.60 * base,
        }
