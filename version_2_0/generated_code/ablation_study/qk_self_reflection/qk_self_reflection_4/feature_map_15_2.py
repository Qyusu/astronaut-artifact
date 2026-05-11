import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Optional, Tuple


class CWHIP_ZYZ_C4_BrickMix_EdgeZZ(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑C4‑BrickMix‑EdgeZZ (Layer‑Rotated Complement, MAD‑Calibrated, Full‑Coverage)

    Deterministic, linear feature map:
      - Local Z–Y–Z with RX(pi/2)
      - Brickwork IsingXY plus small ZZ edge
      - Deterministic dictionaries + balanced chirps, Tri‑QR and complement orthonormalization
      - Layer-rotated 4D complement via fixed Givens rotation mixer

    All angles are strictly linear functions of the centered input x.

    Args:
        n_qubits (int): number of qubits
        include_zz (bool, optional): include small ZZ on each entangling edge. Defaults to True.
        xy_base_angle (float, optional): base XY angle theta0. Defaults to np.pi/4.
        global_scale (float, optional): global multiplicative scale for all channels (post-calib surrogate). Defaults to 1.0.
        mu_train (Optional[np.ndarray], optional): training mean (80,), fixed. Defaults to 0.5*ones.
        sigma_default (float, optional): default robust scale used for per-channel constants. Defaults to 0.25.
    """

    # fixed specification constants
    N_LOGICAL: int = 80
    EPS_ABS: float = 1e-8
    EPS_REL: float = 1e-6

    _CHANNELS_3: Tuple[str, str, str] = ("z1", "y", "z2")
    _CHANNELS_4: Tuple[str, str, str, str] = ("beta", "theta", "e", "post")
    _ALL_CHANNELS: Tuple[str, ...] = _CHANNELS_3 + _CHANNELS_4

    # row selection offsets (mod 80)
    _ROW_OFFSETS: Dict[str, int] = {
        "z1": 0,
        "y": 37,
        "z2": 53,
        "beta": 17,
        "e": 23,
        "theta": 61,
        "post": 43,
    }

    # chirp circular shift offsets per channel (coprime-ish w.r.t 80)
    _CHIRP_SHIFT: Dict[str, int] = {
        "z1": 13,
        "y": 7,
        "z2": 19,
        "beta": 11,
        "e": 17,
        "theta": 23,
        "post": 29,
    }

    # target angle magnitudes (radians)
    _TARGET_ANGLE: Dict[str, float] = {
        "z1": 0.20,
        "y": 0.14,
        "z2": 0.11,
        "beta": 0.12,
        "e": 0.11,
        "theta": 0.10,  # tightened to keep |delta_theta| <= theta0/8 around pi/4
        "post": 0.07,
    }

    def __init__(
        self,
        n_qubits: int,
        include_zz: bool = True,
        xy_base_angle: float = np.pi / 4,
        global_scale: float = 1.0,
        mu_train: Optional[np.ndarray] = None,
        sigma_default: float = 0.25,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.include_zz: bool = bool(include_zz)
        self.xy_base_angle: float = float(xy_base_angle)
        self.global_scale: float = float(global_scale)
        self.N: int = int(self.N_LOGICAL)
        self.L: int = int(np.ceil(self.N / max(1, self.n_qubits)))

        # training mean constant
        if mu_train is None:
            self.mu_train: np.ndarray = np.full((self.N,), 0.5, dtype=float)
        else:
            mt = np.asarray(mu_train, dtype=float).reshape(-1)
            if mt.size != self.N:
                raise ValueError("mu_train must have shape (80,)")
            self.mu_train = mt

        self.sigma_default: float = float(sigma_default)

        # Build deterministic orthonormal bases per channel
        self._bases: Dict[str, np.ndarray] = self._build_channel_bases(self.N)

        # Precompute per-slot orthonormal directions for all channels, with layer mixer for complement
        self._u_vectors: Dict[str, List[np.ndarray]] = {ch: [] for ch in self._ALL_CHANNELS}
        self._compute_slot_directions()

        # Per-slot scaling constants c_{a,p} from target magnitudes and default robust scale
        self._c_table: Dict[str, np.ndarray] = {}
        for ch in self._ALL_CHANNELS:
            t = self._TARGET_ANGLE[ch]
            c = (t / (2.0 * np.pi * self.sigma_default)) * self.global_scale
            vec = np.full((self.L * self.n_qubits,), c, dtype=float)
            if self.L * self.n_qubits > self.N:
                vec[self.N :] = 0.0
            self._c_table[ch] = vec

    # -------------- dictionary builders (deterministic, orthonormal) --------------
    def _dct_ii(self, n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        M = np.cos(np.pi * (j + 0.5) * k / n)
        M *= np.sqrt(2.0 / n)
        M[0, :] /= np.sqrt(2.0)
        return M

    def _dct_iv(self, n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        M = np.cos(np.pi * (j + 0.5) * (k + 0.5) / n)
        M *= np.sqrt(2.0 / n)
        return M

    def _dst_ii(self, n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        M = np.sin(np.pi * (j + 1) * (k + 1) / (n + 1))
        M *= np.sqrt(2.0 / (n + 1))
        return M

    def _haar_like_orthonormal(self, n: int) -> np.ndarray:
        # Build localized Haar-like vectors then orthonormalize deterministically
        vecs: List[np.ndarray] = []
        vecs.append(np.ones(n, dtype=float))
        block_sizes = [1, 2, 4, 5, 8, 10, 16, 20, 40]
        for b in block_sizes:
            step = 2 * b
            for start in range(0, n, step if step > 0 else n):
                v = np.zeros(n, dtype=float)
                a = start
                b1 = min(start + b, n)
                b2 = min(start + 2 * b, n)
                if a < b1:
                    v[a:b1] = 1.0
                if b1 < b2:
                    v[b1:b2] = -1.0
                if np.linalg.norm(v) > 0:
                    vecs.append(v)
        while len(vecs) < n:
            e = np.zeros(n, dtype=float)
            e[len(vecs) % n] = 1.0
            vecs.append(e)
        M = np.stack(vecs[:n], axis=1)
        Q = self._mgs_columns(M, eps=self.EPS_ABS)
        return Q.T

    def _square_wave_orthonormal(self, n: int) -> np.ndarray:
        base = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(n)], dtype=float)
        vecs: List[np.ndarray] = [base, np.roll(base, 1)]
        for P in [2, 4, 5, 8, 10, 16, 20, 25, 32, 40, 80]:
            half = max(1, P // 2)
            pat = np.concatenate([np.ones(half), -np.ones(P - half)])
            v = np.resize(pat, n).astype(float)
            vecs.append(v)
            vecs.append(np.roll(v, max(1, P // 4)))
        for sz in [3, 6, 12]:
            for st in range(0, n, 2 * sz):
                v = np.zeros(n, dtype=float)
                v[st : min(st + sz, n)] = 1.0
                v[min(st + sz, n) : min(st + 2 * sz, n)] = -1.0
                vecs.append(v)
        while len(vecs) < n:
            vecs.append(np.roll(base, len(vecs)))
        M = np.stack(vecs[:n], axis=1)
        Q = self._mgs_columns(M, eps=self.EPS_ABS)
        return Q.T

    def _build_channel_bases(self, n: int) -> Dict[str, np.ndarray]:
        B: Dict[str, np.ndarray] = {}
        B_dct2 = self._dct_ii(n)
        B_dst2 = self._dst_ii(n)
        B_dct4 = self._dct_iv(n)
        B_dct3 = B_dct2.T  # inverse of DCT-II is DCT-III; both orthonormal under this scaling
        B_haar = self._haar_like_orthonormal(n)
        B_sq = self._square_wave_orthonormal(n)

        B["z1"] = B_dct2
        B["y"] = B_dst2
        B["z2"] = B_dct4
        B["beta"] = B_dct3
        B["e"] = B_dct3[::-1, :]
        B["theta"] = B_haar
        B["post"] = B_sq
        return B

    # -------------- linear algebra helpers --------------
    def _mgs_columns(
        self,
        M: np.ndarray,
        eps: float = 1e-8,
        fallback_rows: Optional[np.ndarray] = None,
        U_comp: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        # Deterministic modified Gram-Schmidt with reorthogonalization; columns assumed in M
        n, k = M.shape
        Q = np.zeros((n, k), dtype=float)
        used_idx: set = set()
        for j in range(k):
            v = M[:, j].copy()
            if U_comp is not None and U_comp.size > 0:
                v = v - U_comp @ (U_comp.T @ v)
            for _ in range(2):
                for i in range(j):
                    rij = float(np.dot(Q[:, i], v))
                    v = v - rij * Q[:, i]
            nj = float(np.linalg.norm(v))
            if nj < eps and fallback_rows is not None:
                for idx in range(fallback_rows.shape[0]):
                    if idx in used_idx:
                        continue
                    cand = fallback_rows[idx, :].copy()
                    if U_comp is not None and U_comp.size > 0:
                        cand = cand - U_comp @ (U_comp.T @ cand)
                    for _ in range(2):
                        for i in range(j):
                            rij = float(np.dot(Q[:, i], cand))
                            cand = cand - rij * Q[:, i]
                    nc = float(np.linalg.norm(cand))
                    if nc >= eps:
                        v = cand
                        nj = nc
                        used_idx.add(idx)
                        break
            if nj < eps:
                e = np.zeros(n, dtype=float)
                e[j % n] = 1.0
                v = e
                nj = 1.0
            Q[:, j] = v / nj
        return Q

    def _balanced_mask(self, n: int) -> np.ndarray:
        return np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(n)], dtype=float)

    def _chirp_for(self, channel: str, layer: int) -> np.ndarray:
        base = self._balanced_mask(self.N)
        shift = (self._CHIRP_SHIFT[channel] * layer) % self.N
        return np.roll(base, shift)

    def _row_index(self, channel: str, p: int) -> int:
        return int((p + self._ROW_OFFSETS[channel]) % self.N)

    # -------------- layer mixer for 4D complement --------------
    def _givens(self, n: int, i: int, j: int, phi: float) -> np.ndarray:
        G = np.eye(n)
        c = np.cos(phi)
        s = np.sin(phi)
        G[i, i] = c
        G[j, j] = c
        G[i, j] = -s
        G[j, i] = s
        return G

    def _layer_mixer(self, layer: int) -> np.ndarray:
        # 4x4 orthogonal mixer with period 13: R_base^(layer mod 13)
        phi1, phi2, phi3 = (np.pi / 13.0, 2.0 * np.pi / 13.0, 3.0 * np.pi / 13.0)
        Rb = self._givens(4, 0, 1, phi1) @ self._givens(4, 1, 2, phi2) @ self._givens(4, 2, 3, phi3)
        e = layer % 13
        R = np.eye(4)
        for _ in range(e):
            R = R @ Rb
        return R

    # -------------- precompute slot directions --------------
    def _compute_slot_directions(self) -> None:
        total_slots = self.L * self.n_qubits
        for p in range(total_slots):
            if p >= self.N:
                for ch in self._ALL_CHANNELS:
                    self._u_vectors[ch].append(np.zeros(self.N, dtype=float))
                continue
            layer = p // self.n_qubits

            # build 3 local rows with chirp masks
            V3_cols: List[np.ndarray] = []
            dicts3: List[np.ndarray] = []
            for ch in self._CHANNELS_3:
                d = self._chirp_for(ch, layer)
                B = self._bases[ch]
                r = self._row_index(ch, p)
                v = d * B[r, :]
                V3_cols.append(v)
                dicts3.append(B)
            M3 = np.stack(V3_cols, axis=1)
            U3 = self._mgs_columns(M3, eps=self.EPS_ABS)
            for j, ch in enumerate(self._CHANNELS_3):
                self._u_vectors[ch].append(U3[:, j])

            # complement rows for 4 channels
            W_perp_cols: List[np.ndarray] = []
            dicts4: List[np.ndarray] = []
            norms: List[float] = []
            for ch in self._CHANNELS_4:
                d = self._chirp_for(ch, layer)
                B = self._bases[ch]
                r = self._row_index(ch, p)
                w = d * B[r, :]
                w_perp = w - U3 @ (U3.T @ w)
                W_perp_cols.append(w_perp)
                dicts4.append(B)
                norms.append(float(np.linalg.norm(w_perp)))
            M4 = np.stack(W_perp_cols, axis=1)

            # degeneracy check and fallback
            need_qr = False
            maxn = max(norms) if len(norms) > 0 else 0.0
            for val in norms:
                if val < self.EPS_ABS or (maxn > 0 and val / maxn < self.EPS_REL):
                    need_qr = True
                    break
            if not need_qr:
                U4 = self._mgs_columns(M4, eps=self.EPS_ABS, fallback_rows=dicts4[0], U_comp=U3)
            else:
                # deterministic Householder QR on concatenated [U3 | M4]
                A = np.concatenate([U3, M4], axis=1)
                Q_full, _ = np.linalg.qr(A, mode="reduced")
                U4 = Q_full[:, 3:7]

            # layer-rotated 4D complement
            Rmix = self._layer_mixer(layer)
            U4_mix = U4 @ Rmix
            for j, ch in enumerate(self._CHANNELS_4):
                self._u_vectors[ch].append(U4_mix[:, j])

    # -------------- circuit construction --------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map. Uses L=ceil(80/Q) layers with full coverage.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        xt = np.asarray(x, dtype=float).reshape(-1)
        if xt.size != self.N:
            raise ValueError("Input x must have shape (80,)")
        xt = xt - self.mu_train

        Q = self.n_qubits
        L = self.L
        total_slots = L * Q

        for layer in range(L):
            # local ZYZ with RX(pi/2)
            for q in range(Q):
                p = layer * Q + q
                qml.RX(phi=np.pi / 2.0, wires=q)
                if p < self.N:
                    th_z1 = 2.0 * np.pi * self._c_table["z1"][p] * float(np.dot(self._u_vectors["z1"][p], xt))
                    th_y = 2.0 * np.pi * self._c_table["y"][p] * float(np.dot(self._u_vectors["y"][p], xt))
                    th_z2 = 2.0 * np.pi * self._c_table["z2"][p] * float(np.dot(self._u_vectors["z2"][p], xt))
                else:
                    th_z1 = 0.0
                    th_y = 0.0
                    th_z2 = 0.0
                qml.RZ(phi=th_z1, wires=q)
                qml.RY(phi=th_y, wires=q)
                qml.RZ(phi=th_z2, wires=q)

            # brickwork entanglers (wrap pairs)
            start = 0 if (layer % 2 == 0) else 1
            for j in range(start, start + Q, 2):
                i = j % Q
                k = (j + 1) % Q
                p_left = layer * Q + i
                if p_left < total_slots:
                    if p_left < self.N:
                        beta = 2.0 * np.pi * self._c_table["beta"][p_left] * float(
                            np.dot(self._u_vectors["beta"][p_left], xt)
                        )
                        dth = 2.0 * np.pi * self._c_table["theta"][p_left] * float(
                            np.dot(self._u_vectors["theta"][p_left], xt)
                        )
                        phi_edge = 2.0 * np.pi * self._c_table["e"][p_left] * float(
                            np.dot(self._u_vectors["e"][p_left], xt)
                        )
                    else:
                        beta = 0.0
                        dth = 0.0
                        phi_edge = 0.0
                    # XY with symmetric RZ wrappers
                    qml.RZ(phi=beta / 2.0, wires=i)
                    qml.RZ(phi=-beta / 2.0, wires=k)
                    qml.IsingXY(phi=-2.0 * (self.xy_base_angle + dth), wires=[i, k])
                    qml.RZ(phi=-beta / 2.0, wires=i)
                    qml.RZ(phi=beta / 2.0, wires=k)
                    if self.include_zz:
                        qml.IsingZZ(phi=phi_edge, wires=[i, k])

            # post-RZ per qubit
            for q in range(Q):
                p = layer * Q + q
                if p < self.N:
                    th_post = 2.0 * np.pi * self._c_table["post"][p] * float(
                        np.dot(self._u_vectors["post"][p], xt)
                    )
                else:
                    th_post = 0.0
                qml.RZ(phi=th_post, wires=q)
