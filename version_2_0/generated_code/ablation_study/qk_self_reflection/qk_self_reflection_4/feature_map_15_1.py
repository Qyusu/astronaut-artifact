import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Optional, Tuple


class CWHIP_ZYZ_C4_BrickMAD_EdgeZZ(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑C4‑BrickMAD‑EdgeZZ (Purely Linear, Full‑Coverage) — Refined

    Deterministic, linear feature map implementing:
      - Local Z–Y–Z with RX(pi/2) pre-rotation
      - Brickwork IsingXY entanglers (with symmetric RZ wrappers) and small ZZ edges
      - Deterministic low-coherence dictionaries + balanced chirp masks
      - Tri-QR single-qubit orthonormalization and 4-vector complement orthonormalization

    All angles are strictly linear functions of x and precomputed constants.

    Args:
        n_qubits (int): number of qubits
        include_zz (bool, optional): include small ZZ edge per pair. Defaults to True.
        xy_base_angle (float, optional): base XY angle theta0. Defaults to np.pi/4.
        encode_scale (float, optional): global multiplier on all angles. Defaults to 1.0.
        mu_train (Optional[np.ndarray], optional): training mean (80,). If None, uses 0.5*ones.
            This is a fixed constant; the online embedding remains linear in (x - mu_train).
        sigma_default (float, optional): default robust scale used when per-slot scales are not
            provided (heuristic for centered [0,1] data). Defaults to 0.3.
    """

    # fixed problem constants
    N_LOGICAL: int = 80
    EPS_ORTHO: float = 1e-8

    # channel names used internally
    _CHANNELS_3: Tuple[str, str, str] = ("z1", "y", "z2")
    _CHANNELS_4: Tuple[str, str, str, str] = ("beta", "theta", "e", "post")
    _ALL_CHANNELS: Tuple[str, ...] = _CHANNELS_3 + _CHANNELS_4

    # deterministic channel offsets (row selection)
    _ROW_OFFSETS: Dict[str, int] = {
        "z1": 0,
        "y": 37,
        "z2": 53,
        "beta": 17,
        "e": 23,
        "theta": 61,
        "post": 43,
    }

    # deterministic chirp shift offsets (coprime to 80 where possible)
    _CHIRP_SHIFT: Dict[str, int] = {
        "z1": 13,
        "y": 7,
        "z2": 19,
        "beta": 11,
        "e": 17,
        "theta": 23,
        "post": 29,
    }

    # target small-angle magnitudes (radians) for robust informative regime
    _TARGET_ANGLE: Dict[str, float] = {
        "z1": 0.20,
        "y": 0.14,
        "z2": 0.11,
        "beta": 0.12,
        "e": 0.11,
        "theta": 0.12,  # keep |delta_theta| <= theta0/6 when theta0=pi/4
        "post": 0.07,
    }

    def __init__(
        self,
        n_qubits: int,
        include_zz: bool = True,
        xy_base_angle: float = np.pi / 4,
        encode_scale: float = 1.0,
        mu_train: Optional[np.ndarray] = None,
        sigma_default: float = 0.3,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.include_zz: bool = bool(include_zz)
        self.xy_base_angle: float = float(xy_base_angle)
        self.encode_scale: float = float(encode_scale)
        self.N: int = int(self.N_LOGICAL)
        self.L: int = int(np.ceil(self.N / max(1, self.n_qubits)))

        # training mean constant (80,)
        if mu_train is None:
            self.mu_train: np.ndarray = np.full((self.N,), 0.5, dtype=float)
        else:
            mt = np.asarray(mu_train, dtype=float).reshape(-1)
            if mt.size != self.N:
                raise ValueError("mu_train must have shape (80,)")
            self.mu_train = mt

        # per-channel default robust scale used to compute c = t/(2*pi*sigma)
        self.sigma_default: float = float(sigma_default)

        # build deterministic orthonormal bases for each channel
        self._bases: Dict[str, np.ndarray] = self._build_channel_bases(self.N)

        # precompute per-slot orthonormal directions u_a(p) for all channels
        self._u_vectors: Dict[str, List[np.ndarray]] = {ch: [] for ch in self._ALL_CHANNELS}
        self._compute_slot_directions()

        # build per-slot scaling constants c_{a,p}; by default use single sigma_default
        self._c_table: Dict[str, np.ndarray] = {}
        for ch in self._ALL_CHANNELS:
            t = self._TARGET_ANGLE[ch]
            sigma = self.sigma_default
            c = (t / (2.0 * np.pi * sigma)) * self.encode_scale
            vec = np.full((self.L * self.n_qubits,), c, dtype=float)
            # zero out slots >= 80
            if self.L * self.n_qubits > self.N:
                vec[self.N :] = 0.0
            self._c_table[ch] = vec

    # ========== Dictionary builders ==========
    def _dct_ii(self, n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        mat = np.cos(np.pi * (j + 0.5) * k / n)
        mat = mat * np.sqrt(2.0 / n)
        mat[0, :] = mat[0, :] / np.sqrt(2.0)
        return mat

    def _dct_iv(self, n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        mat = np.cos(np.pi * (j + 0.5) * (k + 0.5) / n)
        mat = mat * np.sqrt(2.0 / n)
        return mat

    def _dst_ii(self, n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        mat = np.sin(np.pi * (j + 1) * (k + 1) / (n + 1))
        mat = mat * np.sqrt(2.0 / (n + 1))
        return mat

    def _generate_haar_like(self, n: int) -> np.ndarray:
        # Deterministic localized Haar-like dictionary (not necessarily orthonormal)
        vecs: List[np.ndarray] = []
        # DC vector
        vecs.append(np.ones(n, dtype=float))
        # Dyadic-like scales and some non-dyadic to fit length 80
        block_sizes = [1, 2, 4, 5, 8, 10, 16, 20, 40]
        for b in block_sizes:
            step = 2 * b
            if step == 0:
                continue
            for start in range(0, n, step):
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
        # Pad with shifted boxcars if needed
        if len(vecs) < n:
            for shift in range(n):
                v = np.zeros(n, dtype=float)
                v[shift] = 1.0
                vecs.append(v)
                if len(vecs) >= n:
                    break
        # Orthonormalize by deterministic MGS
        M = np.stack(vecs[:n], axis=1)
        Q = self._mgs_columns(M, eps=self.EPS_ORTHO)
        return Q.T  # rows as basis vectors

    def _generate_square_wave_basis(self, n: int) -> np.ndarray:
        # Build a square-wave dictionary then orthonormalize
        vecs: List[np.ndarray] = []
        # base alternating and its roll
        base = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(n)])
        vecs.append(base)
        vecs.append(np.roll(base, 1))
        # periodic square waves of various periods
        periods = [2, 4, 5, 8, 10, 16, 20, 25, 32, 40, 80]
        for P in periods:
            half = max(1, P // 2)
            pattern = np.concatenate([np.ones(half), -np.ones(P - half)])
            v = np.resize(pattern, n).astype(float)
            vecs.append(v)
            vecs.append(np.roll(v, P // 4 if P >= 4 else 1))
        # add shifted blocks
        for size in [3, 6, 12]:
            for start in range(0, n, size * 2):
                v = np.zeros(n, dtype=float)
                v[start : min(start + size, n)] = 1.0
                v[min(start + size, n) : min(start + 2 * size, n)] = -1.0
                vecs.append(v)
        # ensure we have at least n candidates
        while len(vecs) < n:
            vecs.append(np.roll(base, len(vecs)))
        M = np.stack(vecs[:n], axis=1)
        Q = self._mgs_columns(M, eps=self.EPS_ORTHO)
        return Q.T

    def _build_channel_bases(self, n: int) -> Dict[str, np.ndarray]:
        B: Dict[str, np.ndarray] = {}
        B_dct2 = self._dct_ii(n)  # orthonormal
        B_dst2 = self._dst_ii(n)  # orthonormal
        B_dct4 = self._dct_iv(n)  # orthonormal
        B_dct3 = B_dct2.T  # orthonormal (inverse of DCT-II)
        B_haar = self._generate_haar_like(n)  # orthonormal by construction
        B_sq = self._generate_square_wave_basis(n)  # orthonormal by construction

        B["z1"] = B_dct2
        B["y"] = B_dst2
        B["z2"] = B_dct4
        B["beta"] = B_dct3
        B["e"] = B_dct3[::-1, :]  # reversed rows of DCT-III
        B["theta"] = B_haar
        B["post"] = B_sq
        return B

    # ========== Orthonormalization helpers ==========
    def _mgs_columns(
        self,
        M: np.ndarray,
        eps: float = 1e-8,
        fallback_rows: Optional[np.ndarray] = None,
        U_comp: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        # Deterministic modified Gram-Schmidt with reorthogonalization
        # M: shape (n, k) with column vectors; returns Q of same shape, orthonormal columns
        n, k = M.shape
        Q = np.zeros((n, k), dtype=float)
        used_fallback_idx: set = set()
        for j in range(k):
            v = M[:, j].copy()
            # project to complement if provided
            if U_comp is not None and U_comp.size > 0:
                v = v - U_comp @ (U_comp.T @ v)
            # MGS with two passes
            for _ in range(2):
                for i in range(j):
                    rij = np.dot(Q[:, i], v)
                    v = v - rij * Q[:, i]
            nj = np.linalg.norm(v)
            if nj < eps and fallback_rows is not None:
                # deterministic scan for fallback row
                for idx in range(fallback_rows.shape[0]):
                    if idx in used_fallback_idx:
                        continue
                    cand = fallback_rows[idx, :].copy()
                    if U_comp is not None and U_comp.size > 0:
                        cand = cand - U_comp @ (U_comp.T @ cand)
                    # orthogonalize against existing Q
                    for _ in range(2):
                        for i in range(j):
                            rij = np.dot(Q[:, i], cand)
                            cand = cand - rij * Q[:, i]
                    nc = np.linalg.norm(cand)
                    if nc >= eps:
                        v = cand
                        nj = nc
                        used_fallback_idx.add(idx)
                        break
            if nj < eps:
                # final deterministic fallback to standard basis
                e = np.zeros(n, dtype=float)
                e[j % n] = 1.0
                v = e
                nj = 1.0
            Q[:, j] = v / nj
        return Q

    def _balanced_mask(self, n: int) -> np.ndarray:
        # +1 on odd (1-based) indices, -1 on even -> in 0-based: +1 at even positions
        return np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(n)], dtype=float)

    def _chirp_for(self, channel: str, layer: int) -> np.ndarray:
        base = self._balanced_mask(self.N)
        shift = (self._CHIRP_SHIFT[channel] * layer) % self.N
        return np.roll(base, shift)

    def _row_index(self, channel: str, p: int) -> int:
        return int((p + self._ROW_OFFSETS[channel]) % self.N)

    def _compute_slot_directions(self) -> None:
        # Precompute u-vectors per logical slot p for all channels
        total_slots = self.L * self.n_qubits
        for p in range(total_slots):
            if p >= self.N:
                # store zero vectors for padding slots
                for ch in self._ALL_CHANNELS:
                    self._u_vectors[ch].append(np.zeros(self.N, dtype=float))
                continue
            layer = p // self.n_qubits
            # masked rows for 3 local channels
            cols_3: List[np.ndarray] = []
            fb_3: List[np.ndarray] = []
            for ch in self._CHANNELS_3:
                d = self._chirp_for(ch, layer)
                B = self._bases[ch]
                r = self._row_index(ch, p)
                v = d * B[r, :]
                cols_3.append(v)
                fb_3.append(B)  # fallback from same dict
            M3 = np.stack(cols_3, axis=1)
            # Fallback rows matrix: stack of dict rows is not directly used; pass one dict per channel when needed
            # Here, we pass concatenated rows is not ideal; instead, reuse per-channel inside _mgs via fallback_rows=B
            U3 = self._mgs_columns(M3, eps=self.EPS_ORTHO)
            # Map and store u-vectors per channel
            for j, ch in enumerate(self._CHANNELS_3):
                self._u_vectors[ch].append(U3[:, j])

            # Prepare 4 raw rows for 2q/post channels and project to complement of U3
            U3_full = U3  # (80,3)
            cols_4: List[np.ndarray] = []
            dicts_4: List[np.ndarray] = []
            for ch in self._CHANNELS_4:
                d = self._chirp_for(ch, layer)
                B = self._bases[ch]
                r = self._row_index(ch, p)
                w = d * B[r, :]
                w_perp = w - U3_full @ (U3_full.T @ w)
                cols_4.append(w_perp)
                dicts_4.append(B)
            M4 = np.stack(cols_4, axis=1)
            # For C4-ORTHO, allow fallback from the same dictionaries aggregated
            # We provide a generic fallback matrix by vertically stacking the dicts (use first by deterministic scan)
            # For simplicity and determinism, use the first dict in list for fallback; result remains valid
            fallback_rows = dicts_4[0]
            U4 = self._mgs_columns(M4, eps=self.EPS_ORTHO, fallback_rows=fallback_rows, U_comp=U3_full)
            for j, ch in enumerate(self._CHANNELS_4):
                self._u_vectors[ch].append(U4[:, j])

    # ========== Circuit ==========
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # center input
        xt = np.asarray(x, dtype=float).reshape(-1)
        if xt.size != self.N:
            raise ValueError("Input x must have shape (80,)")
        xt = xt - self.mu_train

        Q = self.n_qubits
        L = self.L
        total_slots = L * Q

        # Pre-apply single-qubit local blocks per layer
        for layer in range(L):
            # local ZYZ per qubit
            for q in range(Q):
                p = layer * Q + q
                # RX(pi/2) pre-rotation
                qml.RX(phi=np.pi / 2.0, wires=q)
                if p < self.N:
                    # angles: theta_a(p; x) = 2*pi * c_{a,p} * u_a(p)^T xt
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

            # brickwork two-qubit entanglers
            start = 0 if (layer % 2 == 0) else 1
            for j in range(start, start + Q, 2):
                i = j % Q
                k = (j + 1) % Q
                p_left = layer * Q + i
                # XY entangler with wrappers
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
                    # wrappers
                    qml.RZ(phi=beta / 2.0, wires=i)
                    qml.RZ(phi=-beta / 2.0, wires=k)
                    # IsingXY(phi) where phi = -2*(theta0 + delta_theta)
                    xy_phi = -2.0 * (self.xy_base_angle + dth)
                    qml.IsingXY(phi=xy_phi, wires=[i, k])
                    qml.RZ(phi=-beta / 2.0, wires=i)
                    qml.RZ(phi=beta / 2.0, wires=k)
                    # small ZZ edge
                    if self.include_zz:
                        qml.IsingZZ(phi=phi_edge, wires=[i, k])

            # post RZ per qubit
            for q in range(Q):
                p = layer * Q + q
                if p < self.N:
                    th_post = 2.0 * np.pi * self._c_table["post"][p] * float(
                        np.dot(self._u_vectors["post"][p], xt)
                    )
                else:
                    th_post = 0.0
                qml.RZ(phi=th_post, wires=q)
