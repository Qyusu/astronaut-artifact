import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Sequence, List, Tuple
import math
import zlib


class CLI_PREP_BiC_ZZ_V2(BaseFeatureMap):
    """Canonical‑Logical Interleaved Per‑Row Exact Projection with Bi‑Conjugated ZZ (v2).

    Device-agnostic, non-trainable feature map. Implements non-expansive macro-normalization,
    exact Box∩L2 projection, per-row angle caps, and bi-conjugated ZZ entanglers.

    Defaults target strong performance on 10-qubit noiseless sims while remaining scalable.

    Args:
        n_qubits (int): number of logical qubits (Q_log).
        L_z (int, optional): number of Z-encoding layers. Defaults to 4.
        L_y (int, optional): number of Y-encoding layers. Defaults to 4.
        S_z (float, optional): Z budget. Defaults to 1.0.
        S_y (float, optional): Y budget. Defaults to 1.0.
        S_zz (float, optional): ZZ budget. Defaults to 0.5.
        k_support (int, optional): sparsity of ZZ supports (nonzeros in h_e). Defaults to 8.
        distances (Optional[Sequence[int]], optional): ring distances cycled across layers. Defaults to (1,2,3,4).
        theta_max (float, optional): per-gate angle cap (rad). Defaults to 0.6.
        delta (float, optional): safety constant for caps. Defaults to 1e-3.
        mu_target (float, optional): coherence filter threshold between r^Z and r^Y. Defaults to 0.08.
        psi_biconj (float, optional): conjugation angle for ZZ via RY. Defaults to 0.3.
        gamma_pre (float, optional): pre-mixing RX angle per layer. Defaults to 0.35.
        gamma_post_z (float, optional): post-mixing RX angle on Z-layers. Defaults to 0.7.
        gamma_post_y (float, optional): post-mixing RY angle on Y-layers. Defaults to 0.7.
        seed (int, optional): RNG seed for determinism. Defaults to 7.
    """

    def __init__(
        self,
        n_qubits: int,
        L_z: int = 4,
        L_y: int = 4,
        S_z: float = 1.0,
        S_y: float = 1.0,
        S_zz: float = 0.5,
        k_support: int = 8,
        distances: Optional[Sequence[int]] = None,
        theta_max: float = 0.6,
        delta: float = 1e-3,
        mu_target: float = 0.08,
        psi_biconj: float = 0.3,
        gamma_pre: float = 0.35,
        gamma_post_z: float = 0.7,
        gamma_post_y: float = 0.7,
        seed: int = 7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core dims
        self.n_qubits: int = int(n_qubits)
        self.D: int = 80  # input feature dimension

        # hyperparameters
        self.L_z: int = int(L_z)
        self.L_y: int = int(L_y)
        self.L_total: int = self.L_z + self.L_y
        self.S_z: float = float(S_z)
        self.S_y: float = float(S_y)
        self.S_zz: float = float(S_zz)
        self.k_support: int = max(2, int(k_support))
        self.distances: Tuple[int, ...] = tuple(distances) if distances is not None else (1, 2, 3, 4)
        self.theta_max: float = float(theta_max)
        self.delta: float = float(delta)
        self.mu_target: float = float(mu_target)
        self.psi_biconj: float = float(psi_biconj)
        self.gamma_pre: float = float(gamma_pre)
        self.gamma_post_z: float = float(gamma_post_z)
        self.gamma_post_y: float = float(gamma_post_y)
        self.seed: int = int(seed)

        # safety const
        self._safety_const: float = 1.0 / (2.0 * math.sqrt(2.0) * math.sqrt(-math.log(self.delta / 2.0)))

        # build deterministic row banks r^Z and r^Y with coherence filtering
        self.rZ: np.ndarray
        self.rY: np.ndarray
        self.rZ, self.rY = self._make_rows_with_coherence()

        # per-entry caps α̂(r)
        self.alpha_hat_Z: np.ndarray = self._alpha_hat_from_rows(self.rZ)
        self.alpha_hat_Y: np.ndarray = self._alpha_hat_from_rows(self.rY)

        # exact Box∩L2 projection per layer then non-expansive macro-normalization
        self.alphaZ: np.ndarray = self._make_alphas(self.alpha_hat_Z, self.S_z, self.L_z)
        self.alphaY: np.ndarray = self._make_alphas(self.alpha_hat_Y, self.S_y, self.L_y)

        # pair schedule per layer and supports
        self.layer_pairs: List[List[Tuple[int, int]]] = self._build_pair_layers()
        self.layer_supports: List[List[np.ndarray]] = self._build_supports()

        # beta caps and projections
        self.beta_hat: float = min(self.theta_max / (math.pi * math.sqrt(self.k_support)), self._safety_const)
        self.beta_per_layer: List[np.ndarray] = self._make_betas()

    # ----------------------- deterministic helpers -----------------------
    def _hash_seed(self, *items: int) -> int:
        s = ("|".join(str(int(v)) for v in items)).encode()
        return int(zlib.adler32(s) & 0xFFFFFFFF)

    def _rademacher_vec(self, seed: int, size: int) -> np.ndarray:
        rng = np.random.RandomState(seed)
        v = rng.randint(0, 2, size=size).astype(np.float64)
        v[v == 0] = -1.0
        v[v == 1] = 1.0
        v *= (1.0 / math.sqrt(size))  # L2=1
        return v

    def _make_rows_with_coherence(self) -> Tuple[np.ndarray, np.ndarray]:
        # rZ: (L_z, Q, D); rY: (L_y, Q, D)
        Lz, Ly, Q, D = self.L_z, self.L_y, self.n_qubits, self.D
        rZ = np.zeros((Lz, Q, D), dtype=np.float64)
        rY = np.zeros((Ly, Q, D), dtype=np.float64)
        # primary Z rows
        for l in range(Lz):
            for q in range(Q):
                s = self._hash_seed(self.seed, 1001, l, q, D)
                rZ[l, q] = self._rademacher_vec(s, D)
        # Y rows with coherence filter vs corresponding Z row if available; otherwise vs layer-0 Z
        M = 80  # candidate limit
        refZ = rZ[0] if Lz > 0 else np.zeros((Q, D), dtype=np.float64)
        for l in range(Ly):
            for q in range(Q):
                ref = rZ[min(l, Lz - 1), q] if Lz > 0 else refZ[q]
                best = None
                best_abs = 1e9
                chosen = None
                for t in range(M):
                    s = self._hash_seed(self.seed, 2003, l, q, t, D)
                    cand = self._rademacher_vec(s, D)
                    c = float(np.dot(cand, ref))
                    ac = abs(c)
                    if ac <= self.mu_target:
                        chosen = cand
                        break
                    if ac < best_abs:
                        best_abs = ac
                        best = cand
                rY[l, q] = chosen if chosen is not None else best
        return rZ, rY

    def _alpha_hat_from_rows(self, rows: np.ndarray) -> np.ndarray:
        # rows: (L, Q, D)
        L, Q, _ = rows.shape
        out = np.zeros((L, Q), dtype=np.float64)
        for l in range(L):
            for q in range(Q):
                r = rows[l, q]
                l1 = float(np.sum(np.abs(r)))
                cap = min(self.theta_max / (math.pi * max(l1, 1e-12)), self._safety_const)
                out[l, q] = cap
        return out

    def _project_box_l2(self, u: np.ndarray, b: np.ndarray, R: float, tol: float = 1e-9, max_iter: int = 200) -> np.ndarray:
        # exact projection onto {0<=a<=b, ||a||<=R} for nonnegative u,b
        v = np.minimum(u, b)
        nv = float(np.linalg.norm(v))
        if nv <= R + 0.0:
            return v
        # bisection on lambda >= 0 for a(lambda)=min(b, u/(1+lambda)) to reach ||a||=R
        lam_lo = 0.0
        lam_hi = 1.0
        def norm_sq(lam: float) -> float:
            a = np.minimum(b, u / (1.0 + lam))
            return float(np.dot(a, a))
        # expand upper bound
        val_hi = norm_sq(lam_hi)
        while val_hi > R * R:
            lam_hi *= 2.0
            val_hi = norm_sq(lam_hi)
            if lam_hi > 1e12:
                break
        for _ in range(max_iter):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            val_mid = norm_sq(lam_mid)
            if abs(val_mid - R * R) <= max(tol * (R * R), 1e-18):
                break
            if val_mid > R * R:
                lam_lo = lam_mid
            else:
                lam_hi = lam_mid
        a = np.minimum(b, u / (1.0 + 0.5 * (lam_lo + lam_hi)))
        return a

    def _make_alphas(self, alpha_hat: np.ndarray, S_c: float, L_c: int) -> np.ndarray:
        if L_c == 0:
            return np.zeros((0, self.n_qubits), dtype=np.float64)
        R_layer = math.sqrt(S_c / max(L_c, 1))
        L, Q = alpha_hat.shape
        tilde = np.zeros_like(alpha_hat)
        for l in range(L):
            u = alpha_hat[l].copy()
            b = alpha_hat[l].copy()
            tilde[l] = self._project_box_l2(u=u, b=b, R=R_layer)
        # macro non-expansive normalization
        sum_norm2 = float(np.sum(tilde * tilde))
        if sum_norm2 <= 0.0:
            return tilde
        eta = min(1.0, math.sqrt(S_c / sum_norm2))
        return eta * tilde

    def _build_pair_layers(self) -> List[List[Tuple[int, int]]]:
        Q = self.n_qubits
        L = self.L_total
        layers: List[List[Tuple[int, int]]] = []
        if Q < 2:
            return [[] for _ in range(L)]
        for l in range(L):
            d_raw = self.distances[l % len(self.distances)] if len(self.distances) > 0 else 1
            d = int(d_raw) % Q
            if d == 0:
                d = 1
            used = [False] * Q
            pairs: List[Tuple[int, int]] = []
            start = l % Q
            for s in range(Q):
                i = (start + s) % Q
                if used[i]:
                    continue
                j = (i + d) % Q
                if i == j or used[j]:
                    continue
                pairs.append((i, j))
                used[i] = True
                used[j] = True
            layers.append(pairs)
        return layers

    def _chirp_support(self, layer: int, edge_idx: int) -> np.ndarray:
        # deterministic sparse support h in {+-1/sqrt(k),0}^D
        k = self.k_support
        D = self.D
        seed = self._hash_seed(self.seed, 701, layer, edge_idx, D, k)
        a = 2 * (seed % (D - 1)) + 1
        b = (seed // 7) % D
        c = (seed // 13) % D
        h = np.zeros(D, dtype=np.float64)
        used = set()
        t = 0
        while len(used) < k and t < 10 * k:
            idx = (a * t * t + b * t + c) % D
            if idx not in used:
                used.add(idx)
                sgn = 1.0 if ((t + (seed >> 3)) & 1) == 0 else -1.0
                h[idx] = sgn / math.sqrt(k)
            t += 1
        if len(used) < k:
            for i in range(D):
                if h[i] == 0.0:
                    sgn = 1.0 if ((i + (seed >> 5)) & 1) == 0 else -1.0
                    h[i] = sgn / math.sqrt(k)
                    if np.count_nonzero(h) >= k:
                        break
        return h

    def _build_supports(self) -> List[List[np.ndarray]]:
        supports: List[List[np.ndarray]] = []
        for l, pairs in enumerate(self.layer_pairs):
            hs: List[np.ndarray] = []
            for e_idx, _ in enumerate(pairs):
                hs.append(self._chirp_support(layer=l, edge_idx=e_idx))
            supports.append(hs)
        return supports

    def _make_betas(self) -> List[np.ndarray]:
        betas: List[np.ndarray] = []
        # per-layer projection radius (uniform over L_total)
        if self.L_total == 0:
            return betas
        R_layer = math.sqrt(self.S_zz / float(self.L_total))
        for l, pairs in enumerate(self.layer_pairs):
            m = len(pairs)
            if m == 0:
                betas.append(np.zeros((0,), dtype=np.float64))
                continue
            u = np.full((m,), self.beta_hat, dtype=np.float64)
            b = np.full((m,), self.beta_hat, dtype=np.float64)
            tilde = self._project_box_l2(u=u, b=b, R=R_layer)
            betas.append(tilde)
        # macro non-expansive normalization
        sum_norm2 = float(sum(np.dot(v, v) for v in betas))
        if sum_norm2 > 0.0:
            eta = min(1.0, math.sqrt(self.S_zz / sum_norm2))
            betas = [eta * v for v in betas]
        return betas

    # ----------------------------- circuit ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # initial H on logical register
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        # data centering
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.D:
            raise ValueError(f"Expected input of shape ({self.D},), got {x.shape}.")
        x_prime = x - 0.5

        # iterate layers: first Z-encoding layers, then Y-encoding layers
        for l in range(self.L_total):
            # pre mixing
            for q in range(self.n_qubits):
                qml.RX(phi=self.gamma_pre, wires=q)

            # bi-conjugated ZZ entanglers
            pairs = self.layer_pairs[l]
            supports = self.layer_supports[l]
            betas = self.beta_per_layer[l]
            for e_idx, (i, j) in enumerate(pairs):
                h_e = supports[e_idx]
                zz_angle = 2.0 * math.pi * betas[e_idx] * float(np.dot(h_e, x_prime))
                qml.RY(phi=self.psi_biconj, wires=i)
                qml.RY(phi=self.psi_biconj, wires=j)
                qml.IsingZZ(phi=zz_angle, wires=[i, j])
                qml.RY(phi=-self.psi_biconj, wires=i)
                qml.RY(phi=-self.psi_biconj, wires=j)

            # single-qubit encodings and post mixing depending on layer type
            if l < self.L_z:
                # Z-encoding layer
                for q in range(self.n_qubits):
                    theta_z = 2.0 * math.pi * self.alphaZ[l, q] * float(np.dot(self.rZ[l, q], x_prime))
                    qml.RZ(phi=theta_z, wires=q)
                for q in range(self.n_qubits):
                    qml.RX(phi=self.gamma_post_z, wires=q)
            else:
                ly = l - self.L_z
                for q in range(self.n_qubits):
                    theta_y = 2.0 * math.pi * self.alphaY[ly, q] * float(np.dot(self.rY[ly, q], x_prime))
                    qml.RY(phi=theta_y, wires=q)
                for q in range(self.n_qubits):
                    qml.RY(phi=self.gamma_post_y, wires=q)

        # final H
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)
