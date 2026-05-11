import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, sqrt, pi, cos, gcd, log
from typing import Dict, List, Tuple, Optional


class CDAPRDKSCPMCZZFeatureMap(BaseFeatureMap):
    """Concurrent Dual‑Axis Per‑Row with Distance‑and‑k Stratified ZZ via Chirp Permutations (CDA‑PR‑DkS‑CP‑MCZZ).

    Deterministic, non-trainable feature map designed to be size-agnostic and reproducible.
    - Dual-axis per-qubit encoders (RZ and RY) with Box∩L2 budgets and orthonormal per-row mixers.
    - Two-local ZZ terms stratified by distance d and sparsity k with chirp-based k-sparse supports.
    - Small incommensurate pre-ZZ phases and RX mixers to reduce commutation.

    Defaults target strong performance on n_qubits=10 noiseless simulators while remaining size-agnostic.
    """

    def __init__(
        self,
        n_qubits: int,
        L_fixed: Optional[int] = None,
        theta_max: float = 0.45,
        delta: float = 1e-3,
        S_Z: float = 0.42,
        S_Y: float = 0.42,
        S_ZZ_total: float = 0.16,
        phi_pad: float = 0.006,
        gamma_mixer: float = 0.02,
    ) -> None:
        """Initialize CDA‑PR‑DkS‑CP‑MCZZ.

        Args:
            n_qubits: number of qubits.
            L_fixed: layer count (defaults to ceil(80 / gcd(80, n_qubits))).
            theta_max: max per-row angle cap parameter.
            delta: probabilistic cap term for Box∩L2.
            S_Z: single-qubit Z-bank total budget.
            S_Y: single-qubit Y-bank total budget.
            S_ZZ_total: total ZZ budget across all (d,k) classes.
            phi_pad: tiny RX pad (rad) to avoid idle symmetries.
            gamma_mixer: small RX mixer per layer (rad) to break commutation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self._N_feat: int = 80
        g = gcd(self._N_feat, max(1, self.n_qubits))
        self.L_fixed: int = int(L_fixed) if L_fixed is not None else int(ceil(self._N_feat / g))
        self.theta_max: float = float(theta_max)
        self.delta: float = float(delta)
        self.S_Z: float = float(S_Z)
        self.S_Y: float = float(S_Y)
        self.S_ZZ_total: float = float(S_ZZ_total)
        self.phi_pad: float = float(phi_pad)
        self.gamma_mixer: float = float(gamma_mixer)

        # deterministic stride selection s_n (largest s<=n with gcd(s,80)=1, else 1)
        self._s_n: int = self._select_stride_s_n(self.n_qubits, self._N_feat)

        # deterministic chirp coefficients for supports (odd and not divisible by 5 mod 80)
        self._chirp_A: List[int] = [1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31]

        # distances and k-classes (filtered by feasibility for given n)
        base_d = [1, 2, 3, 5]
        self._D_list: List[int] = [d for d in base_d if 1 <= d <= max(1, self.n_qubits - 1)] or [1]
        self._K_list: List[int] = [2, 8, 20]

        # fixed incommensurate pre-ZZ phases (cycled by layer)
        self._phi_list: List[float] = [
            pi * (sqrt(2.0) - 1.0),
            0.5 * pi * (sqrt(3.0) - 1.0),
            (2.0 * pi) / (1.0 + (1.0 + 5.0) ** 0.5),  # approximately 2π/(1+√5)
        ]

        # orthonormal mixing matrices (80x80) for Z and Y banks
        self._MZ: np.ndarray = self._orthonormal_dct2(self._N_feat)
        self._MY: np.ndarray = self._orthonormal_dct4(self._N_feat)

        # precompute per-layer alphas for Z and Y banks
        self._alpha_Z, self._alpha_Y = self._build_single_qubit_banks()

        # per-layer (d,k) schedule (cycle deterministically)
        self._schedule_dk: List[Tuple[int, int]] = [
            (self._D_list[l % len(self._D_list)], self._K_list[(l // len(self._D_list)) % len(self._K_list)])
            for l in range(self.L_fixed)
        ]

        # precompute per-(d,k) edges, layer counts, and beta scalars
        self._edges_by_d: Dict[int, List[Tuple[int, int]]] = {d: self._edges_for_distance(d) for d in self._D_list}
        self._beta_dk: Dict[Tuple[int, int], float] = self._build_beta_scalars()

    # ----------------------------- helpers: mixers and caps -----------------------------
    def _select_stride_s_n(self, n: int, Nfeat: int) -> int:
        for s in range(max(2, n), 1, -1):
            if gcd(s, Nfeat) == 1:
                return s
        return 1

    def _orthonormal_dct2(self, N: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=np.float64)
        c0 = 1.0 / sqrt(N)
        c = sqrt(2.0 / N)
        for m in range(N):
            cm = c0 if m == 0 else c
            for n in range(N):
                M[m, n] = cm * cos(pi * (n + 0.5) * m / N)
        return M

    def _orthonormal_dct4(self, N: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=np.float64)
        c = sqrt(2.0 / N)
        for m in range(N):
            for n in range(N):
                M[m, n] = c * cos(pi / N * (n + 0.5) * (m + 0.5))
        return M

    def _alpha_cap(self, r_row: np.ndarray) -> float:
        l1 = float(np.sum(np.abs(r_row))) + 1e-18
        cap_bound = self.theta_max / (pi * l1)
        cap_prob = 1.0 / (2.0 * sqrt(2.0) * sqrt(-log(self.delta / 2.0)))
        return float(min(cap_bound, cap_prob))

    def _row_index(self, layer: int, q: int) -> int:
        # j(l,q) = ((l*n + q) * s_n) mod 80, 0-based
        return int(((layer * self.n_qubits + q) * self._s_n) % self._N_feat)

    def _row_vector_Z(self, layer: int, q: int) -> np.ndarray:
        return self._MZ[self._row_index(layer, q)]

    def _row_vector_Y(self, layer: int, q: int) -> np.ndarray:
        # offset by chirp coefficient to reduce Z/Y coherence deterministically
        a = self._chirp_A[layer % len(self._chirp_A)]
        idx = (self._row_index(layer, q) + a) % self._N_feat
        return self._MY[idx]

    def _build_single_qubit_banks(self) -> Tuple[np.ndarray, np.ndarray]:
        n, L = self.n_qubits, self.L_fixed
        # per-layer L2 radii
        RZ = sqrt(self.S_Z / max(1, L))
        RY = sqrt(self.S_Y / max(1, L))
        hatZ = np.zeros((L, n), dtype=np.float64)
        hatY = np.zeros((L, n), dtype=np.float64)
        # caps per (l,q)
        for l in range(L):
            for q in range(n):
                hatZ[l, q] = self._alpha_cap(self._row_vector_Z(l, q))
                hatY[l, q] = self._alpha_cap(self._row_vector_Y(l, q))
        # project onto L2 ball per layer by uniform scaling of the capped vector
        tildeZ = np.zeros_like(hatZ)
        tildeY = np.zeros_like(hatY)
        for l in range(L):
            nz = float(np.linalg.norm(hatZ[l]))
            ny = float(np.linalg.norm(hatY[l]))
            sz = 0.0 if nz == 0.0 else min(1.0, RZ / nz)
            sy = 0.0 if ny == 0.0 else min(1.0, RY / ny)
            tildeZ[l] = sz * hatZ[l]
            tildeY[l] = sy * hatY[l]
        # macro-normalize to match budgets exactly
        zsum = float(np.sum(tildeZ ** 2))
        ysum = float(np.sum(tildeY ** 2))
        etaZ = 0.0 if zsum == 0.0 else sqrt(self.S_Z / zsum)
        etaY = 0.0 if ysum == 0.0 else sqrt(self.S_Y / ysum)
        return etaZ * tildeZ, etaY * tildeY

    def _edges_for_distance(self, d: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n <= 1:
            return []
        edges: List[Tuple[int, int]] = []
        seen = set()
        for i in range(n):
            j = (i + d) % n
            a, b = (i, j) if i < j else (j, i)
            if a != b and (a, b) not in seen:
                edges.append((a, b))
                seen.add((a, b))
        return edges

    def _beta_cap(self, k: int) -> float:
        cap_bound = self.theta_max / (pi * sqrt(float(k)))
        cap_prob = 1.0 / (2.0 * sqrt(2.0) * sqrt(-log(self.delta / 2.0)))
        return float(min(cap_bound, cap_prob))

    def _build_beta_scalars(self) -> Dict[Tuple[int, int], float]:
        # distribute S_ZZ_total across (d,k) deterministically
        # base k weights (normalized from empirical split 0.07/0.05/0.04)
        base_k_weight = {2: 0.4375, 8: 0.3125, 20: 0.25}
        # distance weights favor local couplings
        dist_weights_all = {1: 0.5, 2: 0.25, 3: 0.15, 5: 0.10}
        # renormalize present distances
        present_dw_sum = sum(dist_weights_all.get(d, 0.0) for d in self._D_list)
        dist_weight = {d: (dist_weights_all.get(d, 0.0) / present_dw_sum) for d in self._D_list}

        # count layers per (d,k)
        count_dk: Dict[Tuple[int, int], int] = {}
        for d, k in self._schedule_dk:
            count_dk[(d, k)] = count_dk.get((d, k), 0) + 1

        beta_dk: Dict[Tuple[int, int], float] = {}
        for d in self._D_list:
            edges = self._edges_by_d[d]
            m = max(0, len(edges))
            if m == 0:
                for k in self._K_list:
                    beta_dk[(d, k)] = 0.0
                continue
            for k in self._K_list:
                Ldk = count_dk.get((d, k), 0)
                if Ldk == 0:
                    beta_dk[(d, k)] = 0.0
                    continue
                frac = dist_weight[d] * base_k_weight[k]
                Sdk = self.S_ZZ_total * frac
                hat = self._beta_cap(k)
                Rdk = sqrt(Sdk / Ldk)
                norm_u = sqrt(m) * hat
                s = 0.0 if norm_u == 0.0 else min(1.0, Rdk / norm_u)
                tilde = s * hat
                sumsq = Ldk * (m * tilde * tilde)
                eta = 0.0 if sumsq == 0.0 else sqrt(Sdk / sumsq)
                beta_dk[(d, k)] = float(eta * tilde)
        return beta_dk

    def _h_sparse_dot_chirp(self, layer: int, edge_index: int, k: int, x_centered: np.ndarray) -> float:
        # k-sparse, L2-normalized chirp support with alternating signs
        N = self._N_feat
        a_l = self._chirp_A[layer % len(self._chirp_A)]
        base = (a_l * (edge_index + 1) * (edge_index + 1) + self._s_n * (edge_index + 1) + 7 * (layer + 1)) % N
        step = self._chirp_A[(layer + edge_index) % len(self._chirp_A)]
        inv_norm = 1.0 / sqrt(float(k))
        acc = 0.0
        for t in range(k):
            idx = int((base + step * t) % N)
            sgn = 1.0 if (t % 2 == 0) else -1.0
            acc += sgn * float(x_centered[idx])
        return inv_norm * acc

    # ----------------------------- circuit -----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # center and shape-check input
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != self._N_feat:
            if x.shape[0] > self._N_feat:
                x = x[: self._N_feat]
            else:
                x = np.pad(x, (0, self._N_feat - x.shape[0]), mode="constant")
        x_centered = x - 0.5

        # initial Hadamards
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        for l in range(self.L_fixed):
            # tiny RX pad on all qubits
            if self.phi_pad != 0.0:
                for q in range(self.n_qubits):
                    qml.RX(phi=self.phi_pad, wires=q)

            # dual-axis single-qubit encoding
            for q in range(self.n_qubits):
                # RZ
                rZ = self._row_vector_Z(layer=l, q=q)
                dotZ = float(np.dot(rZ, x_centered))
                angZ = 2.0 * pi * float(self._alpha_Z[l, q]) * dotZ
                qml.RZ(phi=angZ, wires=q)
                # RY (use shifted Y bank row)
                rY = self._row_vector_Y(layer=l, q=q)
                dotY = float(np.dot(rY, x_centered))
                angY = 2.0 * pi * float(self._alpha_Y[l, q]) * dotY
                qml.RY(phi=angY, wires=q)

            # pre-ZZ fixed incommensurate phase layer on stratified distance
            d, k = self._schedule_dk[l]
            phi_pref = self._phi_list[l % len(self._phi_list)]
            edges = self._edges_by_d[d]
            for (i, j) in edges:
                qml.CPhase(phi=phi_pref, wires=[i, j])

            # data-dependent ZZ on same edges with k-sparse supports
            beta = self._beta_dk.get((d, k), 0.0)
            if beta != 0.0 and self.n_qubits > 1:
                for ei, (i, j) in enumerate(edges):
                    hx = self._h_sparse_dot_chirp(layer=l, edge_index=ei, k=k, x_centered=x_centered)
                    qml.IsingZZ(phi=2.0 * pi * beta * hx, wires=[i, j])

            # small RX mixer at end of layer
            if self.gamma_mixer != 0.0:
                for q in range(self.n_qubits):
                    qml.RX(phi=self.gamma_mixer, wires=q)

        # final Hadamards
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)
