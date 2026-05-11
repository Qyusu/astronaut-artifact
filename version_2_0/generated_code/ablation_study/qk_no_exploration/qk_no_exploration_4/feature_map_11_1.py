import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, sqrt, pi, cos, log
from typing import Dict, List, Tuple


class IPRBL2PPkMCZZFeatureMap(BaseFeatureMap):
    """Interleaved Per‑Row Box∩L2 with Published Permutation and k‑Sparse Multi‑Chord ZZ (Operationalized).

    This implementation follows the idea's canonical structure with:
      - Interleaved Z/Y single-qubit encoders across 2*L0 layers
      - Deterministic per-row Box∩L2 projection with global budget normalization
      - Published (deterministic) permutation per layer (cyclic shift)
      - Multi-chord ZZ entanglers with k-sparse feature aggregation for k in {2, 8, 20}

    Notes:
      - Works for any number of qubits (n_qubits >= 1)
      - Input x is length-80, values in [0,1]; internally centered to x' = x - 0.5
      - No measurements are applied here
    """

    def __init__(
        self,
        n_qubits: int,
        L0: int | None = None,
        theta_max: float = 0.6,
        delta: float = 1e-4,
        S_Z: float = 0.42,
        S_Y: float = 0.42,
        S_ZZ_2: float = 0.07,
        S_ZZ_8: float = 0.05,
        S_ZZ_20: float = 0.04,
    ) -> None:
        """Initialize the IPR-BL2-PP-kMCZZ feature map.

        Args:
            n_qubits (int): number of qubits
            L0 (int | None, optional): base single-qubit layer count per bank.
                Defaults to ceil(80 / n_qubits).
            theta_max (float, optional): max rotation amplitude bound used in alpha/beta caps. Defaults to 0.6.
            delta (float, optional): probabilistic cap term. Defaults to 1e-4.
            S_Z (float, optional): total budget for Z-bank single-qubit channels. Defaults to 0.42.
            S_Y (float, optional): total budget for Y-bank single-qubit channels. Defaults to 0.42.
            S_ZZ_2 (float, optional): budget for k=2 ZZ bank. Defaults to 0.07.
            S_ZZ_8 (float, optional): budget for k=8 ZZ bank. Defaults to 0.05.
            S_ZZ_20 (float, optional): budget for k=20 ZZ bank. Defaults to 0.04.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L0: int = int(L0) if L0 is not None else int(ceil(80 / max(1, n_qubits)))
        self.theta_max: float = float(theta_max)
        self.delta: float = float(delta)
        self.S_Z: float = float(S_Z)
        self.S_Y: float = float(S_Y)
        self.S_ZZ: Dict[int, float] = {2: float(S_ZZ_2), 8: float(S_ZZ_8), 20: float(S_ZZ_20)}

        # internal fixed design choices
        self._N_feat: int = 80  # PCA-compressed feature dimension
        self._L_total: int = 2 * self.L0  # interleaved Z/Y
        self._bank_offsets: Dict[str, int] = {
            "Z": 0,     # row offset into mixing matrix for Z bank
            "Y": 37,    # distinct offset for Y bank (coprime-ish to 80 to reduce alignment)
        }
        self._k_list: List[int] = [2, 8, 20]  # k banks for ZZ
        # ring chord distance per k (deterministic, locality-aware)
        self._dist_map: Dict[int, int] = {2: 1, 8: 2, 20: 3}

        # precompute orthonormal mixing matrix (80x80 DCT-II, orthonormal)
        self._M: np.ndarray = self._orthonormal_dct2(self._N_feat)

        # build schedules and per-layer coefficients for single-qubit banks
        self._alpha_Z: np.ndarray
        self._alpha_Y: np.ndarray
        self._alpha_Z, self._alpha_Y = self._build_single_qubit_banks()

        # build ZZ schedule (assign each layer to a k) and per-k scalars per layer
        self._k_schedule: List[int] = [self._k_list[i % len(self._k_list)] for i in range(self._L_total)]
        self._beta_per_k: Dict[int, float] = self._build_beta_scalars()

    # ----------------------------- helpers (math/structures) -----------------------------
    def _orthonormal_dct2(self, N: int) -> np.ndarray:
        """Create an NxN orthonormal DCT-II matrix (float64, deterministic)."""
        M = np.zeros((N, N), dtype=np.float64)
        factor0 = 1.0 / np.sqrt(N)
        factor = np.sqrt(2.0 / N)
        for m in range(N):
            cm = factor0 if m == 0 else factor
            for n in range(N):
                M[m, n] = cm * cos(pi * (n + 0.5) * m / N)
        return M

    def _row_vector(self, bank: str, layer: int, q: int) -> np.ndarray:
        """Select deterministic row vector r_{l,q}^bank from the mixing matrix (L2-normalized)."""
        idx = (self._bank_offsets[bank] + layer * self.n_qubits + q) % self._N_feat
        # rows of M are orthonormal (L2=1)
        return self._M[idx]

    def _alpha_cap(self, r: np.ndarray) -> float:
        """Compute per-row alpha cap: min(theta_max/(pi||r||_1), 1/(2√2√(-ln(delta/2))))."""
        l1 = float(np.sum(np.abs(r))) + 1e-18
        cap_bound = self.theta_max / (pi * l1)
        cap_prob = 1.0 / (2.0 * np.sqrt(2.0) * np.sqrt(-log(self.delta / 2.0)))
        return float(min(cap_bound, cap_prob))

    def _build_single_qubit_banks(self) -> Tuple[np.ndarray, np.ndarray]:
        """Build alpha layers for Z and Y banks with Box∩L2 projection and global budget normalization."""
        n = self.n_qubits
        L0 = self.L0
        # per-layer L2 radius
        RZ = np.sqrt(self.S_Z / max(1, L0))
        RY = np.sqrt(self.S_Y / max(1, L0))

        # first compute unclipped caps per (l,q)
        hat_Z = np.zeros((L0, n), dtype=np.float64)
        hat_Y = np.zeros((L0, n), dtype=np.float64)
        for l in range(L0):
            for q in range(n):
                hat_Z[l, q] = self._alpha_cap(self._row_vector("Z", l, q))
                hat_Y[l, q] = self._alpha_cap(self._row_vector("Y", l, q))

        # project onto L2 ball per layer (scaling down if needed)
        tilde_Z = np.zeros_like(hat_Z)
        tilde_Y = np.zeros_like(hat_Y)
        for l in range(L0):
            nz = float(np.linalg.norm(hat_Z[l]))
            ny = float(np.linalg.norm(hat_Y[l]))
            sz = 0.0 if nz == 0.0 else min(1.0, RZ / nz)
            sy = 0.0 if ny == 0.0 else min(1.0, RY / ny)
            tilde_Z[l] = sz * hat_Z[l]
            tilde_Y[l] = sy * hat_Y[l]

        # global normalization to match budgets exactly
        sumsq_Z = float(np.sum(tilde_Z**2))
        sumsq_Y = float(np.sum(tilde_Y**2))
        eta_Z = 0.0 if sumsq_Z == 0.0 else np.sqrt(self.S_Z / sumsq_Z)
        eta_Y = 0.0 if sumsq_Y == 0.0 else np.sqrt(self.S_Y / sumsq_Y)
        alpha_Z = eta_Z * tilde_Z
        alpha_Y = eta_Y * tilde_Y
        return alpha_Z, alpha_Y

    def _edges_for_distance(self, d: int) -> List[Tuple[int, int]]:
        """Build unique undirected ring edges for chord distance d on n qubits with permutation handled later."""
        n = self.n_qubits
        if n <= 1 or d <= 0:
            return []
        edges = []
        used = set()
        for i in range(n):
            j = (i + d) % n
            a, b = (i, j) if i < j else (j, i)
            key = (a, b)
            if a != b and key not in used:
                edges.append(key)
                used.add(key)
        return edges

    def _beta_cap(self, k: int) -> float:
        """Compute beta cap per k-bank: min(theta_max/(pi sqrt(k)), 1/(2√2√(-ln(delta/2))))."""
        cap_bound = self.theta_max / (pi * np.sqrt(float(k)))
        cap_prob = 1.0 / (2.0 * np.sqrt(2.0) * np.sqrt(-log(self.delta / 2.0)))
        return float(min(cap_bound, cap_prob))

    def _build_beta_scalars(self) -> Dict[int, float]:
        """Precompute per-k constant beta value (identical for all edges in layers assigned to k) with budget norm."""
        n = self.n_qubits
        L_total = self._L_total
        beta_per_k: Dict[int, float] = {}
        # count layers per k
        layers_for_k: Dict[int, List[int]] = {k: [] for k in self._k_list}
        for l in range(L_total):
            layers_for_k[self._k_schedule[l]].append(l)

        for k in self._k_list:
            Lk = len(layers_for_k[k])
            if Lk == 0:
                beta_per_k[k] = 0.0
                continue
            d = min(self._dist_map[k], max(1, n - 1))
            edges = self._edges_for_distance(d)
            m = max(0, len(edges))
            if m == 0:
                beta_per_k[k] = 0.0
                continue
            hat = self._beta_cap(k)
            Rk = np.sqrt(max(0.0, self.S_ZZ[k]) / max(1, Lk))
            norm_u = np.sqrt(m) * hat
            s = 0.0 if norm_u == 0.0 else min(1.0, Rk / norm_u)
            # per-layer tilde norm^2 then global normalization to meet budget
            tilde_normsq = m * (s * hat) ** 2
            sumsq_all_layers = Lk * tilde_normsq
            eta = 0.0 if sumsq_all_layers == 0.0 else np.sqrt(self.S_ZZ[k] / sumsq_all_layers)
            beta_per_k[k] = float(eta * s * hat)
        return beta_per_k

    def _perm_wire(self, layer_total: int, q: int) -> int:
        """Published permutation: cyclic shift per layer (static, deterministic)."""
        return (q + layer_total) % self.n_qubits

    def _h_sparse_dot(self, layer_total: int, edge_index: int, k: int, x_centered: np.ndarray) -> float:
        """Compute h_e^T x' for k-sparse, L2-normalized h_e (deterministic, contiguous window with alternating signs)."""
        N = self._N_feat
        base = (17 * layer_total + 31 * edge_index + 7 * k) % N
        acc = 0.0
        inv_norm = 1.0 / np.sqrt(float(k))
        for t in range(k):
            idx = (base + t) % N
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
        # center input
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != self._N_feat:
            # if provided with a different length, truncate or pad deterministically with zeros to 80
            if x.shape[0] > self._N_feat:
                x = x[: self._N_feat]
            else:
                pad = np.zeros(self._N_feat - x.shape[0], dtype=np.float64)
                x = np.concatenate([x, pad], axis=0)
        x_centered = x - 0.5

        # initial global Hadamards
        for q in range(self.n_qubits):
            qml.Hadamard(wires=self._perm_wire(0, q))

        # build layers
        for l_tot in range(self._L_total):
            # per-layer mixing
            for q in range(self.n_qubits):
                qml.Hadamard(wires=self._perm_wire(l_tot, q))

            # choose bank and local layer index
            if (l_tot % 2) == 0:
                bank = "Z"
                l_local = l_tot // 2
                alpha_l = self._alpha_Z[l_local]
            else:
                bank = "Y"
                l_local = l_tot // 2
                alpha_l = self._alpha_Y[l_local]

            # single-qubit encoders
            for q in range(self.n_qubits):
                w = self._perm_wire(l_tot, q)
                r = self._row_vector(bank, l_local, q)
                angle = 2.0 * pi * float(alpha_l[q]) * float(np.dot(r, x_centered))
                if bank == "Z":
                    qml.RZ(phi=angle, wires=w)
                else:
                    qml.RY(phi=angle, wires=w)

            # ZZ entanglers for this layer
            k = self._k_schedule[l_tot]
            beta_edge = self._beta_per_k[k]
            if beta_edge != 0.0 and self.n_qubits > 1:
                d = min(self._dist_map[k], max(1, self.n_qubits - 1))
                edges = self._edges_for_distance(d)
                for ei, (i, j) in enumerate(edges):
                    wi = self._perm_wire(l_tot, i)
                    wj = self._perm_wire(l_tot, j)
                    hx = self._h_sparse_dot(layer_total=l_tot, edge_index=ei, k=k, x_centered=x_centered)
                    phi = 2.0 * pi * beta_edge * hx
                    qml.IsingZZ(phi=phi, wires=[wi, wj])

        # final global Hadamards
        for q in range(self.n_qubits):
            qml.Hadamard(wires=self._perm_wire(self._L_total, q))
