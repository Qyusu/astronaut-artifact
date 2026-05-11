import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple, Dict, Optional


class PLADO_MSZ_MCZZ(BaseFeatureMap):
    """PLADO‑MSZ‑MCZZ Feature Map (Enforced Small‑Angle Regime, Deterministic Bases & Adaptive ZZ Budgeting)

    Deterministic, depth-scaled data reuploading with small-angle enforcement,
    orthonormal DCT bases, incoherence control, and adaptive ZZ activation.
    Works for any qubit count n_qubits >= 1 on 80-D inputs in [0,1].
    """

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        theta_max: float = 0.5,
        k_min: int = 10,
        mu_target: float = 0.25,
        lambda_comm: float = 1.0,
        mix_angle: float = 0.05,
        rx_angle: float = 0.2,
    ) -> None:
        """Initialize PLADO‑MSZ‑MCZZ feature map.

        Args:
            n_qubits (int): number of qubits (dynamic)
            depth (Optional[int], optional): number of layers; default ceil(80/n_qubits).
            theta_max (float, optional): enforced per-generator angle ceiling (rad). Defaults to 0.5.
            k_min (int, optional): minimum ZZ support per generator. Defaults to 10.
            mu_target (float, optional): incoherence threshold between A and B bases. Defaults to 0.25.
            lambda_comm (float, optional): commutator proxy weight (structural placeholder). Defaults to 1.0.
            mix_angle (float, optional): fixed small-angle ZZ mixer on ring. Defaults to 0.05.
            rx_angle (float, optional): per-layer RX mixing angle (small). Defaults to 0.2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.input_dim: int = 80
        self.depth: int = max(1, int(math.ceil(self.input_dim / max(1, n_qubits)))) if depth is None else int(depth)
        self.theta_max: float = float(theta_max)
        self.k_min: int = max(1, int(k_min))
        self.mu_target: float = float(mu_target)
        self.lambda_comm: float = float(lambda_comm)
        self.mix_angle: float = float(mix_angle)
        self.rx_angle: float = float(rx_angle)

        # Derived safe scaling for single-qubit encoders under worst-case x' in [-0.5,0.5]^80
        # Bound: |r·x'| <= 0.5 * ||r||_1 <= 0.5 * sqrt(80) for orthonormal rows
        self._sqrt_dim: float = math.sqrt(self.input_dim)
        self._alpha_safe: float = self.theta_max / (math.pi * self._sqrt_dim)

        # Build deterministic orthonormal bases A (DCT-II) and B (DCT-IV), select rows for n_qubits
        dct2 = self._dct_ii_matrix(self.input_dim)
        dct4 = self._dct_iv_matrix(self.input_dim)
        A_idx = self._evenly_spaced_indices(self.input_dim, self.n_qubits, offset=0.5)
        base_shift = max(1, self.input_dim // max(2, self.n_qubits * 2))  # initial offset for B

        # Incoherence repair by deterministic shift scanning
        best_shift = 0
        B_idx_init = self._evenly_spaced_indices(self.input_dim, self.n_qubits, offset=0.5 + base_shift)
        A_sel = dct2[A_idx, :]
        mu_best = 1.0
        for attempt in range(0, 50):
            shift = (base_shift + attempt) % self.input_dim
            B_idx = ((B_idx_init + shift) % self.input_dim).astype(int)
            B_sel_try = dct4[B_idx, :]
            mu = np.max(np.abs(A_sel @ B_sel_try.T)) if self.n_qubits > 0 else 0.0
            if mu < mu_best:
                mu_best = float(mu)
                best_shift = shift
            if mu <= self.mu_target:
                best_shift = shift
                break
        B_idx = ((B_idx_init + best_shift) % self.input_dim).astype(int)
        B_sel = dct4[B_idx, :]

        self.A_rows: np.ndarray = A_sel  # (n_qubits, 80)
        self.B_rows: np.ndarray = B_sel  # (n_qubits, 80)

        # Prepare ZZ activation per-layer (deterministic perfect matchings + adaptive thinning)
        self.layer_edges: List[List[Tuple[int, int]]] = []
        self.layer_H_weights: List[List[np.ndarray]] = []  # per layer list of h_e vectors (80,)
        self.layer_beta: List[float] = []
        self.layer_alpha_z: List[float] = [self._alpha_safe for _ in range(self.depth)]
        self.layer_alpha_y: List[float] = [self._alpha_safe for _ in range(self.depth)]
        self.layer_rx_angle: List[float] = [self.rx_angle for _ in range(self.depth)]

        for l in range(self.depth):
            edges_all = self._perfect_matching(self.n_qubits, offset=(l % 2))
            m_edges = len(edges_all)
            if m_edges == 0:
                self.layer_edges.append([])
                self.layer_H_weights.append([])
                self.layer_beta.append(0.0)
                continue

            k_e_candidate = self.input_dim // m_edges
            if k_e_candidate >= self.k_min:
                edges_active = edges_all
            else:
                m_eff = max(1, self.input_dim // self.k_min)
                stride = max(1, int(math.ceil(m_edges / m_eff)))
                start = l % stride
                chosen = [i for i in range(m_edges) if (i % stride) == start]
                if len(chosen) > m_eff:
                    chosen = chosen[:m_eff]
                # If we selected fewer than m_eff due to divisibility, pad deterministically
                i_fill = 0
                while len(chosen) < m_eff and i_fill < m_edges:
                    if i_fill not in chosen:
                        chosen.append(i_fill)
                    i_fill += 1
                edges_active = [edges_all[i] for i in chosen]

            m_eff = len(edges_active)
            base_k = self.input_dim // m_eff
            remainder = self.input_dim - base_k * m_eff

            # Construct per-edge h_e weight vectors with contiguous, rotated supports
            h_list: List[np.ndarray] = []
            offset_feat = (l * self.k_min) % self.input_dim
            cursor = 0
            for e_id in range(m_eff):
                k_e = base_k + (1 if e_id < remainder else 0)
                idxs = [((offset_feat + cursor + b) % self.input_dim) for b in range(k_e)]
                cursor += k_e
                h = np.zeros((self.input_dim,), dtype=float)
                # Alternating signs within block, normalized
                scale = 1.0 / math.sqrt(max(1, k_e))
                for t, idx in enumerate(idxs):
                    sgn = 1.0 if (t % 2 == 0) else -1.0
                    h[idx] = sgn * scale
                h_list.append(h)

            # Beta per-layer: guarantee 4*pi*beta*0.5*sqrt(k_max) <= theta_max -> beta <= theta_max/(2*pi*sqrt(k_max))
            k_max = max(1, max(np.count_nonzero(h) for h in h_list))
            beta_l = self.theta_max / (2.0 * math.pi * math.sqrt(k_max))

            self.layer_edges.append(edges_active)
            self.layer_H_weights.append(h_list)
            self.layer_beta.append(beta_l)

        # Diagnostics (stored, no printing)
        self.diagnostics: Dict[str, object] = {
            "theta_max": self.theta_max,
            "alpha_safe": self._alpha_safe,
            "mu_max": float(np.max(np.abs(self.A_rows @ self.B_rows.T))) if self.n_qubits > 0 else 0.0,
            "best_shift_for_B": int(best_shift),
            "depth": self.depth,
            "k_min": self.k_min,
            "lambda_comm": self.lambda_comm,
            "mix_angle": self.mix_angle,
            "rx_angle": self.rx_angle,
            "edges_per_layer": [len(es) for es in self.layer_edges],
            "beta_per_layer": self.layer_beta,
        }

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the PLADO‑MSZ‑MCZZ feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Validate and center input deterministically
        if x is None:
            raise ValueError("Input x must not be None.")
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Expected x shape ({self.input_dim},), got {x.shape}.")
        x_centered = x - 0.5  # x' in [-0.5, 0.5]

        # Global Hadamards (pre and post)
        for w in range(self.n_qubits):
            qml.H(wires=w)

        two_pi = 2.0 * math.pi

        for l in range(self.depth):
            # Small RX mixer
            for w in range(self.n_qubits):
                qml.RX(phi=self.layer_rx_angle[l], wires=w)

            # Single-qubit data encodings on Z and Y with enforced small angles
            alpha_z = self.layer_alpha_z[l]
            alpha_y = self.layer_alpha_y[l]
            # compute angles for all wires using matrix-vector products
            # theta^Z_{l,j} = 2*pi*alpha_z * (A_j · x')
            # theta^Y_{l,j} = 2*pi*alpha_y * (B_j · x')
            thetas_z = two_pi * alpha_z * (self.A_rows @ x_centered)
            thetas_y = two_pi * alpha_y * (self.B_rows @ x_centered)
            for j in range(self.n_qubits):
                qml.RZ(phi=float(thetas_z[j]), wires=j)
                qml.RY(phi=float(thetas_y[j]), wires=j)

            # Data-driven ZZ encoders on a deterministic subset of edges
            beta = self.layer_beta[l]
            if len(self.layer_edges[l]) > 0:
                h_list = self.layer_H_weights[l]
                for (e_idx, (u, v)) in enumerate(self.layer_edges[l]):
                    h_e = h_list[e_idx]
                    y_e = float(np.dot(h_e, x_centered))
                    # IsingZZ(phi) implements exp(-i * phi/2 * Z\otimes Z)
                    # We want exp(-i * vartheta * Z\otimes Z), vartheta = 2*pi*beta*y_e -> phi = 2*vartheta
                    phi = 4.0 * math.pi * beta * y_e
                    qml.IsingZZ(phi=phi, wires=[u, v])

            # Small-angle ring ZZ mixer (data-independent)
            if self.n_qubits >= 2 and self.mix_angle != 0.0:
                for w in range(self.n_qubits):
                    u = w
                    v = (w + 1) % self.n_qubits
                    if u < v:  # apply each undirected edge once
                        qml.IsingZZ(phi=self.mix_angle, wires=[u, v])

        for w in range(self.n_qubits):
            qml.H(wires=w)

    # -------------------- Deterministic helpers --------------------
    @staticmethod
    def _dct_ii_matrix(N: int) -> np.ndarray:
        """Deterministic DCT-II orthonormal matrix of size N x N."""
        k = np.arange(N, dtype=float).reshape(N, 1)
        n = np.arange(N, dtype=float).reshape(1, N)
        mat = np.cos(math.pi / N * (n + 0.5) * k)
        mat *= math.sqrt(2.0 / N)
        mat[0, :] *= 1.0 / math.sqrt(2.0)
        return mat

    @staticmethod
    def _dct_iv_matrix(N: int) -> np.ndarray:
        """Deterministic DCT-IV orthonormal matrix of size N x N."""
        k = np.arange(N, dtype=float).reshape(N, 1)
        n = np.arange(N, dtype=float).reshape(1, N)
        mat = np.cos(math.pi / N * (n + 0.5) * (k + 0.5))
        mat *= math.sqrt(2.0 / N)
        return mat

    @staticmethod
    def _evenly_spaced_indices(N: int, M: int, offset: float = 0.5) -> np.ndarray:
        """Select M indices in [0, N) approximately evenly spaced with a fractional offset.
        Deterministic and unique by construction for typical M<=N.
        """
        if M <= 0:
            return np.zeros((0,), dtype=int)
        # center-of-bin sampling with offset
        idx = np.floor(((np.arange(M, dtype=float) + offset) * N) / M).astype(int) % N
        # ensure uniqueness by a deterministic bump forward on collisions
        seen = set()
        result = []
        for j in idx:
            t = int(j)
            while t in seen:
                t = (t + 1) % N
            result.append(t)
            seen.add(t)
        return np.array(result, dtype=int)

    @staticmethod
    def _perfect_matching(n: int, offset: int = 0) -> List[Tuple[int, int]]:
        """Deterministic perfect matching as list of pairs.
        offset=0 pairs (0,1),(2,3),...; offset=1 pairs (1,2),(3,4),..., wrap ignored.
        """
        if n < 2:
            return []
        pairs: List[Tuple[int, int]] = []
        start = offset % 2
        i = start
        while i + 1 < n:
            u, v = i, i + 1
            pairs.append((u, v))
            i += 2
        return pairs
