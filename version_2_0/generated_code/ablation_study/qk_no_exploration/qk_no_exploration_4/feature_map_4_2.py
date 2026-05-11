import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class IYZ_PEC_ECMC_V3(BaseFeatureMap):
    """Interleaved Y/Z Macrocycle with Soft Normalization and Hybrid Sparse-Frame Tilings (IYZ-PEC-ECMC v3)

    - Qubit-agnostic; designed for 80-D inputs in [0,1].
    - Interleaves Z- and Y-layers over 2*L0 layers, L0 = ceil(80/n_qubits).
    - Z-layers use hybrid rows: a fraction of sparse ±1/sqrt(k) rows plus dense frame rows.
    - Y-layers use dense frame rows.
    - Angles are explicitly capped into a small-angle regime via calibrated scaling.
    - Deterministic ZZ data chords with calibrated beta and ring ZZ mixer with dithering.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int | None = None,
        epsilon: float = 0.1,
        rho_s: float = 0.5,
        theta_max: float = 0.4,
        c_ent: float = 0.01,
        gamma_z: float = 0.1,
        gamma_y: float = 0.1,
        ring_phi: float = 0.03,
    ) -> None:
        """Initialize the IYZ-PEC-ECMC v3 feature map.

        Args:
            n_qubits (int): number of qubits
            depth (int | None): number of macrocycle blocks L0; default ceil(80/n_qubits)
            epsilon (float): soft normalization coefficient in [0,1]. Defaults to 0.1.
            rho_s (float): fraction of sparse rows in Z-layers (in [0,1]). Defaults to 0.5.
            theta_max (float): small-angle ceiling (rad) for induced rotations. Defaults to 0.4.
            c_ent (float): entangler attenuation constant. Defaults to 0.01.
            gamma_z (float): per Z-layer RX mixer angle. Defaults to 0.1.
            gamma_y (float): per Y-layer RY mixer angle. Defaults to 0.1.
            ring_phi (float): ring ZZ mixer angle per layer (data-independent). Defaults to 0.03.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.input_dim: int = 80
        self.L0: int = max(1, int(math.ceil(self.input_dim / max(1, self.n_qubits)))) if depth is None else max(1, int(depth))
        self.total_layers: int = 2 * self.L0
        self.epsilon: float = float(epsilon)
        self.rho_s: float = min(1.0, max(0.0, float(rho_s)))
        self.theta_max: float = float(theta_max)
        self.c_ent: float = float(c_ent)
        self.gamma_z: float = float(gamma_z)
        self.gamma_y: float = float(gamma_y)
        self.ring_phi: float = float(ring_phi)

        # Precompute deterministic dense frames for Z and Y families
        self._denseZ: np.ndarray = self._dense_frame_qr(n_rows=self.n_qubits, dim=self.input_dim, salt=1)
        self._denseY: np.ndarray = self._dense_frame_qr(n_rows=self.n_qubits, dim=self.input_dim, salt=7)

        # Build per-family per-layer row sets
        self.Z_rows: List[np.ndarray] = []  # length L0, each (n_qubits, 80)
        self.Y_rows: List[np.ndarray] = []  # length L0, each (n_qubits, 80)
        self.alphaZ: List[float] = []
        self.alphaY: List[float] = []

        n_sparse = int(math.floor(self.rho_s * self.n_qubits))
        n_denseZ = max(0, self.n_qubits - n_sparse)

        # Build all Z-layers rows (hybrid) and Y-layers rows (dense)
        for l in range(self.L0):
            # Z-layer rows
            Z_mat = np.zeros((self.n_qubits, self.input_dim), dtype=float)
            # sparse rows first
            for r in range(n_sparse):
                # multiscale k in {80, 40, 20, 10}
                ks = [80, 40, 20, 10]
                k = ks[(r + 2 * l) % len(ks)]
                start = (17 * l + 23 * r) % self.input_dim
                Z_mat[r, :] = self._sparse_row(dim=self.input_dim, k=k, start=start)
            # dense rows from denseZ with cyclic shift per layer
            for j in range(n_denseZ):
                src = (j + l) % self.n_qubits
                Z_mat[n_sparse + j, :] = self._denseZ[src, :]
            self.Z_rows.append(Z_mat)

            # Y-layer rows: purely dense, cyclic shift to decorrelate across layers
            Y_mat = np.zeros((self.n_qubits, self.input_dim), dtype=float)
            for j in range(self.n_qubits):
                src = (j + 3 * l) % self.n_qubits
                Y_mat[j, :] = self._denseY[src, :]
            self.Y_rows.append(Y_mat)

        # Compute per-layer hard caps via L1 and apply soft preservation + small-angle scaling
        tilde_alpha_Z = []
        tilde_alpha_Y = []
        for l in range(self.L0):
            Mz = float(np.max(np.sum(np.abs(self.Z_rows[l]), axis=1))) if self.n_qubits > 0 else 1.0
            My = float(np.max(np.sum(np.abs(self.Y_rows[l]), axis=1))) if self.n_qubits > 0 else 1.0
            tilde_alpha_Z.append(1.0 / (2.0 * max(1e-9, Mz)))
            tilde_alpha_Y.append(1.0 / (2.0 * max(1e-9, My)))
        tilde_alpha_Z = np.array(tilde_alpha_Z, dtype=float)
        tilde_alpha_Y = np.array(tilde_alpha_Y, dtype=float)

        def soft_norm(tilde: np.ndarray, eps: float) -> np.ndarray:
            mu = float(np.mean(tilde))
            sd = float(np.std(tilde))
            if sd < 1e-12:
                return tilde.copy()
            return (1.0 - eps) * tilde + eps * mu * (tilde / sd)

        hat_Z = soft_norm(tilde_alpha_Z, self.epsilon)
        hat_Y = soft_norm(tilde_alpha_Y, self.epsilon)
        # Scale to enforce theta_max using worst-case bound: max_angle <= pi * alpha * L1_max -> alpha <= 2*theta_max/pi / 2? Derivation -> s = 2*theta_max/pi
        s_factor = 2.0 * self.theta_max / math.pi
        self.alphaZ = [float(s_factor * a) for a in hat_Z]
        self.alphaY = [float(s_factor * a) for a in hat_Y]

        # Build ZZ edges, per-edge feature weights and per-layer beta
        self.layer_edges: List[List[Tuple[int, int]]] = []  # length total_layers
        self.layer_h_e: List[List[np.ndarray]] = []  # per layer list of (80,) arrays
        self.beta: List[float] = []  # per layer

        for L in range(self.total_layers):
            # perfect matching alternating with offset
            edges = self._perfect_matching(self.n_qubits, offset=(L % 2))
            self.layer_edges.append(edges)
            # feature partitioning across edges
            h_list: List[np.ndarray] = []
            if len(edges) == 0:
                self.layer_h_e.append(h_list)
                self.beta.append(0.0)
                continue
            k_list = self._partition_supports(m_edges=len(edges), dim=self.input_dim)
            # deterministic offset by layer and edge id
            cursor = 0
            for e_idx, k_e in enumerate(k_list):
                start = (13 * L + 7 * e_idx + cursor) % self.input_dim
                h_list.append(self._sparse_row(dim=self.input_dim, k=k_e, start=start))
                cursor += k_e
            self.layer_h_e.append(h_list)
            k_max = max(1, max(k_list))
            beta_tilde = self.theta_max / (math.pi * math.sqrt(k_max))
            beta_L = beta_tilde / math.sqrt(1.0 + self.c_ent * self.n_qubits * self.L0)
            self.beta.append(float(beta_L))

        # Dithering phases per layer (data-independent ZZ ring mixer)
        self.phi_dither: List[float] = self._low_discrepancy_phases(self.total_layers)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            raise ValueError("Input x must not be None.")
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Expected x shape ({self.input_dim},), got {x.shape}.")
        x_c = x - 0.5

        # Front Hadamards
        for w in range(self.n_qubits):
            qml.H(wires=w)

        two_pi = 2.0 * math.pi

        for L in range(self.total_layers):
            is_Z = (L % 2 == 0)
            l_idx = L // 2  # macrocycle index

            # Mixers (small, data-independent) applied at start of layer
            if is_Z:
                for w in range(self.n_qubits):
                    qml.RX(phi=self.gamma_z, wires=w)
            else:
                for w in range(self.n_qubits):
                    qml.RY(phi=self.gamma_y, wires=w)

            # Single-qubit data encoders
            if is_Z:
                A = self.Z_rows[l_idx]
                alpha = self.alphaZ[l_idx]
                angles = two_pi * alpha * (A @ x_c)
                # small-angle safety clip
                angles = np.clip(angles, -self.theta_max, self.theta_max)
                for j in range(self.n_qubits):
                    qml.RZ(phi=float(angles[j]), wires=j)
            else:
                B = self.Y_rows[l_idx]
                alpha = self.alphaY[l_idx]
                angles = two_pi * alpha * (B @ x_c)
                angles = np.clip(angles, -self.theta_max, self.theta_max)
                for j in range(self.n_qubits):
                    qml.RY(phi=float(angles[j]), wires=j)

            # Data-driven ZZ chords
            edges = self.layer_edges[L]
            if len(edges) > 0:
                beta_L = self.beta[L]
                for e_idx, (u, v) in enumerate(edges):
                    h_e = self.layer_h_e[L][e_idx]
                    y_e = float(np.dot(h_e, x_c))
                    # target unitary exp(-i * 2*pi*beta*y_e Z⊗Z) -> IsingZZ(phi=4*pi*beta*y_e)
                    phi = 4.0 * math.pi * beta_L * y_e
                    # clip to preserve small-angle behavior
                    phi = float(np.clip(phi, -2.0 * self.theta_max, 2.0 * self.theta_max))
                    qml.IsingZZ(phi=phi, wires=[u, v])

            # Ring ZZ mixer with deterministic dithering
            if self.n_qubits >= 2 and self.ring_phi != 0.0:
                phi_ring = float(self.ring_phi + self.phi_dither[L])
                for w in range(self.n_qubits):
                    u = w
                    v = (w + 1) % self.n_qubits
                    if u < v:
                        qml.IsingZZ(phi=phi_ring, wires=[u, v])

        # Back Hadamards
        for w in range(self.n_qubits):
            qml.H(wires=w)

    # ----------------- Deterministic helpers -----------------
    @staticmethod
    def _dense_frame_qr(n_rows: int, dim: int, salt: int = 1) -> np.ndarray:
        """Deterministic dense frame with orthonormal rows via QR of G^T.
        G[i,j] = sin((i+1)*(j+1)*c1) + cos((i+1)+(j+1)*c2), constants depend on salt.
        Returns array of shape (n_rows, dim) with approximately orthonormal rows.
        """
        if n_rows <= 0:
            return np.zeros((0, dim), dtype=float)
        c1 = (math.sqrt(2.0) + salt) / (dim + 1.0)
        c2 = (math.sqrt(3.0) + 2 * salt) / (n_rows + 3.0)
        i = np.arange(n_rows, dtype=float).reshape(n_rows, 1)
        j = np.arange(dim, dtype=float).reshape(1, dim)
        G = np.sin((i + 1.0) * (j + 1.0) * c1) + np.cos((i + 1.0) + (j + 1.0) * c2)
        # QR on G^T to get orthonormal columns -> rows of Q^T are orthonormal
        Q, _ = np.linalg.qr(G.T)  # Q: (dim, n_rows)
        F = Q.T  # (n_rows, dim)
        # Final row normalization (safety)
        row_norms = np.linalg.norm(F, axis=1, keepdims=True) + 1e-12
        F = F / row_norms
        return F

    @staticmethod
    def _sparse_row(dim: int, k: int, start: int) -> np.ndarray:
        """Create a ±1/sqrt(k) sparse row with contiguous support of size k starting at 'start' (cyclic)."""
        k = int(max(1, min(dim, k)))
        v = np.zeros((dim,), dtype=float)
        scale = 1.0 / math.sqrt(k)
        for t in range(k):
            idx = (start + t) % dim
            sgn = 1.0 if (t % 2 == 0) else -1.0
            v[idx] = sgn * scale
        return v

    @staticmethod
    def _perfect_matching(n: int, offset: int = 0) -> List[Tuple[int, int]]:
        """Return a deterministic perfect matching (list of pairs) on n wires.
        offset toggles between pairings (0,1),(2,3),... and (1,2),(3,4),... where possible.
        """
        if n < 2:
            return []
        pairs: List[Tuple[int, int]] = []
        start = offset % 2
        i = start
        while i + 1 < n:
            pairs.append((i, i + 1))
            i += 2
        return pairs

    @staticmethod
    def _partition_supports(m_edges: int, dim: int) -> List[int]:
        """Partition 'dim' features into m_edges contiguous blocks as evenly as possible."""
        base = dim // max(1, m_edges)
        rem = dim - base * m_edges
        k_list = [base + (1 if e < rem else 0) for e in range(m_edges)]
        # ensure each k >= 1
        k_list = [max(1, k) for k in k_list]
        return k_list

    @staticmethod
    def _low_discrepancy_phases(L: int) -> List[float]:
        """Deterministic small dithering phases (bounded) per layer."""
        if L <= 0:
            return []
        seeds = [math.pi * (math.sqrt(2.0) - 1.0), math.pi * (math.sqrt(3.0) - 1.0) / 2.0, 2.0 * math.pi / (1.0 + math.sqrt(5.0))]
        out = []
        for i in range(L):
            base = seeds[i % len(seeds)]
            # wrap into small magnitude [-0.05, 0.05]
            val = ((base % (2.0 * math.pi)) / (2.0 * math.pi)) - 0.5
            out.append(float(0.1 * val))
        return out
