import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Sequence, List, Tuple


class ODREM3FeatureMap(BaseFeatureMap):
    """ODREM-3 feature map: Compliant ODREM with Fixed-Preprocessing Protocol.

    - Classical preprocessing (affine, fixed): center/scale x_raw to x_pre, with optional
      user-provided training-set mean/std; default maps [0,1] -> [-1,1].
    - Linear quantum encoding: rotation angles are linear in x'.
    - Data re-upload: 3 rotations per qubit per layer; indices filled round-robin with
      priority re-uploads of the top-10 PCA components when surplus slots exist.
    - Entanglers: BPS / Sparse / All-to-all / Hybrid (auto-selected by n_qubits).

    Args:
        n_qubits (int): number of qubits.
        lambda_scale (float, optional): global linear scaling (lambda) used for angles.
            Default 0.5 (safe anti-aliasing default).
        entangler (str, optional): entangler family, one of {"auto","bps","sparse","hybrid","all_to_all"}.
            Default "auto" follows ODREM-3 decision rules.
        block_size (int, optional): block size for BPS entangler. Default 6.
        use_orthogonal (bool, optional): apply a fixed orthonormal mixing (Q) to inputs. Default True.
        seed_Q (int, optional): RNG seed used to build Q (via QR). Default 7.
        theta_cycle (Sequence[float], optional): per-layer ZZ entangler angle schedule (θ_ℓ) to cycle.
            If None, uses (π/16, π/8, π/32). Default None.
        mean_vector (np.ndarray | None, optional): if provided (shape (80,)), use (x - mean)/std
            with std_vector for preprocessing; otherwise use fixed centering/scaling.
        std_vector (np.ndarray | None, optional): per-feature std for preprocessing; zeros are
            replaced by 1.0 to avoid division by zero.
    """

    def __init__(
        self,
        n_qubits: int,
        lambda_scale: float = 0.5,
        entangler: str = "auto",
        block_size: int = 6,
        use_orthogonal: bool = True,
        seed_Q: int = 7,
        theta_cycle: Optional[Sequence[float]] = None,
        mean_vector: Optional[np.ndarray] = None,
        std_vector: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.lambda_scale: float = float(lambda_scale)
        self.block_size: int = int(block_size)
        self.use_orthogonal: bool = bool(use_orthogonal)
        self.seed_Q: int = int(seed_Q)
        self.entangler: str = str(entangler).lower()
        self.theta_cycle: Tuple[float, ...] = (
            tuple(theta_cycle) if theta_cycle is not None else (np.pi / 16.0, np.pi / 8.0, np.pi / 32.0)
        )

        # rotation-axis constants (fixed, non-trainable)
        self._c1: float = float(np.pi)              # for RZ
        self._c2: float = float(np.pi / 2.0)        # for RX
        self._c3: float = float(np.pi / np.sqrt(2)) # for RY

        # input dimensionality (post-PCA)
        self._d_in: int = 80

        # decide entangler family by regime
        if self.entangler == "auto":
            if self.n_qubits <= 16:
                self._entangler_family: str = "bps"
            elif self.n_qubits <= 24:
                self._entangler_family: str = "hybrid"
            else:
                self._entangler_family: str = "sparse"
        else:
            self._entangler_family = self.entangler

        # preprocessing parameters (affine, fixed). If not supplied, use map [0,1] -> [-1,1]
        self._mu: Optional[np.ndarray] = mean_vector.copy() if mean_vector is not None else None
        self._std: Optional[np.ndarray] = std_vector.copy() if std_vector is not None else None

        # build fixed orthonormal mixer Q if enabled
        self.Q: Optional[np.ndarray] = None
        if self.use_orthogonal:
            rng = np.random.default_rng(self.seed_Q)
            A = rng.normal(size=(self._d_in, self._d_in))
            Q, R = np.linalg.qr(A)
            # make Q unique/deterministic: enforce positive diagonal on R
            diag = np.diag(R)
            signs = np.sign(diag)
            signs[signs == 0] = 1.0
            self.Q = Q * signs

        # internal: L will be computed per call (depends on n_qubits)
        self._L: int = 1

    # ------------------------ helpers ------------------------
    def _preprocess(self, x: np.ndarray) -> np.ndarray:
        """Affine preprocessing (classical stage), then optional orthogonal mixing.

        The quantum encoding uses angles strictly linear in the returned vector.
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._d_in:
            raise ValueError(f"Expected x.shape == ({self._d_in},), got {x.shape}.")

        if self._mu is not None and self._std is not None:
            std = np.where(self._std == 0.0, 1.0, self._std)
            x_pre = (x - self._mu) / std
        else:
            # fixed protocol: map [0,1] -> [-1,1]
            x_pre = (x - 0.5) / 0.5

        if self.Q is not None:
            x_pre = self.Q @ x_pre
        return x_pre

    def _entangler_edges_bps(self) -> List[Tuple[int, int]]:
        n = self.n_qubits
        b = int(max(2, min(self.block_size, n)))
        edges: List[Tuple[int, int]] = []
        for start in range(0, n, b):
            block = list(range(start, min(start + b, n)))
            m = len(block)
            for i in range(m):
                for j in range(i + 1, m):
                    edges.append((block[i], block[j]))
        return edges

    def _entangler_edges_all_to_all(self) -> List[Tuple[int, int]]:
        n = self.n_qubits
        return [(i, j) for i in range(n) for j in range(i + 1, n)]

    def _entangler_edges_sparse(self, degree: Optional[int] = None) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n <= 1:
            return []
        if degree is None:
            degree = int(np.ceil(np.log2(max(2, n))))
        # build offsets so that per-node degree ~ d (undirected). Use ceil(d/2) forward offsets.
        m = int(np.ceil(degree / 2.0))
        # Prefer powers-of-two distances for good mixing; fallback to small integers if needed
        offsets: List[int] = []
        powv = 0
        while len(offsets) < m and (1 << powv) <= n // 2:
            candidate = 1 << powv
            if candidate not in offsets and candidate % n != 0:
                offsets.append(candidate)
            powv += 1
        k = 1
        while len(offsets) < m and k <= n // 2:
            if (k not in offsets) and (k % n != 0):
                offsets.append(k)
            k += 1
        edges = set()
        for off in offsets:
            for i in range(n):
                j = (i + off) % n
                u, v = (i, j) if i < j else (j, i)
                edges.add((u, v))
        return sorted(edges)

    def _apply_entangler(self, layer_index: int) -> None:
        theta = float(self.theta_cycle[layer_index % len(self.theta_cycle)])
        phi = 2.0 * theta  # qml.IsingZZ(phi) implements exp(-i phi/2 Z⊗Z)

        fam = self._entangler_family
        if fam == "hybrid":
            # BPS for layers 0..L-2, sparse for last layer L-1
            if layer_index == (self._L - 1):
                edges = self._entangler_edges_sparse()
            else:
                edges = self._entangler_edges_bps()
        elif fam == "bps":
            edges = self._entangler_edges_bps()
        elif fam == "sparse":
            edges = self._entangler_edges_sparse()
        elif fam in ("aa", "all_to_all", "all-to-all"):
            edges = self._entangler_edges_all_to_all()
        else:
            # fallback: BPS
            edges = self._entangler_edges_bps()

        for (i, j) in edges:
            qml.IsingZZ(phi=phi, wires=(i, j))

    # ------------------------ feature map ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of ODREM-3 feature map.
        The input data is a sample of MNIST-like image data (PCA to 80 dims, normalized to [0,1]).

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Classical preprocessing (affine, fixed) and optional orthogonal mixing
        x_lin = self._preprocess(x)  # quantum angles will be linear in x_lin

        # Compute number of layers: L = ceil(80 / (3n))
        n = self.n_qubits
        self._L = max(1, int(np.ceil(self._d_in / (3.0 * max(1, n)))))

        # Build index assignment for data re-upload with top-10 priority on surplus
        total_slots = self._L * n * 3
        idx = np.empty(total_slots, dtype=int)
        if total_slots <= self._d_in:
            idx[:] = np.arange(total_slots)
        else:
            idx[: self._d_in] = np.arange(self._d_in)
            extra = total_slots - self._d_in
            topk = min(10, self._d_in)
            repeats = int(np.ceil(extra / topk))
            extra_seq = np.tile(np.arange(topk), repeats)[:extra]
            idx[self._d_in :] = extra_seq

        # Fixed linear mapping to rotation angles
        lam = float(self.lambda_scale)
        c1, c2, c3 = float(self._c1), float(self._c2), float(self._c3)

        pos = 0
        # For each layer: data block D_l then entangler E_l
        for l in range(self._L):
            # data block: on each wire apply RZ, RX, RY with linear angles
            for q in range(n):
                a_z = c1 * lam * float(x_lin[idx[pos]]); pos += 1
                a_x = c2 * lam * float(x_lin[idx[pos]]); pos += 1
                a_y = c3 * lam * float(x_lin[idx[pos]]); pos += 1
                qml.RZ(phi=a_z, wires=q)
                qml.RX(phi=a_x, wires=q)
                qml.RY(phi=a_y, wires=q)

            # entangler according to schedule/family
            self._apply_entangler(layer_index=l)
