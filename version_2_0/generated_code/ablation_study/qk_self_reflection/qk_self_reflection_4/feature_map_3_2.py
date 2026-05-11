import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class CWHIPDCSX3AFeatureMap(BaseFeatureMap):
    """C-WHIP-DCSX-3A feature map.

    Pre-RX(pi/2) + RZ + RY + RX with mixed orthonormal bases per axis (Z: DCT-II,
    Y: DST-II, X: DCT-III) and deterministic balanced chirp signs. Q-agnostic
    abstract definition (80 positions) packaged at runtime over Q wires with
    ring ZZ entanglers and rotating sparse skip ZZ links.

    Args:
        n_qubits (int): number of qubits (Q >= 1). Recommended evaluation Q=10.
        scale (float, optional): base encoding strength c (angles are 2π*c*<p,x>). Defaults to 0.08.
        ring_angle (float, optional): ZZ ring angle per layer. Defaults to np.pi/4.
        skip_angle (float, optional): ZZ skip-link angle. Defaults to np.pi/8.
        use_skip (bool, optional): enable rotating sparse skip links. Defaults to True.
        data_mean (Optional[np.ndarray], optional): training-set mean μ (shape (80,)). Defaults to zeros.
        data_std (Optional[np.ndarray], optional): training-set std s (shape (80,)). Defaults to ones.
        global_scale (Optional[float], optional): dataset-wide γ so max ||x_std||_2 ≤ 1. Defaults to 1.0.
    """

    def __init__(
        self,
        n_qubits: int,
        scale: float = 0.08,
        ring_angle: float = np.pi / 4,
        skip_angle: float = np.pi / 8,
        use_skip: bool = True,
        data_mean: Optional[np.ndarray] = None,
        data_std: Optional[np.ndarray] = None,
        global_scale: Optional[float] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.N: int = 80

        # encoding scales (axis ratios per design)
        c = float(scale)
        self.c_z: float = c
        self.c_y: float = c / np.sqrt(2.0)
        self.c_x: float = c / 2.0

        # entanglement configuration
        self.ring_angle: float = float(ring_angle)
        self.skip_angle: float = float(skip_angle)
        self.use_skip: bool = bool(use_skip)

        # dataset-level linear preprocessing parameters
        if data_mean is None:
            self.data_mean = np.zeros(self.N, dtype=float)
        else:
            self.data_mean = np.asarray(data_mean, dtype=float).reshape(self.N)
        if data_std is None:
            self.data_std = np.ones(self.N, dtype=float)
        else:
            std = np.asarray(data_std, dtype=float).reshape(self.N)
            # avoid division by zero; if any std==0, set to 1 (no scaling)
            std = np.where(std == 0.0, 1.0, std)
            self.data_std = std
        self.global_scale: float = 1.0 if global_scale is None else float(global_scale)

        # deterministic schedule constants (fixed)
        self._s_z: int = 0
        self._s_y: int = 37
        self._s_x: int = 53
        self._b_len: int = 10
        self._T_blocks: List[int] = [40, 20, 16, 10, 8, 5, 4, 2]

        # precompute orthonormal bases and abstract normalized projection rows
        self._Pz, self._Py, self._Px = self._precompute_projections(self.N)

    # ------------------------------- helpers ---------------------------------
    def _dct2_orthonormal(self, N: int) -> np.ndarray:
        """Orthonormal DCT-II matrix (N x N)."""
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        C = np.cos(np.pi / N * (n + 0.5) * k)
        C *= np.sqrt(2.0 / N)
        C[0, :] *= 1.0 / np.sqrt(2.0)
        return C

    def _dst2_orthonormal(self, N: int) -> np.ndarray:
        """Orthonormal DST-II matrix (N x N)."""
        n = np.arange(N, dtype=float)
        k = (np.arange(N, dtype=float) + 1.0)[:, None]
        S = np.sin(np.pi / N * (n + 0.5) * k)
        S *= np.sqrt(2.0 / N)
        return S

    def _dct3_orthonormal(self, N: int) -> np.ndarray:
        """Orthonormal DCT-III matrix (N x N). For orthonormal conventions, DCT-III = DCT-II^T."""
        return self._dct2_orthonormal(N).T

    def _chirp_vector(self, pos: int, N: int) -> np.ndarray:
        """Balanced ±1 sign pattern with deterministic block size and circular shift.
        pos is 0-indexed in [0, N-1]."""
        b_index = pos // self._b_len
        t = self._T_blocks[b_index % len(self._T_blocks)]
        sigma = (b_index * 29) % N
        period = 2 * t

        s = np.empty(N, dtype=float)
        for j in range(N):
            idx = (j + sigma) % period
            s[j] = 1.0 if idx < t else -1.0

        # enforce exact 50/50 balance
        ssum = int(np.sum(s))
        if ssum != 0:
            need = abs(ssum) // 2
            target = 1.0 if ssum > 0 else -1.0
            flipped = 0
            for j in range(N):
                if s[j] == target:
                    s[j] = -s[j]
                    flipped += 1
                    if flipped == need:
                        break
        return s

    def _precompute_projections(self, N: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute normalized projection rows Pz, Py, Px for positions pos=0..N-1."""
        Bz = self._dct2_orthonormal(N)
        By = self._dst2_orthonormal(N)
        Bx = self._dct3_orthonormal(N)

        Pz = np.empty((N, N), dtype=float)
        Py = np.empty((N, N), dtype=float)
        Px = np.empty((N, N), dtype=float)

        for pos in range(N):
            s = self._chirp_vector(pos=pos, N=N)
            rz = (pos + self._s_z) % N
            ry = (pos + self._s_y) % N
            rx = (pos + self._s_x) % N
            # chirp is a diagonal on columns -> elementwise multiply the row by s
            row_z = Bz[rz, :] * s
            row_y = By[ry, :] * s
            row_x = Bx[rx, :] * s
            # row normalization (should already be ~1, but keep explicit and deterministic)
            nz = float(np.linalg.norm(row_z))
            ny = float(np.linalg.norm(row_y))
            nx = float(np.linalg.norm(row_x))
            Pz[pos, :] = row_z / (nz if nz != 0.0 else 1.0)
            Py[pos, :] = row_y / (ny if ny != 0.0 else 1.0)
            Px[pos, :] = row_x / (nx if nx != 0.0 else 1.0)
        return Pz, Py, Px

    def _standardize_and_bound(self, x: np.ndarray) -> np.ndarray:
        """Apply fixed linear preprocessing: standardize by (x-mean)/std then global scale γ."""
        x = (x - self.data_mean) / self.data_std
        return self.global_scale * x

    # ----------------------------- main circuit ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input is a single sample of PCA-compressed MNIST data with shape (80,).

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # input sanitation
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self.N, "Input feature dimension must be 80."

        # fixed linear preprocessing and bounding
        x_tilde = self._standardize_and_bound(x)

        # linear angles from abstract projections
        theta_z_all = 2.0 * np.pi * self.c_z * (self._Pz @ x_tilde)
        theta_y_all = 2.0 * np.pi * self.c_y * (self._Py @ x_tilde)
        theta_x_all = 2.0 * np.pi * self.c_x * (self._Px @ x_tilde)

        Q = self.n_qubits
        Npos = self.N
        L = int(np.ceil(Npos / Q)) if Q > 0 else 0

        for layer in range(L):
            # Pre-RX(pi/2) on all qubits
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)

            # Axis encodings per qubit: RZ -> RY -> RX
            for q in range(Q):
                pos = layer * Q + q
                if pos < Npos:
                    phi_z = float(theta_z_all[pos])
                    phi_y = float(theta_y_all[pos])
                    phi_x = float(theta_x_all[pos])
                else:
                    phi_z = 0.0
                    phi_y = 0.0
                    phi_x = 0.0
                qml.RZ(phi=phi_z, wires=q)
                qml.RY(phi=phi_y, wires=q)
                qml.RX(phi=phi_x, wires=q)

            # Ring ZZ entanglers
            if Q > 1:
                for q in range(Q):
                    qml.IsingZZ(phi=self.ring_angle, wires=[q, (q + 1) % Q])

                # Rotating sparse skip links (pair q with q+floor(Q/2))
                if self.use_skip and Q > 2:
                    shift = Q // 2
                    mode = layer % 3
                    selected = []
                    if mode == 0:
                        selected = [q for q in range(Q) if (q % 2 == 0)]
                    elif mode == 1:
                        selected = [q for q in range(Q) if (q % 2 == 1)]
                    else:  # mode == 2
                        selected = [q for q in range(Q) if (q % 4 == 0)]

                    seen = set()
                    for qa in selected:
                        qb = (qa + shift) % Q
                        if qa == qb:
                            continue
                        a, b = (qa, qb) if qa < qb else (qb, qa)
                        if (a, b) in seen:
                            continue
                        seen.add((a, b))
                        qml.IsingZZ(phi=self.skip_angle, wires=[a, b])
        # no measurements here