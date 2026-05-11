import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, sqrt, pi, e


class CSCRAMOGPSxIXZFeatureMap(BaseFeatureMap):
    """CSCRAM OGP‑Sx‑IXZ: Ising‑XX/ZZ Entangler with Fixed Orthogonal Parity Lift

    Implements a depth-B block feature map with:
    - Local RY and fused RZ uploads (exact compile-time RZ folding)
    - Two RZZ entangler layers (even bonds as RZZ, odd bonds as (H⊗H) RZZ (H⊗H) i.e., semantic RXX)
    - Orthonormal DCT-II preprocessing for a parity-like channel

    The construction is independent of qubit count and defaults target a 10-qubit setting.
    """

    def __init__(
        self,
        n_qubits: int,
        n_blocks: int | None = None,
        alpha_y: float = pi,
        alpha_z: float = pi / sqrt(2.0),
        alpha_p: float = pi / ((1.0 + sqrt(5.0)) / 2.0),
        gamma_even: float = pi / sqrt(8.0),
        gamma_odd: float = pi / e,
        use_ring: bool = True,
        use_dct: bool = True,
    ) -> None:
        """Initialize the CSCRAM OGP‑Sx‑IXZ feature map.

        Args:
            n_qubits (int): number of qubits
            n_blocks (int | None): number of blocks (depth). If None, set to ceil(F/(2Q)).
            alpha_y (float): scaling for RY upload
            alpha_z (float): scaling for local RZ upload
            alpha_p (float): scaling for parity/DCT RZ upload (fused with local RZ)
            gamma_even (float): even-bond RZZ strength
            gamma_odd (float): odd-bond RXX strength implemented via H-conjugated RZZ
            use_ring (bool): whether to use ring closure for odd-bond layer
            use_dct (bool): whether to apply orthonormal DCT-II to x before parity upload
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # input feature dimension after PCA
        self.F: int = 80

        # depth selection per design B = ceil(F/(2Q)) if not provided
        self.n_blocks: int = int(n_blocks) if n_blocks is not None else int(ceil(self.F / (2 * max(1, n_qubits))))

        # upload and entangler strengths (double precision constants)
        self.alpha_y: float = float(alpha_y)
        self.alpha_z: float = float(alpha_z)
        self.alpha_p: float = float(alpha_p)
        self.gamma_even: float = float(gamma_even)
        self.gamma_odd: float = float(gamma_odd)

        # topology and preprocessing flags
        self.use_ring: bool = bool(use_ring)
        self.use_dct: bool = bool(use_dct)

    def _dct_ii_ortho(self, x: np.ndarray) -> np.ndarray:
        """Compute 1D DCT-II with orthonormal ("ortho") normalization.

        This is a direct O(F^2) implementation; F=80 so it is efficient enough.
        """
        N = x.shape[0]
        n = np.arange(N, dtype=np.float64)
        k = np.arange(N, dtype=np.float64)[:, None]
        # Cosine matrix for DCT-II
        cos_mat = np.cos((np.pi / N) * (n + 0.5)[None, :] * k)
        alpha = np.sqrt(2.0 / N) * np.ones(N, dtype=np.float64)
        alpha[0] = np.sqrt(1.0 / N)
        y = (alpha[:, None] * cos_mat) @ x.astype(np.float64)
        return y

    def _sign_y(self, b: int, q: int) -> int:
        # fixed deterministic sign schedule
        return 1 if ((b + q) % 2 == 0) else -1

    def _sign_z(self, b: int, q: int) -> int:
        return 1 if ((b + 2 * q) % 2 == 0) else -1

    def _sign_p(self, b: int, q: int) -> int:
        return 1 if ((b + 3 * q) % 2 == 0) else -1

    def _even_pairs(self, Q: int) -> list[tuple[int, int]]:
        # Pairs: (0,1), (2,3), ... without wrap
        return [(i, i + 1) for i in range(0, Q - 1, 2)]

    def _odd_pairs(self, Q: int, ring: bool) -> list[tuple[int, int]]:
        # Pairs: (1,2), (3,4), ... and optionally wrap (Q-1,0)
        pairs = [(i, i + 1) for i in range(1, Q - 1, 2)]
        if ring and Q > 1:
            pairs.append((Q - 1, 0))
        return pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Validate and preprocess input
        assert x is not None, "Input x must be provided"
        x = np.asarray(x, dtype=np.float64).reshape(self.F)
        y = self._dct_ii_ortho(x) if self.use_dct else x

        Q = self.n_qubits
        wires = list(range(Q))

        # Apply B blocks
        for b in range(self.n_blocks):
            # 1) Local uploads: RY then fused RZ (local + parity), exact folding of Z phases
            # index schedules covering the 80-dim vector deterministically
            base = 2 * b * Q
            for q in range(Q):
                idx_ry = (base + q) % self.F
                idx_rz = (base + Q + q) % self.F
                idx_par = (b * Q + q) % self.F

                s_y = self._sign_y(b, q)
                s_z = self._sign_z(b, q)
                s_p = self._sign_p(b, q)

                theta_y = self.alpha_y * s_y * x[idx_ry]
                theta_z_local = self.alpha_z * s_z * x[idx_rz]
                theta_z_par = self.alpha_p * s_p * y[idx_par]

                # Apply RY then a single fused RZ
                qml.RY(phi=theta_y, wires=wires[q])
                qml.RZ(phi=(theta_z_local + theta_z_par), wires=wires[q])

            # 2) Two-qubit Ising entangler layers, uniform non-Clifford type RZZ
            # even bonds: direct RZZ
            for i, j in self._even_pairs(Q):
                qml.IsingZZ(phi=self.gamma_even, wires=[wires[i], wires[j]])
            # odd bonds: semantic RXX via H-conjugated RZZ to keep only RZZ as two-qubit non-Clifford
            for i, j in self._odd_pairs(Q, self.use_ring):
                qml.Hadamard(wires=wires[i])
                qml.Hadamard(wires=wires[j])
                qml.IsingZZ(phi=self.gamma_odd, wires=[wires[i], wires[j]])
                qml.Hadamard(wires=wires[i])
                qml.Hadamard(wires=wires[j])
