import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple
import math


class DAXCEGraphEchoV3FeatureMap(BaseFeatureMap):
    """DAX-CE-GraphEcho v3 feature map (DCT-based, multi-scale, parity echo, light-cone limited).

    Args:
        BaseFeatureMap (_type_): base feature map class

    Example:
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters with calibrated defaults
        self.n_qubits: int = n_qubits
        self.depth: int = 6  # number of layers L
        # encoding strength coefficients (kept non-trainable)
        self.alpha_y: float = 0.55 * np.pi  # base RY upload
        self.beta_D: float = 0.60 * np.pi   # forward-difference channel
        self.beta_L: float = 0.55 * np.pi   # Laplacian channel
        self.beta_G: float = 0.65 * np.pi   # smoothed-gradient channel
        self.gamma: float = 0.45 * np.pi    # extra upload channel (RX)
        self.beta_parity: float = 0.55 * np.pi  # parity echo strength
        self.clip_val: float = 0.9 * np.pi  # global angle clipping
        self.scales: Tuple[int, ...] = (1, 2, 4)  # multi-scale set
        self.R: int = 1  # entanglement radius (nearest-neighbor under permutation)
        self.enable_e2: bool = True  # sparse extra entanglers on even layers
        # deterministic permutation base (coprime shift generator)
        self.r0: int = self._smallest_coprime_at_least(2, self.n_qubits)
        # internal cache for DCT matrices keyed by dimension
        self._dct_cache = {}

    # -------------------- helpers --------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    def _smallest_coprime_at_least(self, start: int, mod: int) -> int:
        g = max(1, int(start))
        while self._gcd(g, mod) != 1:
            g += 1
        return g

    def _dct2_matrix(self, d: int) -> np.ndarray:
        """Create an orthonormal DCT-II basis matrix of shape (d, d)."""
        if d in self._dct_cache:
            return self._dct_cache[d]
        n = np.arange(d, dtype=float)
        k = np.arange(d, dtype=float)[:, None]
        # orthonormal normalization: k=0 -> sqrt(1/d), k>0 -> sqrt(2/d)
        C = np.cos((np.pi / d) * (n + 0.5) * k)
        alpha = np.sqrt(2.0 / d) * np.ones((d, 1), dtype=float)
        alpha[0, 0] = np.sqrt(1.0 / d)
        B = alpha * C
        self._dct_cache[d] = B
        return B

    def _ml(self, l: int) -> float:
        return float(min(1.0 + 0.12 * l, 1.75))

    def _clip(self, angles: np.ndarray) -> np.ndarray:
        c = float(self.clip_val)
        return np.clip(angles, -c, c)

    def _clip_scalar(self, a: float) -> float:
        c = float(self.clip_val)
        return float(max(-c, min(c, a)))

    def _permute_indices(self, l: int, n: int) -> List[int]:
        r_l = (l * self.r0) % n
        perm = [((i + r_l) % n) for i in range(n)]
        if l % 2 == 1:
            perm = [n - 1 - idx for idx in perm]
        return perm

    def _find_stride(self, base: int, d: int) -> int:
        stride = int(max(1, base))
        while self._gcd(stride, d) != 1:
            stride += 1
        return stride

    def _row_indices(self, n: int, d: int, l: int, s: int, tau: str) -> np.ndarray:
        """Deterministic index selection: f = (offset + g*q) mod d."""
        tau_map = {"W": 3, "We": 5, "D": 7, "L": 11, "G": 13}
        tcode = tau_map.get(tau, 17)
        base_g = 1 + 3 * l + 2 * s + tcode
        g = self._find_stride(base_g, d)
        offset = (7 * l + 13 * s + 19 * tcode) % d
        q = np.arange(n, dtype=int)
        return (offset + g * q) % d

    def _op_weight(self, indices: np.ndarray, d: int, s: int, tau: str) -> np.ndarray:
        k = indices.astype(float)
        if tau == "D":
            w = s * np.sin(np.pi * k / d)
        elif tau == "G":
            g = s * np.sin(np.pi * k / d)
            w = g / (1.0 + g * g)
        elif tau == "L":
            w = s * (2.0 * np.sin(0.5 * np.pi * k / d)) ** 2
        else:
            w = np.ones_like(k)
        # mild cap to avoid extreme amplification before clipping
        return np.clip(w, 0.0, 2.5)

    def _pre_twirl_all(self, tau: str) -> None:
        for w in range(self.n_qubits):
            if tau == "D":
                qml.Hadamard(wires=w)
            elif tau == "L":
                qml.RX(phi=float(0.5 * np.pi), wires=w)
            elif tau == "G":
                qml.RY(phi=float(0.5 * np.pi), wires=w)

    def _post_twirl_all(self, tau: str) -> None:
        for w in range(self.n_qubits):
            if tau == "D":
                qml.Hadamard(wires=w)
            elif tau == "L":
                qml.RX(phi=float(-0.5 * np.pi), wires=w)
            elif tau == "G":
                qml.RY(phi=float(-0.5 * np.pi), wires=w)

    def _build_parity_blocks(self, perm: List[int]) -> List[List[int]]:
        sizes = [3, 4, 5]
        blocks: List[List[int]] = []
        i = 0
        s_idx = 0
        n = len(perm)
        while i + sizes[s_idx] <= n:
            k = sizes[s_idx]
            block = perm[i : i + k]
            blocks.append(block)
            i += k
            s_idx = (s_idx + 1) % len(sizes)
        return blocks

    def _parity_row_index(self, d: int, l: int, b_idx: int) -> int:
        base_g = 17 + 5 * l
        g = self._find_stride(base_g, d)
        offset = (23 * l + 29) % d
        return int((offset + g * b_idx) % d)

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # dimensions
        d = int(x.shape[0])
        n = int(self.n_qubits)
        # DCT-II orthonormal basis on R^d
        B = self._dct2_matrix(d)

        for l in range(self.depth):
            m_l = self._ml(l)

            # W (for RY) and W_e (for RX) deterministic selection
            idx_W = self._row_indices(n=n, d=d, l=l, s=1, tau="W")
            idx_We = self._row_indices(n=n, d=d, l=l, s=1, tau="We")

            vW = B[idx_W] @ x  # shape (n,)
            vWe = B[idx_We] @ x

            theta_y = self._clip(self.alpha_y * m_l * vW)
            theta_e = self._clip(self.gamma * m_l * vWe)

            # Base uploads: RY then RX
            for q in range(n):
                qml.RY(phi=float(theta_y[q]), wires=q)
            for q in range(n):
                qml.RX(phi=float(theta_e[q]), wires=q)

            # Multi-operator uploads with basis twirls and RZ
            for tau, beta in (("D", self.beta_D), ("L", self.beta_L), ("G", self.beta_G)):
                for scale in self.scales:
                    idx_A = self._row_indices(n=n, d=d, l=l, s=scale, tau=tau)
                    proj = B[idx_A] @ x  # (n,)
                    weights = self._op_weight(indices=idx_A, d=d, s=scale, tau=tau)
                    theta = self._clip(beta * m_l * weights * proj)

                    # B_s^† RZ(theta) B_s via fixed single-qubit Clifford twirls
                    self._pre_twirl_all(tau)
                    for q in range(n):
                        a = float(theta[q])
                        if a != 0.0:
                            qml.RZ(phi=a, wires=q)
                    self._post_twirl_all(tau)

            # Local entanglers (CZ) under permutation P_l with R=1 (nearest neighbors)
            perm = self._permute_indices(l=l, n=n)
            for i in range(n - 1):
                qml.CZ(wires=[int(perm[i]), int(perm[i + 1])])

            # Parity echo blocks (disjoint, sizes in {3,4,5})
            blocks = self._build_parity_blocks(perm)
            for b_idx, block in enumerate(blocks):
                root = int(block[0])
                # collect parity into root
                for ctrl in block[1:]:
                    qml.CNOT(wires=[int(ctrl), root])
                # deterministic parity phase using a DCT row
                row_idx = self._parity_row_index(d=d, l=l, b_idx=b_idx)
                val = float(B[row_idx] @ x)
                angle = self._clip_scalar(self.beta_parity * m_l * val)
                qml.RZ(phi=angle, wires=root)
                # uncompute parity
                for ctrl in reversed(block[1:]):
                    qml.CNOT(wires=[int(ctrl), root])

            # Extra sparse entanglers E2 on even layers only (disjoint nearest neighbors)
            if self.enable_e2 and (l % 2 == 0):
                for j in range(0, n - 1, 2):
                    qml.CZ(wires=[int(perm[j]), int(perm[j + 1])])
