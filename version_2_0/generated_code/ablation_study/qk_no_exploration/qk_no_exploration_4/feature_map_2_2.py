import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple, Optional


class MOSPIIFeatureMap(BaseFeatureMap):
    """MOSP-II feature map (robust calibration stability, tiling & quantization guarantees).

    Deterministic, non-trainable, qubit-agnostic implementation. Uses a mix of dense
    orthogonal rows and structured sparse rows for per-layer RZ encodings, alternating RX/RY mixers,
    and fixed incommensurate ZZ entanglers. Operates on PCA-80 inputs.

    Args:
        n_qubits (int): number of qubits.
        L (Optional[int], optional): number of layers; if None, set to ceil(80/n_qubits). Defaults to None.
        m_dense_fraction (float, optional): fraction of wires per layer using dense rows. Defaults to 0.1.
        k_rz (int, optional): support size for sparse RZ rows (per row). Defaults to 8.
        entangler (str, optional): entanglement pattern ("ring" or "line"). Defaults to "ring".
        gamma_rx (float, optional): RX angle used on odd layers. Defaults to math.pi/3.
        gamma_ry (float, optional): RY angle used on even layers. Defaults to math.pi/2.
        phi_scale (float, optional): global scale for ZZ phases per layer. Defaults to 1.0.
    """

    def __init__(
        self,
        n_qubits: int,
        L: Optional[int] = None,
        m_dense_fraction: float = 0.1,
        k_rz: int = 8,
        entangler: str = "ring",
        gamma_rx: float = math.pi / 3.0,
        gamma_ry: float = math.pi / 2.0,
        phi_scale: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self._N_feat: int = 80
        self.L: int = int(math.ceil(self._N_feat / max(1, self.n_qubits))) if L is None else int(L)
        self.m_dense_fraction: float = float(m_dense_fraction)
        self.k_rz: int = max(2, int(k_rz))
        self.entangler: str = entangler
        self.gamma_rx: float = float(gamma_rx)
        self.gamma_ry: float = float(gamma_ry)
        self.phi_scale: float = float(phi_scale)

        # Orthonormal basis and deterministic column transforms (tiling families)
        self._O: np.ndarray = self._orthonormal_dct(self._N_feat)
        self._col_perms: List[np.ndarray] = self._build_permutations(self._N_feat)
        self._col_signs: List[np.ndarray] = self._build_sign_patterns(self._N_feat)
        self._T_max: int = min(len(self._col_perms), len(self._col_signs))

        # Precompute per-layer A_l (n_qubits x 80) and alpha caps (hard bound)
        self._A_layers: List[np.ndarray] = []
        self._alpha_caps: List[float] = []
        for l in range(self.L):
            A_l = self._build_A_layer(l)
            self._A_layers.append(A_l)
            # Hard cap: alpha <= 1/(2 * max_row_L1)
            M_l = float(np.max(np.sum(np.abs(A_l), axis=1)))
            self._alpha_caps.append(1.0 / (2.0 * max(M_l, 1e-12)))

        # Precompute entangler pairs and per-layer ZZ phases (algebraic irrationals)
        self._pairs: List[Tuple[int, int]] = self._build_pairs(self.n_qubits, pattern=self.entangler)
        self._phi_layers: List[float] = [self.phi_scale * p for p in self._phi_sequence(self.L)]

    # -------------------- Deterministic helpers --------------------
    @staticmethod
    def _orthonormal_dct(n: int) -> np.ndarray:
        M = np.zeros((n, n), dtype=float)
        j = np.arange(n, dtype=float)
        M[0, :] = math.sqrt(1.0 / n)
        for k in range(1, n):
            M[k, :] = math.sqrt(2.0 / n) * np.cos((math.pi * (j + 0.5) * k) / n)
        return M

    @staticmethod
    def _build_permutations(n: int) -> List[np.ndarray]:
        # LCG-style permutations with coprime multipliers
        perms: List[np.ndarray] = []
        for a, b in [(1, 0), (3, 5), (5, 7), (7, 11), (9, 13), (11, 17), (13, 19), (17, 23)]:
            if math.gcd(a, n) != 1:
                continue
            p = (a * np.arange(n) + b) % n
            perms.append(p.astype(int))
        if not perms or not np.all(perms[0] == np.arange(n)):
            perms.insert(0, np.arange(n))
        return perms[:8]

    @staticmethod
    def _build_sign_patterns(n: int) -> List[np.ndarray]:
        pats: List[np.ndarray] = []
        pats.append(np.ones(n, dtype=float))
        pats.append(np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(n)], dtype=float))
        half = np.ones(n, dtype=float)
        half[n // 2 :] *= -1.0
        pats.append(half)
        tri = np.ones(n, dtype=float)
        tri[::3] *= -1.0
        pats.append(tri)
        # Repeat to reach 8 variants deterministically
        while len(pats) < 8:
            pats.append(-pats[len(pats) - 4])
        return pats[:8]

    @staticmethod
    def _build_pairs(n: int, pattern: str = "ring") -> List[Tuple[int, int]]:
        if n <= 1:
            return []
        if pattern == "line":
            return [(i, i + 1) for i in range(n - 1)]
        # default ring
        return [(i, (i + 1) % n) for i in range(n)]

    @staticmethod
    def _phi_sequence(L: int) -> List[float]:
        # Algebraic irrational multiples of pi, deterministic and aperiodic
        seq: List[float] = []
        s2 = math.sqrt(2.0)
        s3 = math.sqrt(3.0)
        s5 = (1.0 + math.sqrt(5.0)) / 2.0
        for l in range(L):
            base = ((l + 1) * s2 + (l + 2) * s3) / (3.0 + s5)
            frac = base - math.floor(base)
            seq.append(math.pi * frac)
        return seq

    def _build_A_layer(self, l: int) -> np.ndarray:
        n = self.n_qubits
        N = self._N_feat
        A = np.zeros((n, N), dtype=float)
        # Number of dense rows per layer (at least 1, also >= n/8 for safety)
        m_dense = max(1, min(n, int(max(math.floor(self.m_dense_fraction * n), math.floor(n / 8)))) )
        # Column transform family for this layer (vary with layer)
        t_layer = l % self._T_max
        perm = self._col_perms[t_layer]
        sign = self._col_signs[t_layer]

        # Dense rows: orthonormal rows from DCT with column transforms
        start_pos = (l * n) % N
        for idx in range(m_dense):
            pos = (start_pos + idx) % N
            row = self._O[pos, :].copy()
            row = row[perm] * sign
            A[idx, :] = row

        # Sparse rows: k_rz-sparse contiguous supports, permuted
        k = min(self.k_rz, N)
        for w in range(m_dense, n):
            base = (l * n * k + w * k) % N
            supp = (np.arange(base, base + k) % N).astype(int)
            supp_perm = perm[supp]
            # Deterministic alternating sign weights, normalized
            signs = np.array([1.0 if ((t + w + l) % 2 == 0) else -1.0 for t in range(k)], dtype=float)
            weights = (signs / math.sqrt(float(k))).astype(float)
            A[w, supp_perm] = weights * sign[supp_perm]
        return A

    # -------------------- PennyLane feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Apply MOSP-II embedding circuit on a single sample x in R^{80} (normalized in [0,1]).

        Sequence per layer: Mixer (RX/RY) -> RZ from A_l x' -> fixed ZZ entanglers.
        Initial and final H^{\otimes n}. No measurement here.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x.ndim != 1:
            x = np.asarray(x).reshape(-1)
        assert x.shape[0] == self._N_feat, "Expected input of shape (80,)"
        x_center = np.asarray(x, dtype=float) - 0.5

        # Initial Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Layers
        for l in range(self.L):
            # Mixer: alternate RX (odd layers index starting at 0) and RY
            if (l % 2) == 0:
                for w in range(self.n_qubits):
                    qml.RX(phi=self.gamma_rx, wires=w)
            else:
                for w in range(self.n_qubits):
                    qml.RY(phi=self.gamma_ry, wires=w)

            # Data-dependent RZ angles from A_l x'
            A_l = self._A_layers[l]
            alpha_l = self._alpha_caps[l]
            theta = 2.0 * math.pi * alpha_l * (A_l @ x_center)
            for w in range(self.n_qubits):
                qml.RZ(phi=float(theta[w]), wires=w)

            # Fixed ZZ entanglers with incommensurate per-layer phase
            phi_l = self._phi_layers[l]
            for (i, j) in self._pairs:
                qml.IsingZZ(phi=2.0 * phi_l, wires=(i, j))

        # Final Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)
