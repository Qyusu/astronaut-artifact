import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Tuple
from math import gcd, sqrt, pi


class OAMAXYLiZZPSv12FeatureMap(BaseFeatureMap):
    """OAM-AXY LiZZPS v1.2: Shrunk‑Quantile Orthogonal Mixing with Blocked Injective Assignment.

    Deterministic, non-trainable feature map with per-layer linear RZ encoders, data-dependent
    two-qubit Ising interactions (ZZ/XX/YY cycling), brickwork pairings, and orthogonal mixing.
    Scaling uses robust MAD/percentile with convex shrinkage towards conservative global bounds.

    Args:
        n_qubits (int): number of qubits.
        n_layers (int, optional): circuit depth (number of LiZZPS layers). Defaults to 4.
        stride_1 (Optional[int], optional): coprime stride for encoder row assignment. If None,
            a deterministic coprime is chosen. Defaults to None.
        stride_2 (Optional[int], optional): coprime stride for entangler row assignment. If None,
            a deterministic coprime is chosen. Defaults to None.
        calibration_data (Optional[np.ndarray], optional): optional array of shape (N, 80) with
            preprocessed training samples in [0,1] used to compute robust per-row scales.
            If None, conservative global scales are used. Defaults to None.
    """

    # Fixed design constants (non-arguments)
    R: int = 80  # feature dimension after PCA
    _lambda_shrink: float = 0.3
    _mad_to_sigma: float = 1.4826
    _q_eps: float = 1e-8
    _delta_fix: float = np.pi / 12.0
    _s_phi_global: float = np.pi / (6.0 * sqrt(R))
    _s_gamma_global: float = np.pi / (3.0 * sqrt(R))
    _s_phi_row_max: float = 10.0 * (np.pi / (6.0 * sqrt(R)))
    _s_gamma_row_max: float = 10.0 * (np.pi / (3.0 * sqrt(R)))

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        stride_1: Optional[int] = None,
        stride_2: Optional[int] = None,
        calibration_data: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))

        # Orthonormal base transform C: DCT-II (R x R), orthonormal normalization
        self.C: np.ndarray = self._dct2_matrix(self.R)

        # Strides (coprime to R)
        self.stride_1: int = self._ensure_coprime_stride(self.R, 7 if stride_1 is None else int(stride_1))
        self.stride_2: int = self._ensure_coprime_stride(self.R, 9 if stride_2 is None else int(stride_2))

        # Precompute deterministic per-layer permutations/signs and base offsets
        (
            self.perm_a,      # List[np.ndarray] of shape (R,)
            self.sign_a,      # List[np.ndarray] of shape (R,)
            self.base_off_a,  # np.ndarray shape (L,)
            self.perm_b,
            self.sign_b,
            self.base_off_b,
        ) = self._precompute_layer_structures()

        # Precompute per-row scales with optional calibration data
        self.s_phi: np.ndarray
        self.s_gamma: np.ndarray
        self.s_phi, self.s_gamma = self._compute_row_scales(calibration_data)

        # Precompute wire permutations for mixing
        self.wire_perms: List[List[int]] = self._precompute_wire_permutations(self.n_qubits)

    # ------------------------- helpers: linear algebra and structure -------------------------
    def _dct2_matrix(self, R: int) -> np.ndarray:
        """Construct an orthonormal DCT-II matrix of size R x R (type-II, orthonormal)."""
        k = np.arange(R)
        r = np.arange(R)[:, None]
        C = np.sqrt(2.0 / R) * np.cos(np.pi * (k + 0.5) * r / R)
        C[0, :] = np.sqrt(1.0 / R)
        return C.astype(np.float64)

    def _ensure_coprime_stride(self, R: int, preferred: int) -> int:
        s = int(preferred)
        if s <= 0:
            s = 1
        # increment by 1 until gcd(s, R) == 1 and s is not divisible by 2 or 5 (for R=80)
        while gcd(s, R) != 1:
            s += 1
        return s

    def _precompute_layer_structures(self) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, List[np.ndarray], List[np.ndarray], np.ndarray]:
        perm_a: List[np.ndarray] = []
        sign_a: List[np.ndarray] = []
        base_off_a = np.zeros(self.n_layers, dtype=int)
        perm_b: List[np.ndarray] = []
        sign_b: List[np.ndarray] = []
        base_off_b = np.zeros(self.n_layers, dtype=int)

        idx = np.arange(self.R, dtype=int)
        for l in range(self.n_layers):
            # A rows: permutation via affine map with slope coprime to R
            p_a = self._ensure_coprime_stride(self.R, 3 + 2 * l)
            off_a = (17 * l + 13) % self.R
            perm_l_a = (p_a * idx + off_a) % self.R
            perm_a.append(perm_l_a.astype(int))
            # Alternating signs to avoid trivial symmetries
            sign_l_a = np.where(((idx + l) % 2) == 0, 1.0, -1.0)
            sign_a.append(sign_l_a.astype(np.float64))
            base_off_a[l] = (37 * l + 19) % self.R

            # B rows (entanglers): independent permutation/signs
            p_b = self._ensure_coprime_stride(self.R, 5 + 2 * l)
            off_b = (29 * l + 7) % self.R
            perm_l_b = (p_b * idx + off_b) % self.R
            perm_b.append(perm_l_b.astype(int))
            sign_l_b = np.where(((idx + 1 + 2 * l) % 3) == 0, -1.0, 1.0)
            sign_b.append(sign_l_b.astype(np.float64))
            base_off_b[l] = (53 * l + 11) % self.R

        return perm_a, sign_a, base_off_a, perm_b, sign_b, base_off_b

    def _compute_row_scales(self, calibration_data: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Compute per-layer, per-row scales with robust shrinkage.
        Returns:
            s_phi (L, R), s_gamma (L, R)
        """
        L = self.n_layers
        R = self.R
        s_phi = np.full((L, R), self._s_phi_global, dtype=np.float64)
        s_gamma = np.full((L, R), self._s_gamma_global, dtype=np.float64)

        if calibration_data is None:
            return s_phi, s_gamma

        X = np.asarray(calibration_data, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != R:
            # Fallback to globals if malformed
            return s_phi, s_gamma

        N = X.shape[0]
        Y = X @ self.C.T  # shape (N, R) equals C @ x for each sample

        def robust_scale(col_values: np.ndarray, numer: float, s_global: float, s_row_max: float) -> float:
            if N >= 200:
                med = np.median(col_values)
                mad = np.median(np.abs(col_values - med))
                qhat = self._mad_to_sigma * mad
            else:
                qhat = np.percentile(np.abs(col_values), 95.0)
            if qhat < self._q_eps:
                s_row = s_row_max
            else:
                s_row = numer / qhat
            s_row = min(s_row, s_row_max)
            return (1.0 - self._lambda_shrink) * s_row + self._lambda_shrink * s_global

        for l in range(L):
            # Encoder rows (A)
            cols_a = self.perm_a[l]
            for r in range(R):
                col = Y[:, cols_a[r]]
                s_phi[l, r] = robust_scale(col, numer=np.pi / 6.0, s_global=self._s_phi_global, s_row_max=self._s_phi_row_max)
            # Entangler rows (B)
            cols_b = self.perm_b[l]
            for r in range(R):
                col = Y[:, cols_b[r]]
                s_gamma[l, r] = robust_scale(col, numer=np.pi / 3.0, s_global=self._s_gamma_global, s_row_max=self._s_gamma_row_max)

        return s_phi, s_gamma

    def _precompute_wire_permutations(self, n: int) -> List[List[int]]:
        perms: List[List[int]] = []
        if n <= 1:
            return [[0]]
        base = np.arange(n, dtype=int)
        for l in range(self.n_layers):
            shift = (l + 1) % n
            perm = np.roll(base, -shift).tolist()
            perms.append(perm)
        return perms

    def _row_index_injective(self, l: int, idx: int, base_off: np.ndarray, stride: int) -> int:
        """Injective (mod R) mapping when n_qubits <= R; otherwise wraps with collisions."""
        return (base_off[l] + idx * stride) % self.R

    def _brickwork_pairs(self, layer: int, n: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        start = 0 if (layer % 2 == 0) else 1
        for i in range(start, n - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    # ----------------------------------- feature map -----------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is one MNIST sample compressed to 80 PCA features in [0, 1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Initial layer: H^{\otimes n}
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Precompute transformed features y = C @ x for efficient per-row projections
        vx = np.asarray(x, dtype=np.float64).reshape(-1)
        if vx.size != self.R:
            raise ValueError(f"Expected input of shape ({self.R},), got {vx.shape}")
        y = self.C @ vx  # shape (R,)

        # Layer loop
        for l in range(self.n_layers):
            # Single-qubit Z encoders with linear angles
            for q in range(self.n_qubits):
                r_q = self._row_index_injective(l=l, idx=q, base_off=self.base_off_a, stride=self.stride_1)
                angle_phi = self.s_phi[l, r_q] * self.sign_a[l][r_q] * y[self.perm_a[l][r_q]]
                qml.RZ(phi=float(angle_phi), wires=q)

            # Data-dependent two-qubit entanglers with brickwork pairing
            pairs = self._brickwork_pairs(layer=l, n=self.n_qubits)
            # Cycle entangler primitive per layer: ZZ -> XX -> YY
            ent_type = l % 3
            for e, (i, j) in enumerate(pairs):
                r_e = self._row_index_injective(l=l, idx=e, base_off=self.base_off_b, stride=self.stride_2)
                gamma = self.s_gamma[l, r_e] * self.sign_b[l][r_e] * y[self.perm_b[l][r_e]]
                phi_pl = 2.0 * float(gamma)  # PennyLane's Ising gates use exp(-i*phi/2 P)
                if ent_type == 0:
                    qml.IsingZZ(phi=phi_pl, wires=[i, j])
                elif ent_type == 1:
                    qml.IsingXX(phi=phi_pl, wires=[i, j])
                else:
                    qml.IsingYY(phi=phi_pl, wires=[i, j])

            # Non-trainable orthogonal mixing and small deterministic phase fix
            for w in range(self.n_qubits):
                qml.Hadamard(wires=w)
                qml.RZ(phi=self._delta_fix, wires=w)

            # Deterministic wire permutation per layer (orthogonal mixing via SWAP network)
            if self.n_qubits >= 2:
                qml.Permute(permutation=self.wire_perms[l], wires=list(range(self.n_qubits)))
