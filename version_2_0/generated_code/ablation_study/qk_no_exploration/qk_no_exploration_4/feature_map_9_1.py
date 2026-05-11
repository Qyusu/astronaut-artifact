import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Sequence, Dict


class RCDBCAL2HMCMZZFeatureMap(BaseFeatureMap):
    """Row-Calibrated Dual-Bank with Calibrated L2 Budgets, Deterministic Duplication Mitigation,
    and Hierarchical Projection (RCDB-CAL2H-MCMZZ).

    Deterministic, device-agnostic feature map with per-layer calibrated L2 budgets for
    single-qubit encoders (dual-bank RZ/RY) and three k-support data-driven ZZ banks.

    Args:
        n_qubits (int): number of qubits
        L (Optional[int]): number of layers; default ceil(80/n_qubits)
        theta_rms_target (float): target RMS per-qubit rotation (rad); default 0.2
        theta_max (float): per-row angle ceiling (rad); default 0.6
        gamma (float): constant RX entangler angle (rad) per layer; default 0.1
        eta_zz (float): fraction of total single-qubit budget allocated to ZZ banks; default 0.3
        supports (Optional[Sequence[int]]): ZZ supports k; default (2, 8, 20)
        dataset_size (int): used in Hoeffding-style alpha_Q; default 1000
        delta (float): failure prob in alpha_Q; default 0.05
        m (int): sample count proxy in alpha_Q; default 80
        use_cz_ring (bool): add a CZ ring per layer; default True
    """

    def __init__(
        self,
        n_qubits: int,
        L: Optional[int] = None,
        theta_rms_target: float = 0.2,
        theta_max: float = 0.6,
        gamma: float = 0.1,
        eta_zz: float = 0.3,
        supports: Optional[Sequence[int]] = None,
        dataset_size: int = 1000,
        delta: float = 0.05,
        m: int = 80,
        use_cz_ring: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = int(np.ceil(80 / max(1, n_qubits))) if L is None else int(L)
        self.theta_rms_target: float = float(theta_rms_target)
        self.theta_max: float = float(theta_max)
        self.gamma: float = float(gamma)
        self.eta_zz: float = float(eta_zz)
        self.supports: Sequence[int] = tuple(supports) if supports is not None else (2, 8, 20)
        self.dataset_size: int = int(dataset_size)
        self.delta: float = float(delta)
        self.m: int = int(m)
        self.use_cz_ring: bool = bool(use_cz_ring)

        # Build a deterministic Hadamard bank (size >= 80) for row construction and sign patterns
        self._H_dim: int = 1 << int(np.ceil(np.log2(max(80, 128))))  # 128
        self._H: np.ndarray = self._hadamard(self._H_dim)
        # Use first 80 columns; normalize to ensure ||row||_2 = 1
        self._rows80: np.ndarray = self._H[:, :80] / np.sqrt(80)
        # L1 norm of any row (all rows have identical absolute entries)
        self._row_L1: float = float(np.sum(np.abs(self._rows80[0])))

        # Deterministic calibration for single-qubit banks
        # alpha_avg from RMS model: theta_RMS ~= 1.8138 * alpha
        self._alpha_avg: float = self.theta_rms_target / 1.8138
        # Per-layer L2 radius for a single channel: R_target = alpha_avg * sqrt(n)
        self._R_target: float = self._alpha_avg * np.sqrt(self.n_qubits)
        # Per-row box from theta_max and Hoeffding-style alpha_Q (conservative upper bound)
        M = float(self.dataset_size) ** 2
        alpha_Q = np.sqrt(np.log(2.0 * M / max(1e-12, self.delta)) / (2.0 * max(1, self.m)))
        alpha_L1 = self.theta_max / (np.pi * max(1e-12, self._row_L1))
        self._alpha_box: float = float(min(alpha_L1, alpha_Q))
        # Hierarchical Clip-then-Scale: project [alpha_box,...] to L2 radius R_target
        # Equal coefficients per layer/channel -> scalar after projection
        self._alpha_per_qubit: float = float(
            min(self._alpha_box, self._R_target / max(1.0, np.sqrt(self.n_qubits)))
        )

        # ZZ budgets: allocate a fraction of summed single-qubit budget across supports
        # Total single-qubit budget across Z and Y channels: 2 * S_c, with S_c = L * R_target^2
        S_c_single = self.L * (self._R_target ** 2)
        S_ZZ_total = self.eta_zz * (2.0 * S_c_single)
        denom = float(sum(self.supports))
        # Precompute final beta per support k using per-layer L2 radius and clip-then-scale
        self._beta_by_k: Dict[int, float] = {}
        for k in self.supports:
            R_k = np.sqrt((S_ZZ_total * (k / denom)) / max(1, self.L))
            beta_box_k = float(min(self.theta_max / (np.pi * np.sqrt(k)), alpha_Q))
            beta_k = float(min(beta_box_k, R_k / max(1.0, np.sqrt(self.n_qubits))))
            self._beta_by_k[int(k)] = beta_k

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        """Construct a Sylvester-type Hadamard matrix of size n (n must be power of 2).
        Entries are +/-1. Returns float64 array.
        """
        if n == 1:
            return np.array([[1.0]], dtype=np.float64)
        H1 = RCDBCAL2HMCMZZFeatureMap._hadamard(n // 2)
        top = np.concatenate([H1, H1], axis=1)
        bottom = np.concatenate([H1, -H1], axis=1)
        return np.concatenate([top, bottom], axis=0)

    def _row_idx(self, l: int, q: int, bank_shift: int = 0) -> int:
        """Deterministic mapping from (layer, qubit) to Hadamard row index, with optional bank shift."""
        base = (l * self.n_qubits + q + bank_shift) % self._H_dim
        return int(base)

    def _build_h_vector(self, l: int, q: int, k: int) -> np.ndarray:
        """Construct a deterministic k-support vector h_e in R^{80} with entries in {+/-1/sqrt(k), 0}.
        The support is a strided pattern with a Hadamard-derived sign mask.
        """
        h = np.zeros(80, dtype=np.float64)
        start = (17 * l + 7 * q + 11 * k) % 80
        step = max(1, 80 // k)
        # sign pattern from a different Hadamard row to decorrelate
        sign_row = self._rows80[self._row_idx(l, q, bank_shift=3 * k)]
        pos = start
        for j in range(k):
            idx = pos % 80
            sgn = 1.0 if sign_row[idx] >= 0.0 else -1.0
            h[idx] = sgn / np.sqrt(k)
            pos += step
        # Ensure unit L2 norm (already 1.0 by construction)
        return h

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the RCDB-CAL2H-MCMZZ feature map.
        The input data is a sample with 80 PCA features in [0, 1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Center features to [-0.5, 0.5]
        x_centered = (x.astype(np.float64) if isinstance(x, np.ndarray) else np.array(x, dtype=np.float64)) - 0.5

        # Global Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Layered encoding
        for l in range(self.L):
            # Dual single-qubit banks: Z then Y (row-calibrated, clip-then-scale)
            for q in range(self.n_qubits):
                # Row selection for Z/Y banks (bank shift decorrelates banks)
                rz_row = self._rows80[self._row_idx(l=l, q=q, bank_shift=0)]
                ry_row = self._rows80[self._row_idx(l=l, q=q, bank_shift=self._H_dim // 2)]

                dot_z = float(np.dot(rz_row, x_centered))
                dot_y = float(np.dot(ry_row, x_centered))

                theta_z = 2.0 * np.pi * self._alpha_per_qubit * dot_z
                theta_y = 2.0 * np.pi * self._alpha_per_qubit * dot_y

                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # Data-driven ZZ banks for k in supports on a ring pattern
            for k in self.supports:
                beta_k = self._beta_by_k[int(k)]
                if beta_k == 0.0:
                    continue
                for q in range(self.n_qubits):
                    q_next = (q + 1) % self.n_qubits
                    h_vec = self._build_h_vector(l=l, q=q, k=int(k))
                    phi_k = 2.0 * np.pi * beta_k * float(np.dot(h_vec, x_centered))
                    qml.IsingZZ(phi=phi_k, wires=[q, q_next])

            # Optional static CZ ring to enhance entanglement diversity
            if self.use_cz_ring:
                for q in range(self.n_qubits):
                    q_next = (q + 1) % self.n_qubits
                    qml.CZ(wires=[q, q_next])

            # Constant RX entangler per wire
            for q in range(self.n_qubits):
                qml.RX(phi=self.gamma, wires=q)

        # Final global Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)
