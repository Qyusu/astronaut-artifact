import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Dict, Optional, Sequence
import pennylane as qml


class RSCOMIPKFeatureMap(BaseFeatureMap):
    """Robust Scaled‑Cycled Orthogonal IQP Phase Kernel (RSC‑OM‑IPK).

    - Linear, non-trainable data dependence via exact orthogonal row mapping.
    - IQP-style layers: ZZ entanglers (cycled phases), Z-phase data rotations, RX mixers, with H boundaries.
    - Per-layer scale alpha_l is chosen conservatively to avoid 2π wrapping; supports calibration.

    Defaults target good accuracy for n_qubits=10 while remaining n-agnostic.
    """

    _F_DIM: int = 80  # number of PCA features

    def __init__(
        self,
        n_qubits: int,
        T: int = 2,                # size of structured orthogonal family {O^(t)}
        s_safe: float = 0.8,        # safety factor for worst-case alpha bound
        eps: float = 1e-3,          # small epsilon in calibrated alpha bound
        random_seed: int = 2025,    # seed for deterministic permutations/sign flips
    ) -> None:
        """Initialize the RSC‑OM‑IPK feature map class.

        Args:
            n_qubits (int): number of qubits
            T (int, optional): number of orthogonal matrices cycled across layers. Defaults to 2.
            s_safe (float, optional): safety factor in worst-case alpha bound. Defaults to 0.8.
            eps (float, optional): epsilon in 1/(2 M_l + eps) calibrated bound. Defaults to 1e-3.
            random_seed (int, optional): seed for deterministic orthogonal family diversity. Defaults to 2025.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.T: int = max(1, int(T))
        self.s_safe: float = float(s_safe)
        self.eps: float = float(eps)
        self.random_seed: int = int(random_seed)

        # derived quantities
        self._N: int = self._F_DIM
        self._L: int = int(math.ceil(self._N / self.n_qubits))  # number of logical layers

        # schedules (fixed, non-trainable diversity)
        self._phi_cycle: List[float] = [np.pi / 6.0, np.pi / 4.0, np.pi / 3.0]
        self._mixer_cycle: List[float] = [np.pi / 2.0, np.pi / 3.0]
        self._phi_per_layer: List[float] = [self._phi_cycle[l % len(self._phi_cycle)] for l in range(self._L)]
        self._mixer_per_layer: List[float] = [self._mixer_cycle[l % len(self._mixer_cycle)] for l in range(self._L)]

        # build structured orthogonal family {O^(t)} (each is N x N, orthonormal)
        self._O_family: List[np.ndarray] = self._build_orthogonal_family(N=self._N, T=self.T, seed=self.random_seed)

        # precompute row indices r_{l,q} for each layer (exact, no averaging)
        self._rows_per_layer: List[np.ndarray] = [
            np.array([(l * self.n_qubits + q) % self._N for q in range(self.n_qubits)], dtype=int)
            for l in range(self._L)
        ]

        # optional calibrated per-layer alphas; when None, computed per-sample conservatively
        self._alpha_per_layer: Optional[np.ndarray] = None

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the RSC‑OM‑IPK feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            raise ValueError("Input x must be provided.")
        if x.ndim != 1 or x.shape[0] != self._F_DIM:
            raise ValueError(f"Input x must be a 1-D array of length {self._F_DIM}.")

        # center features to [-0.5, 0.5]
        x_prime = x.astype(float) - 0.5

        # H boundary at input
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # build circuit layer by layer
        for l in range(self._L):
            t_idx = l % self.T
            O = self._O_family[t_idx]
            rows = self._rows_per_layer[l]
            O_l = O[rows, :]  # shape (n_qubits, 80)

            # ZZ entangler with deterministic cyclic phase
            phi_l = self._phi_per_layer[l]
            for i in range(self.n_qubits):
                qml.IsingZZ(phi=phi_l, wires=[i, (i + 1) % self.n_qubits])

            # compute conservative per-layer alpha
            if self._alpha_per_layer is not None:
                alpha_l = float(self._alpha_per_layer[l])
            else:
                # worst-case bound based on L1 norms of selected rows
                row_l1 = np.sum(np.abs(O_l), axis=1)
                alpha_worst = self.s_safe / float(np.max(row_l1))
                # per-sample calibrated bound to avoid wrap on this x
                proj = O_l @ x_prime  # shape (n_qubits,)
                M_sample = float(np.max(np.abs(proj)))
                alpha_calib = min(1.0, 1.0 / (2.0 * M_sample + self.eps)) if M_sample > 0 else 1.0
                alpha_l = min(alpha_worst, alpha_calib)

            # exact linear map to angles: Theta^{(l)}(x) = 2π alpha_l O_l x'
            thetas = 2.0 * np.pi * alpha_l * (O_l @ x_prime)

            # Z-phase data rotations
            for q in range(self.n_qubits):
                qml.RZ(phi=float(thetas[q]), wires=q)

            # RX mixers (layer-specific angle)
            chi_l = self._mixer_per_layer[l]
            for q in range(self.n_qubits):
                qml.RX(phi=chi_l, wires=q)

        # H boundary at output
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    # --------- Optional utilities: calibration and diagnostics (non-invasive to feature_map) ---------
    def calibrate(self, X_cal: np.ndarray) -> Dict[str, np.ndarray]:
        """Calibrate per-layer alpha_l with a small stratified calibration set.

        Args:
            X_cal (np.ndarray): calibration set of shape (m, 80).

        Returns:
            Dict[str, np.ndarray]: diagnostics including alpha_per_layer, components, and row L1 norms.
        """
        if X_cal is None or X_cal.ndim != 2 or X_cal.shape[1] != self._F_DIM:
            raise ValueError(f"X_cal must have shape (m, {self._F_DIM}).")

        Xp = X_cal.astype(float) - 0.5
        m = Xp.shape[0]

        alpha_list: List[float] = []
        alpha_worst_list: List[float] = []
        alpha_calib_list: List[float] = []
        row_l1_max_list: List[float] = []
        M_list: List[float] = []

        for l in range(self._L):
            t_idx = l % self.T
            O = self._O_family[t_idx]
            rows = self._rows_per_layer[l]
            O_l = O[rows, :]  # (n, 80)

            # worst-case component via L1 norms
            row_l1 = np.sum(np.abs(O_l), axis=1)
            alpha_worst = self.s_safe / float(np.max(row_l1))

            # calibrated component using dataset projections
            # compute (O_l x') for all samples: shape (m, n)
            P = Xp @ O_l.T
            M_l = float(np.max(np.abs(P))) if m > 0 else 0.0
            alpha_calib = min(1.0, 1.0 / (2.0 * M_l + self.eps)) if M_l > 0 else 1.0

            alpha_eff = min(alpha_worst, alpha_calib)

            alpha_list.append(alpha_eff)
            alpha_worst_list.append(alpha_worst)
            alpha_calib_list.append(alpha_calib)
            row_l1_max_list.append(float(np.max(row_l1)))
            M_list.append(M_l)

        self._alpha_per_layer = np.array(alpha_list, dtype=float)

        return {
            "alpha_per_layer": np.array(alpha_list, dtype=float),
            "alpha_worst": np.array(alpha_worst_list, dtype=float),
            "alpha_calib": np.array(alpha_calib_list, dtype=float),
            "row_l1_max": np.array(row_l1_max_list, dtype=float),
            "M_proj_max": np.array(M_list, dtype=float),
        }

    # --------- internal: orthogonal family construction ---------
    @staticmethod
    def _dct2_matrix(N: int) -> np.ndarray:
        """Construct an orthonormal DCT-II matrix of size N x N."""
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        mat = np.cos(np.pi / N * (n + 0.5) * k)
        scale = np.sqrt(2.0 / N) * np.ones((N, 1), dtype=float)
        scale[0, 0] = np.sqrt(1.0 / N)
        return scale * mat

    @classmethod
    def _build_orthogonal_family(cls, N: int, T: int, seed: int) -> List[np.ndarray]:
        """Build a small family of structured orthonormal matrices via DCT-II plus deterministic
        permutations and sign flips (orthogonality preserving)."""
        base = cls._dct2_matrix(N)
        rng = np.random.RandomState(seed)
        fam: List[np.ndarray] = []
        for t in range(T):
            # deterministic row/column cyclic shifts (coprime-like strides)
            row_shift = (13 * (t + 1)) % N
            col_shift = (17 * (t + 1)) % N
            row_perm = (np.arange(N) + row_shift) % N
            col_perm = (np.arange(N) + col_shift) % N
            # deterministic sign flips on columns
            signs = np.ones(N)
            signs[:: (t + 2)] *= -1.0  # flip every (t+2)-th column
            # optional small random balanced sign jitter for t>=1 (reproducible)
            if t >= 1:
                jitter = rng.choice([-1.0, 1.0], size=N)
                signs *= jitter
            O = base[:, col_perm] * signs[np.newaxis, :]
            O = O[row_perm, :]
            fam.append(O)
        return fam
