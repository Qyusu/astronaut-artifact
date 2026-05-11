import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List


class IPRMNDBMCZZv12FeatureMap(BaseFeatureMap):
    """IPR-MN-DB-MCZZ v1.2 feature map (fixed permutation, precision-aware offsets).

    Deterministic, non-trainable, depth scales with data dimension (M=80) and number of qubits.
    - Odd layers use Z-bank (RZ encoding + RX mixer)
    - Even layers use Y-bank (RY encoding + RY mixer)
    - Multiscale ZZ couplings at distances in distances_zz
    - Fixed permutation P for M=80; feature assignment f(l,q)=P[(a*q + b*l) mod M]

    Args:
        n_qubits (int): number of qubits
        theta_max (float): max per-term angle budget controller
        gamma_z (float): mixer angle for Z-bank layers (RX)
        gamma_y (float): mixer angle for Y-bank layers (RY)
        S_single (float): target macro energy budget for single-qubit banks (Z and Y each)
        S_ZZ (List[float]): target macro energy budgets for ZZ distances (ordered as distances_zz)
        distances_zz (List[int]): ZZ coupling distances used each layer (ring topology)
        use_offsets (bool): enable binary-fraction precision-aware offsets
        offset_bits (int | None): k where epsilon = 2^{-k}; if None, auto-select by dtype (16 for float32, 20 for float64)
    """

    # fixed constants for this map
    _M: int = 80
    # multiplicative stride permutation with s0=7 (explicit lookup published)
    _P: List[int] = [
        0,7,14,21,28,35,42,49,56,63,70,77,4,11,18,25,32,39,46,53,60,67,74,1,8,15,22,29,36,43,50,57,64,71,78,5,12,19,26,33,40,47,54,61,68,75,2,9,16,23,30,37,44,51,58,65,72,79,6,13,20,27,34,41,48,55,62,69,76,3,10,17,24,31,38,45,52,59,66,73
    ]
    _a: int = 1  # stride a
    _b: int = 7  # stride b

    def __init__(
        self,
        n_qubits: int,
        theta_max: float = 0.5,
        gamma_z: float = 0.22,
        gamma_y: float = 0.18,
        S_single: float = 0.8,
        S_ZZ: List[float] | None = None,
        distances_zz: List[int] | None = None,
        use_offsets: bool = True,
        offset_bits: int | None = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.theta_max: float = float(theta_max)
        self.gamma_z: float = float(gamma_z)
        self.gamma_y: float = float(gamma_y)
        self.S_single: float = float(S_single)
        self.S_ZZ: List[float] = S_ZZ if S_ZZ is not None else [0.4, 0.35, 0.25]
        # multiscale ZZ distances (ring)
        self.distances_zz: List[int] = distances_zz if distances_zz is not None else [2, 8, 20]
        self.use_offsets: bool = bool(use_offsets)
        self.offset_bits: int | None = offset_bits
        # small fixed pre-entangler phase (non-trainable)
        self._phi_pre: float = 0.06

    # ---------- internal helpers ----------
    def _center(self, x: np.ndarray) -> np.ndarray:
        return x - 0.5

    def _epsilon(self, x: np.ndarray) -> float:
        if not self.use_offsets:
            return 0.0
        if self.offset_bits is not None:
            return float(2.0 ** (-int(self.offset_bits)))
        # precision-aware default: 16 for float32, 20 for float64
        if isinstance(x, np.ndarray) and x.dtype == np.float32:
            return float(2.0 ** (-16))
        return float(2.0 ** (-20))

    def _feat_idx(self, l: int, q: int) -> int:
        # f(l,q) = P[(a*q + b*l) mod M]
        idx = (self._a * q + self._b * l) % self._M
        return self._P[idx]

    def _edge_feat_idx(self, l: int, i: int, d: int) -> int:
        # diversify with distance; deterministic and reproducible
        idx = (self._a * i + self._b * l + 3 * d) % self._M
        return self._P[idx]

    def _sigma_single(self, l: int, q: int, bank_is_y: bool) -> int:
        # fixed ±1 pattern per (layer, qubit, bank)
        return 1 if ((l + q + (1 if bank_is_y else 0)) % 2 == 0) else -1

    def _tau_edge(self, l: int, i: int, d: int) -> int:
        # fixed ±1 pattern per (layer, edge)
        return 1 if ((l + i + d) % 2 == 0) else -1

    def _valid_distances(self) -> List[int]:
        # keep unique positive distances modulo n, avoid 0
        n = self.n_qubits
        ds = []
        for d in self.distances_zz:
            dd = d % n
            if dd == 0:
                continue
            if dd not in ds:
                ds.append(dd)
        return ds

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        wires = list(range(n))
        # input preprocessing
        x = np.asarray(x)
        assert x.shape[0] == self._M, "Input x must have 80 features"
        x_c = self._center(x)
        eps = self._epsilon(x)

        # total layers: 2 * ceil(M / n)
        L0 = int(np.ceil(self._M / n))
        L_total = 2 * L0

        # base per-term coefficients before bank normalization
        # one-hot rows => ||r||_1 = 1
        base_alpha = self.theta_max / np.pi
        # ZZ base coefficient spread across K distances
        distances = self._valid_distances()
        K = max(1, len(distances))
        base_beta = self.theta_max / (np.pi * np.sqrt(K))

        # macro energy normalization
        # E_single = (#layers per bank) * n * base_alpha^2
        E_single = L0 * n * (base_alpha ** 2)
        # ensure positive to avoid division by zero
        eta_single = np.sqrt(self.S_single / max(E_single, 1e-12))

        # For each ZZ distance k: E_ZZ_k = L_total * n * base_beta^2
        # normalize to target S_ZZ[k]
        S_ZZ_vec = (self.S_ZZ + [0.0] * K)[:K]
        eta_ZZ = []
        for k_idx in range(K):
            E_zz_k = L_total * n * (base_beta ** 2)
            eta_ZZ.append(np.sqrt(S_ZZ_vec[k_idx] / max(E_zz_k, 1e-12)))

        # entry/exit Hadamards
        for q in wires:
            qml.H(wires=q)

        # layered construction
        for l in range(L_total):
            bank_is_y = (l % 2 == 1)  # even index -> odd layer count => Y bank

            # small fixed ZZ pre-entangler with variable stride s_l
            if n > 1:
                s_l = 1 + (l % (n - 1))
                for i in range(n):
                    j = (i + s_l) % n
                    qml.IsingZZ(phi=self._phi_pre, wires=[i, j])

            # multiscale ZZ data-dependent couplings
            if n > 1 and K > 0:
                for k_idx, d in enumerate(distances):
                    beta_k = eta_ZZ[k_idx] * base_beta  # base term
                    for i in range(n):
                        j = (i + d) % n
                        f_e = self._edge_feat_idx(l=l, i=i, d=d)
                        # beta with offset
                        beta_e = beta_k + eps * float(self._tau_edge(l=l, i=i, d=d))
                        vartheta = 2.0 * np.pi * beta_e * float(x_c[f_e])
                        # e^{-i * vartheta Z_i Z_j} = IsingZZ(phi=2*vartheta)
                        qml.IsingZZ(phi=2.0 * vartheta, wires=[i, j])

            # single-qubit linear embeddings + mixers
            if bank_is_y:
                # Y-bank
                for q in wires:
                    f_q = self._feat_idx(l=l, q=q)
                    alpha_lq = eta_single * base_alpha + eps * float(self._sigma_single(l=l, q=q, bank_is_y=True))
                    theta_q = 2.0 * np.pi * alpha_lq * float(x_c[f_q])
                    qml.RY(phi=theta_q, wires=q)
                for q in wires:
                    qml.RY(phi=self.gamma_y, wires=q)
            else:
                # Z-bank
                for q in wires:
                    f_q = self._feat_idx(l=l, q=q)
                    alpha_lq = eta_single * base_alpha + eps * float(self._sigma_single(l=l, q=q, bank_is_y=False))
                    theta_q = 2.0 * np.pi * alpha_lq * float(x_c[f_q])
                    qml.RZ(phi=theta_q, wires=q)
                for q in wires:
                    qml.RX(phi=self.gamma_z, wires=q)

        # exit Hadamards
        for q in wires:
            qml.H(wires=q)
