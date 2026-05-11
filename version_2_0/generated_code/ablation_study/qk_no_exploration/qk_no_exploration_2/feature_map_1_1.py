import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Optional, Tuple


class LZZRFMv3FeatureMap(BaseFeatureMap):
    """LZZ-RFM v3 — Reproducible PCA‑First Linear Encode + Incommensurate Multi‑Scale ZZ Re‑uploading Feature Map.

    Deterministic linear encoding into single-qubit (RZ/RX) and two-qubit (ZZ) angles using
    orthonormal DCT bases and incommensurate multi-scale schedules. Works for any number of qubits.

    Args:
        n_qubits (int): number of qubits.
        F (int, optional): target feature dimension used by the encoding rows (default 24).
        layers (Optional[int], optional): circuit layers (re-uploads). If None, set to ceil(F/(3*Q)).
        encode_scale (float, optional): global scaling for all encoded angles (default 1.0).
        schedule (str, optional): lambda schedule name in {"A","B","C"} (default "B").
        sign_pattern (str, optional): sign pattern over slot cycles; one of {"cycle_flip","alternate"} (default "cycle_flip").
        ring_rotate (bool, optional): rotate ring edge indexing across layers (default True).

    Notes:
        - Input x is a 1D array. A deterministic orthonormal DCT-II projection maps x to F_eff dims
          (skipping the DC component) before encoding.
        - No measurements are applied in this feature map.
    """

    def __init__(
        self,
        n_qubits: int,
        F: int = 24,
        layers: Optional[int] = None,
        encode_scale: float = 1.0,
        schedule: str = "B",
        sign_pattern: str = "cycle_flip",
        ring_rotate: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # hyperparameters
        self.F: int = int(max(1, F))
        self.user_layers: Optional[int] = layers
        self.encode_scale: float = float(encode_scale)
        self.schedule: str = schedule.upper()
        self.sign_pattern: str = sign_pattern
        self.ring_rotate: bool = bool(ring_rotate)

        # constants
        self._phi_golden: float = 0.5 * (1.0 + math.sqrt(5.0))

        # candidate lambda schedules
        # Each entry is a dict with keys: 'alpha', 'beta', 'zz'.
        self._lambda_schedules = {
            "A": {
                "alpha": [math.pi / 4, math.pi / 2, math.pi, 2 * math.pi, math.pi * self._phi_golden],
                "beta": [math.pi / 2, math.pi / 4, math.pi * self._phi_golden, math.pi, 2 * math.pi],
                "zz": [math.pi / 2, math.pi, math.pi * self._phi_golden],
            },
            "B": {
                "alpha": [math.pi / 2, math.pi / 4, math.pi, 2 * math.pi, math.pi * self._phi_golden],
                "beta": [math.pi / 4, math.pi / 2, math.pi * self._phi_golden, math.pi, 2 * math.pi],
                "zz": [math.pi, math.pi / 2, math.pi * self._phi_golden],
            },
            "C": {
                "alpha": [math.pi / 4, math.pi, math.pi / 2, 2 * math.pi, math.pi * self._phi_golden],
                "beta": [math.pi / 2, math.pi, math.pi / 4, math.pi * self._phi_golden, 2 * math.pi],
                "zz": [math.pi * self._phi_golden, math.pi, math.pi / 2],
            },
        }
        if self.schedule not in self._lambda_schedules:
            self.schedule = "B"

        # lazily initialized caches dependent on input dimension
        self._input_dim: Optional[int] = None
        self._F_eff: Optional[int] = None
        self._L_eff: Optional[int] = None
        self._proj_P: Optional[np.ndarray] = None  # shape (F_eff, D)
        self._BF: Optional[np.ndarray] = None  # shape (F_eff, F_eff)

    # ---------- helpers ----------
    @staticmethod
    def _dct_ortho_matrix(n: int) -> np.ndarray:
        """Return the n x n orthonormal DCT-II matrix (rows k=0..n-1).
        X_k = c_k * sum_{t} x_t * cos(pi/n * (t + 0.5) * k), c_0=sqrt(1/n), c_k>0=sqrt(2/n).
        """
        M = np.zeros((n, n), dtype=float)
        factor = math.pi / n
        c0 = math.sqrt(1.0 / n)
        ck = math.sqrt(2.0 / n)
        for k in range(n):
            c = c0 if k == 0 else ck
            for t in range(n):
                M[k, t] = c * math.cos(factor * (t + 0.5) * k)
        return M

    @staticmethod
    def _dct_rows_skip_dc(D: int, F_eff: int) -> np.ndarray:
        """Return an F_eff x D orthonormal matrix of DCT-II rows k=1..F_eff (skip DC)."""
        # Build full DCT-II basis for length D, then take rows 1..F_eff
        M = LZZRFMv3FeatureMap._dct_ortho_matrix(D)
        # rows 1..F_eff correspond to frequencies k=1..F_eff
        return M[1 : 1 + F_eff, :]

    def _ensure_bases(self, D: int) -> None:
        """Ensure projection (P) and encoding basis (BF) are initialized for input dim D."""
        if self._input_dim == D and self._proj_P is not None and self._BF is not None:
            return
        self._input_dim = D
        F_eff = min(self.F, max(1, D - 1))  # ensure available DCT rows skipping DC
        self._F_eff = F_eff
        # compute layers if not explicitly set by user
        if self.user_layers is None:
            self._L_eff = max(1, math.ceil(F_eff / (3 * self.n_qubits)))
        else:
            self._L_eff = max(1, int(self.user_layers))
        # projection from R^D to R^{F_eff}
        self._proj_P = self._dct_rows_skip_dc(D, F_eff)  # shape (F_eff, D)
        # encoding orthonormal basis on R^{F_eff} (rows B_k)
        self._BF = self._dct_ortho_matrix(F_eff)  # shape (F_eff, F_eff)

    def _sigma_for_slot(self, s: int) -> float:
        if self.sign_pattern == "alternate":
            return 1.0 if (s % 2 == 0) else -1.0
        # default: flip sign every full cycle of F_eff rows
        F_eff = int(self._F_eff)
        return 1.0 if ((s // F_eff) % 2 == 0) else -1.0

    def _lambda_for_slot(self, s: int, kind: str) -> float:
        seq = self._lambda_schedules[self.schedule][kind]
        return float(seq[s % len(seq)])

    def _angle_from_slot(self, s: int, kind: str, y: np.ndarray) -> float:
        # a_s = sigma_s * B_{r(s)} where r(s) cycles through 0..F_eff-1
        F_eff = int(self._F_eff)
        r = s % F_eff
        sigma = self._sigma_for_slot(s)
        a = sigma * self._BF[r, :]  # shape (F_eff,)
        lam = self._lambda_for_slot(s, kind)
        return self.encode_scale * lam * float(a @ y)

    def _layer_edges(self, layer: int) -> Tuple[Tuple[int, int], ...]:
        Q = self.n_qubits
        if not self.ring_rotate:
            return tuple((i, (i + 1) % Q) for i in range(Q))
        # rotate start index per layer for deterministic alternation
        return tuple(((i + layer) % Q, (i + layer + 1) % Q) for i in range(Q))

    # ---------- main circuit ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (D,).
        """
        # initialize projection and encoding bases lazily
        x = np.asarray(x, dtype=float).ravel()
        D = x.size
        self._ensure_bases(D)
        F_eff = int(self._F_eff)
        L_eff = int(self._L_eff)
        Q = self.n_qubits

        # deterministic projection to F_eff using DCT-II rows (skip DC)
        # y in R^{F_eff}
        y = self._proj_P @ x  # shape (F_eff,)

        # total slots per layer
        slots_per_layer = 3 * Q

        for l in range(L_eff):
            # 1) Hadamards
            for q in range(Q):
                qml.H(wires=q)

            # 2) Single-qubit encodings RZ then RX
            base = l * slots_per_layer
            # alpha angles
            for q in range(Q):
                s_idx = base + q
                alpha = self._angle_from_slot(s_idx, kind="alpha", y=y)
                qml.RZ(phi=alpha, wires=q)
            # beta angles
            for q in range(Q):
                s_idx = base + Q + q
                beta = self._angle_from_slot(s_idx, kind="beta", y=y)
                qml.RX(phi=beta, wires=q)

            # 3) ZZ entanglers on ring
            edges = self._layer_edges(l)
            for e, (i, j) in enumerate(edges):
                s_idx = base + 2 * Q + e
                theta = self._angle_from_slot(s_idx, kind="zz", y=y)
                qml.IsingZZ(phi=theta, wires=[i, j])
