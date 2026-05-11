import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class DAXCENSIV3FeatureMap(BaseFeatureMap):
    """DAX-CE-NSI v3 feature map (DCT multi-scale upload + sparse NSI injections with light-cone limits).

    Args:
        BaseFeatureMap (_type_): base feature map class

    Example:
    """

    def __init__(self, n_qubits: int, depth: int = 6, enable_e2: bool = True, nsi_rows_per_layer: int | None = None, delta: float | None = None) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            depth (int, optional): number of layers. Defaults to 6.
            enable_e2 (bool, optional): enable sparse extra entanglers on even layers. Defaults to True.
            nsi_rows_per_layer (int | None, optional): number of NSI injected rows per layer; if None, set deterministically based on n_qubits. Defaults to None.
            delta (float | None, optional): global NSI scalar factor (radians). If None, a safe per-layer auto-calibrated value is used. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.enable_e2: bool = bool(enable_e2)
        # NSI configuration
        self.nsi_rows_per_layer: int = int(nsi_rows_per_layer) if nsi_rows_per_layer is not None else (3 if n_qubits >= 3 else max(1, n_qubits))
        self.delta: float | None = delta  # if None, auto-calibrate per layer from x
        # encoding strengths (non-trainable, tuned for expressivity without saturation)
        self.alpha_y: float = 0.55 * np.pi  # RY upload
        self.gamma: float = 0.45 * np.pi    # RX auxiliary upload
        self.beta_D: float = 0.60 * np.pi   # forward-difference-like channel
        self.beta_L: float = 0.55 * np.pi   # Laplacian-like channel
        self.beta_G: float = 0.65 * np.pi   # smoothed-gradient-like channel
        # NSI specific
        self.delta_target_angle: float = 0.30  # target 95th-percentile NSI angle (rad) for auto-calibration
        self.delta_max: float = 0.45 * np.pi   # global hard cap on NSI angles
        # scheduling and limits
        self.clip_val: float = 0.90 * np.pi
        self.scales: Tuple[int, ...] = (1, 2, 4)
        self.R: int = 1  # radius for entanglers (nearest neighbor under permutation)
        # deterministic permutation base (coprime shift generator)
        self.r0: int = self._smallest_coprime_at_least(2, self.n_qubits)
        # cache for DCT matrices
        self._dct_cache: dict[int, np.ndarray] = {}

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
        if d in self._dct_cache:
            return self._dct_cache[d]
        n = np.arange(d, dtype=float)
        k = np.arange(d, dtype=float)[:, None]
        C = np.cos((np.pi / d) * (n + 0.5) * k)
        alpha = np.sqrt(2.0 / d) * np.ones((d, 1), dtype=float)
        alpha[0, 0] = np.sqrt(1.0 / d)
        B = alpha * C
        self._dct_cache[d] = B
        return B

    def _ml(self, l: int) -> float:
        return float(min(1.0 + 0.12 * l, 1.75))

    def _clip(self, angles: np.ndarray) -> np.ndarray:
        return np.clip(angles, -float(self.clip_val), float(self.clip_val))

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
        tau_map = {"W": 3, "We": 5, "D": 7, "L": 11, "G": 13, "NSI": 17}
        tcode = tau_map.get(tau, 19)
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

    def _twirl_single_pre(self, pat: int, wire: int) -> None:
        if pat == 0:
            qml.Hadamard(wires=wire)
        elif pat == 1:
            qml.RX(phi=float(0.5 * np.pi), wires=wire)
        else:
            qml.RY(phi=float(0.5 * np.pi), wires=wire)

    def _twirl_single_post(self, pat: int, wire: int) -> None:
        if pat == 0:
            qml.Hadamard(wires=wire)
        elif pat == 1:
            qml.RX(phi=float(-0.5 * np.pi), wires=wire)
        else:
            qml.RY(phi=float(-0.5 * np.pi), wires=wire)

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        d = int(x.shape[0])
        n = int(self.n_qubits)
        B = self._dct2_matrix(d)

        for l in range(self.depth):
            m_l = self._ml(l)

            # Base deterministic uploads: W (RY) and W_e (RX)
            idx_W = self._row_indices(n=n, d=d, l=l, s=1, tau="W")
            idx_We = self._row_indices(n=n, d=d, l=l, s=1, tau="We")
            vW = B[idx_W] @ x
            vWe = B[idx_We] @ x
            theta_y = self._clip(self.alpha_y * m_l * vW)
            theta_e = self._clip(self.gamma * m_l * vWe)
            for q in range(n):
                qml.RY(phi=float(theta_y[q]), wires=q)
            for q in range(n):
                qml.RX(phi=float(theta_e[q]), wires=q)

            # Multi-scale channels with axis twirls: D, L, G across scales
            for tau, beta in (("D", self.beta_D), ("L", self.beta_L), ("G", self.beta_G)):
                for scale in self.scales:
                    idx_A = self._row_indices(n=n, d=d, l=l, s=scale, tau=tau)
                    proj = B[idx_A] @ x
                    weights = self._op_weight(indices=idx_A, d=d, s=scale, tau=tau)
                    theta = self._clip(beta * m_l * weights * proj)
                    self._pre_twirl_all(tau)
                    for q in range(n):
                        a = float(theta[q])
                        if a != 0.0:
                            qml.RZ(phi=a, wires=q)
                    self._post_twirl_all(tau)

            # Local entanglers under permutation P_l with R=1 (nearest neighbors)
            perm = self._permute_indices(l=l, n=n)
            for i in range(n - 1):
                qml.CZ(wires=[int(perm[i]), int(perm[i + 1])])

            # NSI injections: sparse rows, small delta; conjugate with local single-qubit basis
            r = int(min(self.nsi_rows_per_layer, n))
            if r > 0:
                # select rows and wires deterministically
                idx_N_full = self._row_indices(n=n, d=d, l=l, s=1, tau="NSI")
                idx_rows = idx_N_full[:r]
                target_wires = [int(perm[k]) for k in range(r)]
                # compute row-normalized (L1) projections
                rows = B[idx_rows]  # (r, d)
                l1 = np.sum(np.abs(rows), axis=1)
                l1[l1 == 0.0] = 1.0
                proj_N = (rows / l1[:, None]) @ x  # (r,)
                # per-layer auto-calibrated delta if not provided
                if self.delta is None:
                    q95 = float(np.quantile(np.abs(m_l * proj_N), 0.95)) if r > 0 else 0.0
                    base = (self.delta_target_angle / max(1e-8, q95)) if q95 > 0 else 0.0
                    delta_l = float(min(base, self.delta_max))
                else:
                    delta_l = float(self.delta)
                # apply NSI rotations with conjugation pattern cycling across rows
                for k in range(r):
                    wire = target_wires[k]
                    pat = (l + k) % 3  # 0: H, 1: RX(pi/2), 2: RY(pi/2)
                    self._twirl_single_pre(pat=pat, wire=wire)
                    angle = self._clip_scalar(delta_l * m_l * float(proj_N[k]))
                    if angle != 0.0:
                        qml.RZ(phi=angle, wires=wire)
                    self._twirl_single_post(pat=pat, wire=wire)

            # Sparse extra entanglers on even layers (E2) with R=1 chords
            if self.enable_e2 and (l % 2 == 0):
                for j in range(0, n - 1, 2):
                    qml.CZ(wires=[int(perm[j]), int(perm[j + 1])])
