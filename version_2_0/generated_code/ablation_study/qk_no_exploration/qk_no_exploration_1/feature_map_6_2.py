import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml


class TriStrideHMixCPE2F(BaseFeatureMap):
    """TriStride-HMix-CP-E2F v1.2 — Hybrid-Coherence & Deterministic-Router No-Bus Map.

    Deterministic, device-agnostic feature map with:
      - Tri-axis re-uploading (RZ->RX->RY) using linear projections of a fast-mixed feature vector.
      - Block-Hadamard mixers in feature space (H_64 ⊕ H_16) with deterministic sign/permutation frames.
      - Dyadic ZZ entanglers conjugated by staggered RY(π/2) frames.
      - Deterministic augmentation (E2F) of entanglers via prime offsets on a layer subset.

    Args:
        n_qubits (int): number of qubits
        rho (float, optional): depth scaling factor for layer count. Defaults to 1.8 (≈5 layers at n=10).
        theta0 (float, optional): base ZZ strength (before IsingZZ conversion). Defaults to pi/32.
        lam (float, optional): axis-mixing coefficient for RX/RY vs RZ. Defaults to 0.38.
        epsilon (float, optional): small column perturbation for code rows. Defaults to 1e-3.
        eta (float, optional): fraction of layers with one extra augmented ZZ edge. Defaults to 0.20.
        augment (bool, optional): enable deterministic entangler augmentation. Defaults to True.
        n_cap (int | None, optional): cap for effective n in depth formula. Defaults to 16 when None.
    """

    # constants for feature space
    _N_TOTAL: int = 80
    _N64: int = 64
    _N16: int = 16

    # Latin-style mapping constants (coprime to 80)
    _ALPHA_Q: int = 13
    _ALPHA_L: int = 37
    _AXES = ("Z", "X", "Y")
    _AXIS_OFFSETS = {"Z": 0, "X": 29, "Y": 53}

    # dyadic base offsets and prime-augmented pool
    _DELTA_BASE = (1, 2, 4, 8)
    _DELTA_POOL_AUG = (1, 2, 3, 4, 5, 7)

    def __init__(
        self,
        n_qubits: int,
        rho: float = 1.8,
        theta0: float = float(np.pi / 32.0),
        lam: float = 0.38,
        epsilon: float = 1e-3,
        eta: float = 0.20,
        augment: bool = True,
        n_cap: int | None = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.rho: float = float(rho)
        self.theta0: float = float(theta0)
        self.lam: float = float(lam)
        self.epsilon: float = float(epsilon)
        self.eta: float = float(max(0.0, min(eta, 0.4)))
        self.augment: bool = bool(augment)
        self.n_cap: int = int(n_cap) if n_cap is not None else 16

        # effective depth and layer count
        n_eff = max(min(self.n_qubits, self.n_cap), 1)
        self.L: int = int(math.ceil(self.rho * self._N_TOTAL / (3 * n_eff)))

        # deterministic perturbation vector for columns
        sqrt5 = math.sqrt(5.0)
        self._gamma: np.ndarray = np.array(
            [math.modf((j + 1) * sqrt5)[0] for j in range(self._N_TOTAL)], dtype=float
        )
        self._D_eps: np.ndarray = 1.0 + self.epsilon * self._gamma

    # --------------------------- classical helpers ---------------------------
    @staticmethod
    def _fwht(vec: np.ndarray) -> np.ndarray:
        """Fast Walsh-Hadamard transform (unnormalized), length must be power of two."""
        a = vec.copy()
        n = a.shape[0]
        h = 1
        while h < n:
            for i in range(0, n, h * 2):
                j_end = i + h
                for j in range(i, j_end):
                    x = a[j]
                    y = a[j + h]
                    a[j] = x + y
                    a[j + h] = x - y
            h *= 2
        return a

    @staticmethod
    def _hadamard_row(m: int, idx: int) -> np.ndarray:
        """Return row 'idx' of Sylvester-Hadamard H_m (m is power of two), entries in {+1,-1}."""
        out = np.empty(m, dtype=float)
        for k in range(m):
            v = idx & k
            parity = 0
            while v:
                parity ^= 1
                v &= v - 1
            out[k] = -1.0 if parity else 1.0
        return out

    def _apply_block_hadamard80(self, x: np.ndarray) -> np.ndarray:
        """Apply H_64 ⊕ H_16 to x (length 80) with 1/sqrt(size) normalization per block."""
        x64 = self._fwht(x[: self._N64]) / math.sqrt(self._N64)
        x16 = self._fwht(x[self._N64 :]) / math.sqrt(self._N16)
        return np.concatenate([x64, x16])

    def _mix_Q_l(self, x: np.ndarray, l: int) -> np.ndarray:
        """y_l = Q_l x with deterministic sign/permutation frames around (H64 ⊕ H16)."""
        signs1 = np.where(((np.arange(self._N_TOTAL) + 1) * (l + 1)) % 2 == 0, 1.0, -1.0)
        v = x * signs1
        v = np.roll(v, (11 * l) % self._N_TOTAL)
        v = self._apply_block_hadamard80(v)
        v = np.roll(v, (7 * l) % self._N_TOTAL)
        signs2 = np.where(((np.arange(self._N_TOTAL) + 1 + 3 * l) % 2) == 0, 1.0, -1.0)
        v = v * signs2
        return v

    def _latin_r(self, l: int, q: int, axis: str) -> int:
        """Latin-style low-collision index mapping r in [0,79]."""
        return int((self._ALPHA_Q * q + self._ALPHA_L * l + self._AXIS_OFFSETS[axis]) % self._N_TOTAL)

    def _code_row_vector(self, l: int, axis: str, r_idx: int) -> np.ndarray:
        """Deterministic ±1 code row with small column perturbation and axis/layer frames."""
        r64 = r_idx % self._N64
        r16 = r_idx % self._N16
        base = np.concatenate([
            self._hadamard_row(self._N64, r64),
            self._hadamard_row(self._N16, r16),
        ])
        w = base * self._D_eps
        k_axis = {"Z": 0, "X": 1, "Y": 2}[axis]
        signs_row = np.where(
            (((np.arange(self._N_TOTAL) + 1) * (l + 1 + k_axis)) % 2) == 0, 1.0, -1.0
        )
        w = w * signs_row
        roll = (3 * l + self._AXIS_OFFSETS[axis]) % self._N_TOTAL
        return np.roll(w, roll)

    # --------------------------- circuit builder ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._N_TOTAL:
            if x.shape[0] > self._N_TOTAL:
                x = x[: self._N_TOTAL]
            else:
                pad = np.zeros(self._N_TOTAL, dtype=float)
                pad[: x.shape[0]] = x
                x = pad

        # axis coefficients (RZ dominant, RX/RY blended via lam)
        c_axis = {"Z": 1.0, "X": self.lam, "Y": (1.0 - self.lam)}

        for l in range(self.L):
            # classical mixing
            y_l = self._mix_Q_l(x, l)

            # single-qubit re-uploading (Z -> X -> Y)
            for q in range(self.n_qubits):
                for axis in self._AXES:
                    r_idx = self._latin_r(l, q, axis)
                    w_row = self._code_row_vector(l, axis, r_idx)
                    theta = float(c_axis[axis] * (np.dot(w_row, y_l) / math.sqrt(self._N_TOTAL)))
                    if axis == "Z":
                        qml.RZ(phi=theta, wires=q)
                    elif axis == "X":
                        qml.RX(phi=theta, wires=q)
                    else:  # "Y"
                        qml.RY(phi=theta, wires=q)

            # entangling frames F_l (checkerboard RY(pi/2))
            zeta = l % 2
            for i in range(self.n_qubits):
                if ((i + zeta) % 2) == 1:
                    qml.RY(phi=math.pi / 2.0, wires=i)

            # dyadic sparse ZZ ring with layer-dependent offset
            if self.n_qubits >= 2:
                delta_raw = self._DELTA_BASE[l % len(self._DELTA_BASE)]
                Delta = delta_raw % self.n_qubits
                if Delta != 0:
                    # qml.IsingZZ(phi) implements exp(-i phi/2 Z⊗Z), so set phi=2*theta_base
                    theta_base = self.theta0 / math.sqrt(1.0 + float(delta_raw))
                    phi_edge = float(2.0 * theta_base)
                    for q in range(self.n_qubits):
                        t = (q + Delta) % self.n_qubits
                        if q < t:
                            qml.IsingZZ(phi=phi_edge, wires=[q, t])

                # deterministic augmentation (E2F): add one extra ZZ edge on a subset of layers
                if self.augment and self.eta > 0.0 and self.L > 0:
                    T = max(self.L, 5)
                    thresh = int(round(self.eta * T))
                    if ((7 * l + 3) % T) < thresh:
                        # choose extra offset from prime-augmented pool via LCG
                        pool = self._DELTA_POOL_AUG
                        idx = (17 * l + 5) % len(pool)
                        d_extra_raw = pool[idx]
                        d_extra = d_extra_raw % self.n_qubits
                        if d_extra != 0:
                            # stratified assignment of u across layers
                            u = l % self.n_qubits
                            v = (u + d_extra) % self.n_qubits
                            if u != v:
                                phi_extra = float(2.0 * 1.13 * (self.theta0 / math.sqrt(1.0 + float(d_extra_raw))))
                                # keep unique orientation (min,max)
                                a, b = (u, v) if u < v else (v, u)
                                if a != b:
                                    qml.IsingZZ(phi=phi_extra, wires=[a, b])

            # undo frames F_l^dagger
            for i in range(self.n_qubits):
                if ((i + zeta) % 2) == 1:
                    qml.RY(phi=-math.pi / 2.0, wires=i)
