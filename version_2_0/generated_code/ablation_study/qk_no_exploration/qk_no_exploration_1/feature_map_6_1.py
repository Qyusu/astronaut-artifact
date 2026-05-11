import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml


class TriStrideHMixCPBESF(BaseFeatureMap):
    """TriStride-HMix-CPB-ESF feature map.

    Deterministic, device-agnostic circuit using tri-axis re-uploading, block-Hadamard
    mixing in feature space, staggered ZZ entanglers, and a reversible micro-bus phase.

    Args:
        n_qubits (int): number of qubits
        rho (float, optional): depth scaling factor for number of layers. Defaults to 1.5.
        theta0 (float, optional): base ZZ entangler strength. Defaults to np.pi/32.
        beta0 (float, optional): micro-bus phase strength. Defaults to 0.12*np.pi.
        lam (float, optional): axis mixing coefficient for RX/RY. Defaults to 0.38.
        epsilon (float, optional): small codebook perturbation. Defaults to 1e-3.
        phi_amp (float, optional): global scaling for ZZ entanglers. Defaults to 1.0.
        n_cap (int | None, optional): cap for effective qubits in layer count formula.
            If None, defaults to 16 as a conservative, high-performing setting. Defaults to None.
    """

    # constants for feature-space size and Latin mapping
    _N_TOTAL: int = 80
    _N64: int = 64
    _N16: int = 16
    _ALPHA_Q: int = 13  # coprime to 80
    _ALPHA_L: int = 37  # coprime to 80
    _AXIS_ORDER = ("Z", "X", "Y")
    _AXIS_OFFSETS = {"Z": 0, "X": 27, "Y": 53}  # distinct, spread offsets mod 80
    _DELTA_LIST = (1, 2, 4, 8, 16)

    def __init__(
        self,
        n_qubits: int,
        rho: float = 1.5,
        theta0: float = float(np.pi / 32),
        beta0: float = float(0.12 * np.pi),
        lam: float = 0.38,
        epsilon: float = 1e-3,
        phi_amp: float = 1.0,
        n_cap: int | None = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.rho: float = float(rho)
        self.theta0: float = float(theta0)
        self.beta0: float = float(beta0)
        self.lam: float = float(lam)
        self.epsilon: float = float(epsilon)
        self.phi_amp: float = float(phi_amp)

        # effective qubit cap for depth computation
        self.n_cap: int = int(n_cap) if n_cap is not None else 16
        n_eff = max(min(self.n_qubits, self.n_cap), 1)
        # number of layers
        self.L: int = int(math.ceil(self.rho * self._N_TOTAL / (3 * n_eff)))

        # deterministic gamma_j for perturbations
        sqrt5 = math.sqrt(5.0)
        self._gamma: np.ndarray = np.array(
            [math.modf((j + 1) * sqrt5)[0] for j in range(self._N_TOTAL)], dtype=float
        )

        # precompute diagonal D_epsilon = diag(1 + epsilon * gamma_j)
        self._D_eps: np.ndarray = 1.0 + self.epsilon * self._gamma

        # bus wire set B(n) in 0-based wires, duplicates removed, sorted
        b = min(3, self.n_qubits)
        B = [0, math.floor(self.n_qubits / 3), math.floor(2 * self.n_qubits / 3)]
        B = sorted(dict.fromkeys([min(max(0, w), self.n_qubits - 1) for w in B]))
        self._bus_wires: list[int] = B[:b]

    # --------------------------- internal helpers ---------------------------
    @staticmethod
    def _fwht(vec: np.ndarray) -> np.ndarray:
        """Fast Walsh-Hadamard transform (unnormalized). Length must be power of two."""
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
        """Return row 'idx' of Sylvester-Hadamard matrix H_m (m is power of two), entries in {+1,-1}."""
        out = np.empty(m, dtype=float)
        for k in range(m):
            # entry = (-1)^{popcount(idx & k)}
            v = idx & k
            # count bits parity
            parity = 0
            while v:
                parity ^= 1
                v &= v - 1
            out[k] = -1.0 if parity else 1.0
        return out

    def _apply_block_hadamard80(self, x: np.ndarray) -> np.ndarray:
        """Apply H_64 ⊕ H_16 to x (length 80) and normalize each block by 1/sqrt(size)."""
        x64 = self._fwht(x[: self._N64]) / math.sqrt(self._N64)
        x16 = self._fwht(x[self._N64 :]) / math.sqrt(self._N16)
        return np.concatenate([x64, x16])

    def _mix_Q_l(self, x: np.ndarray, l: int) -> np.ndarray:
        """Compute y_l = Q_l x with Q_l = D_l P_l (H64⊕H16) P'_l D'_l.
        Deterministic sign flips and cyclic permutations.
        """
        # D'_l: sign flips based on (j+1)*(l+1)
        signs1 = np.where(((np.arange(self._N_TOTAL) + 1) * (l + 1)) % 2 == 0, 1.0, -1.0)
        v = x * signs1
        # P'_l: roll by shift1
        shift1 = (11 * l) % self._N_TOTAL
        v = np.roll(v, shift1)
        # (H64 ⊕ H16)
        v = self._apply_block_hadamard80(v)
        # P_l: roll by shift2
        shift2 = (7 * l) % self._N_TOTAL
        v = np.roll(v, shift2)
        # D_l: another deterministic sign flip
        signs2 = np.where(((np.arange(self._N_TOTAL) + 1 + 3 * l) % 2) == 0, 1.0, -1.0)
        v = v * signs2
        return v

    def _code_row_vector(self, l: int, axis: str, r_idx: int) -> np.ndarray:
        """Construct C'_l row r as a deterministic ±1 vector with small diagonal perturbation and
        simple row-wise sign and permutation.
        """
        r64 = r_idx % self._N64
        r16 = r_idx % self._N16
        base64 = self._hadamard_row(self._N64, r64)
        base16 = self._hadamard_row(self._N16, r16)
        base = np.concatenate([base64, base16])
        # apply D_epsilon
        w = base * self._D_eps
        # row-wise sign (depends on l and axis)
        axis_k = {"Z": 0, "X": 1, "Y": 2}[axis]
        signs_row = np.where(
            (((np.arange(self._N_TOTAL) + 1) * (l + 1 + axis_k)) % 2) == 0, 1.0, -1.0
        )
        w = w * signs_row
        # P_row: axis-dependent roll
        s_row = (3 * l + self._AXIS_OFFSETS[axis]) % self._N_TOTAL
        w = np.roll(w, s_row)
        return w

    def _latin_r(self, l: int, q: int, axis: str) -> int:
        """Low-collision Latin-style mapping for slot index r in [0,79]."""
        return int((self._ALPHA_Q * q + self._ALPHA_L * l + self._AXIS_OFFSETS[axis]) % self._N_TOTAL)

    def _bus_vector(self, l: int) -> np.ndarray:
        """Dense deterministic vector v_l used for the micro-bus phase, normalized by sqrt(80)."""
        r64 = (5 * l + 1) % self._N64
        r16 = (3 * l + 1) % self._N16
        v = np.concatenate([self._hadamard_row(self._N64, r64), self._hadamard_row(self._N16, r16)])
        v = v * self._D_eps
        return v / math.sqrt(self._N_TOTAL)

    def _apply_bus(self, x: np.ndarray, l: int) -> None:
        """Apply reversible micro-bus phase: GHZ chain if n>=3 else broadcast RZ on bus wires."""
        if len(self._bus_wires) == 0:
            return
        v_l = self._bus_vector(l)
        phi = float(self.beta0 * float(np.dot(v_l, x)))
        if self.n_qubits >= 3 and len(self._bus_wires) >= 3:
            chain = self._bus_wires
            b1 = chain[0]
            qml.Hadamard(wires=b1)
            for i in range(1, len(chain)):
                qml.CZ(wires=[chain[i - 1], chain[i]])
            qml.RZ(phi=phi, wires=b1)
            for i in reversed(range(1, len(chain))):
                qml.CZ(wires=[chain[i - 1], chain[i]])
            qml.Hadamard(wires=b1)
        else:
            for w in self._bus_wires:
                qml.RZ(phi=phi, wires=w)

    # --------------------------- circuit builder ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # guard input
        if x is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._N_TOTAL:
            # If not length-80, pad or truncate deterministically (safety for unforeseen inputs)
            if x.shape[0] > self._N_TOTAL:
                x = x[: self._N_TOTAL]
            else:
                pad = np.zeros(self._N_TOTAL, dtype=float)
                pad[: x.shape[0]] = x
                x = pad

        # axis coefficients for re-uploading
        c_axis = {"Z": 1.0, "X": self.lam, "Y": (1.0 - self.lam)}

        for l in range(self.L):
            # feature mixing per layer
            y_l = self._mix_Q_l(x, l)

            # reversible micro-bus injection (uncomputed)
            self._apply_bus(x, l)

            # single-qubit re-uploads: RZ -> RX -> RY
            for q in range(self.n_qubits):
                for axis in self._AXIS_ORDER:
                    r_idx = self._latin_r(l, q, axis)
                    w_row = self._code_row_vector(l, axis, r_idx)
                    theta = float(c_axis[axis] * (np.dot(w_row, y_l) / math.sqrt(self._N_TOTAL)))
                    if axis == "Z":
                        qml.RZ(phi=theta, wires=q)
                    elif axis == "X":
                        qml.RX(phi=theta, wires=q)
                    else:  # "Y"
                        qml.RY(phi=theta, wires=q)

            # entangling layer: edge-staggered RY(pi/2) conjugation + sparse ZZ ring
            # staggered frames F_l
            zeta = l % 2
            for i in range(self.n_qubits):
                if ((i + zeta) % 2) == 1:
                    qml.RY(phi=math.pi / 2.0, wires=i)

            # dyadic offset
            if self.n_qubits >= 2:
                Delta_raw = self._DELTA_LIST[l % len(self._DELTA_LIST)]
                Delta = Delta_raw % self.n_qubits
                if Delta != 0:
                    phi_edge = float(2.0 * (self.theta0 * self.phi_amp / math.sqrt(1.0 + Delta_raw)))
                    # unique edges only (q -> (q+Delta) mod n)
                    for q in range(self.n_qubits):
                        t = (q + Delta) % self.n_qubits
                        if q < t:
                            qml.IsingZZ(phi=phi_edge, wires=[q, t])

            # undo frames F_l^dagger
            for i in range(self.n_qubits):
                if ((i + zeta) % 2) == 1:
                    qml.RY(phi=-math.pi / 2.0, wires=i)
