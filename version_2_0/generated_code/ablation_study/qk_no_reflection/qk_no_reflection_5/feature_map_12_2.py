import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List


class WQRPSZMBLEGICLFeatureMap(BaseFeatureMap):
    """Walsh-QR RZ with Parity-Split Zero-Mean, Legendre Masks, and Interleaved Chord Layers (WQR-PSZMB-LEG-ICL).

    Dynamic in qubit count. Angles are fixed, linear functions of inputs. No trainable parameters.

    Args:
        n_qubits (int): number of qubits
        repeats (int, optional): repetition multiplier for layers, L = repeats * ceil(80 / n_qubits). Defaults to 1.
        s0 (float, optional): base encoding scale. Defaults to 1.0.
        delta (float, optional): dithering strength across layers. Defaults to 0.35.
        epsilon (float, optional): per-qubit staggering within a layer. Defaults to 0.08.
        use_chord (bool, optional): enable translational chord entanglers on even layers. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        repeats: int = 1,
        s0: float = 1.0,
        delta: float = 0.35,
        epsilon: float = 0.08,
        use_chord: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.repeats: int = max(1, int(repeats))
        self.s0: float = float(s0)
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.use_chord: bool = bool(use_chord)

        # fixed constants
        self.n_features: int = 80
        self.tau: float = (math.sqrt(5.0) - 1.0) / 2.0
        # Correct IsingZZ mapping: IsingZZ(phi) = exp(-i * phi/2 * ZZ)
        # Target e^{i * zeta ZZ} => phi = -2*zeta
        self.phi_ring: float = -math.pi / 2.0   # zeta = pi/4
        self.phi_chord: float = -math.pi / 3.0  # zeta_c = pi/6
        self.prime_legendre: int = 83

        # Precomputations
        self._P: np.ndarray = self._build_walsh_qr_bank(self.n_features)  # 80x80 orthonormal bank
        self._U80: List[int] = [a for a in range(1, self.n_features) if math.gcd(a, self.n_features) == 1]
        self._legendre_mask_base: np.ndarray = self._build_legendre_mask(self.prime_legendre)

    # -------------------- helpers --------------------
    @staticmethod
    def _fract(x: float) -> float:
        return x - math.floor(x)

    def _build_legendre_mask(self, p: int) -> np.ndarray:
        # m[0] = +1; m[a] = Legendre symbol (a/p) in {+1,-1} via Euler's criterion
        m = np.empty(p, dtype=np.int8)
        m[0] = 1
        for a in range(1, p):
            v = pow(a, (p - 1) // 2, p)
            m[a] = 1 if v == 1 else -1
        return m

    def _build_walsh_qr_bank(self, dim: int) -> np.ndarray:
        # Build Sylvester-Hadamard of size 128, sequency-ordered by Gray code Hamming weight
        size = 1
        H = np.array([[1.0]], dtype=np.float64)
        while size < 128:
            H = np.block([[H, H], [H, -H]])
            size *= 2
        idx = np.arange(size, dtype=np.int64)
        gray = idx ^ (idx >> 1)
        # popcount via bit-count in Python 3.8+ fallback
        pop = np.fromiter((int(bin(int(g)).count("1")) for g in gray), count=size, dtype=np.int64)
        order = np.argsort(pop, kind="stable")
        H = (H[order, :] / math.sqrt(size)).astype(np.float64)
        seed = H[:dim, :dim].copy()
        Qm, Rm = np.linalg.qr(seed)
        d = np.sign(np.diag(Rm))
        d[d == 0] = 1.0
        P = Qm @ np.diag(d)
        return P.astype(np.float64, copy=False)

    def _legendre_layer_mask(self, layer: int) -> np.ndarray:
        shift = int(math.floor(self.prime_legendre * self._fract(self.tau * layer))) % self.prime_legendre
        m = np.roll(self._legendre_mask_base, shift)
        return m[: self.n_features].astype(np.float64)

    def _affine_row_index(self, q: int, layer: int) -> int:
        frac = self._fract(self.tau * layer)
        a_l = self._U80[int(math.floor(len(self._U80) * frac)) % len(self._U80)]
        b_l = int(math.floor(self.n_features * frac)) % self.n_features
        idx = (layer * self.n_qubits + a_l * q + b_l) % self.n_features
        return idx

    def _per_qubit_scale(self, q: int, layer: int) -> float:
        f_layer = 2.0 * self._fract(self.tau * layer) - 1.0
        f_qubit = 2.0 * self._fract(self.tau * (layer + q / max(1, self.n_qubits))) - 1.0
        return self.s0 * (1.0 + self.delta * f_layer + self.epsilon * f_qubit)

    def _chord_distance(self, layer: int) -> int:
        Q = self.n_qubits
        candidates = [d for d in range(2, max(2, Q)) if math.gcd(d, Q) == 1]
        if not candidates:
            return 0
        d = candidates[int(math.floor(len(candidates) * self._fract(self.tau * layer))) % len(candidates)]
        return d

    # -------------------- main feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the WQR-PSZMB-LEG-ICL feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input of shape ({self.n_features},), got {x.shape}.")

        x_tilde = x.astype(np.float64, copy=False) - 0.5
        base_layers = int(math.ceil(self.n_features / max(1, self.n_qubits)))
        L = self.repeats * base_layers
        wires = list(range(self.n_qubits))

        for ell in range(L):
            # Pre-H layer
            for q in wires:
                qml.Hadamard(wires=q)

            # Legendre mask and projection through Walsh-QR
            chi = self._legendre_layer_mask(layer=ell)
            v = chi * x_tilde
            y = self._P @ v  # length 80

            # Base phases per qubit
            thetas = np.empty(self.n_qubits, dtype=np.float64)
            for q in wires:
                idx = self._affine_row_index(q=q, layer=ell)
                s_lq = self._per_qubit_scale(q=q, layer=ell)
                thetas[q] = 2.0 * math.pi * s_lq * float(y[idx])

            # Parity-split zero-mean balancing
            evens = np.arange(0, self.n_qubits, 2)
            odds = np.arange(1, self.n_qubits, 2)
            mu_even = float(np.mean(thetas[evens])) if evens.size > 0 else 0.0
            mu_odd = float(np.mean(thetas[odds])) if odds.size > 0 else 0.0
            thetas_bal = thetas.copy()
            if evens.size > 0:
                thetas_bal[evens] -= mu_even
            if odds.size > 0:
                thetas_bal[odds] -= mu_odd

            # Apply RZ encodings
            for q in wires:
                qml.RZ(phi=float(thetas_bal[q]), wires=q)

            # ZZ ring every layer
            if self.n_qubits >= 2:
                for q in wires:
                    q_next = (q + 1) % self.n_qubits
                    qml.IsingZZ(phi=self.phi_ring, wires=[q, q_next])

            # Interleaved chord only on even layers
            if self.use_chord and (ell % 2 == 0) and self.n_qubits >= 3:
                d = self._chord_distance(layer=ell)
                if d > 0:
                    for q in wires:
                        q2 = (q + d) % self.n_qubits
                        if q < q2:
                            qml.IsingZZ(phi=self.phi_chord, wires=[q, q2])

            # RX mixer
            for q in wires:
                qml.RX(phi=math.pi / 2.0, wires=q)
