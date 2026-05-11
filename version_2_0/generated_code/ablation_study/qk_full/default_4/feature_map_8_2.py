import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml


class SLDAXAltMaskCPFeatureMap(BaseFeatureMap):
    """SL-DAX-AltMask-CP feature map (rational-dithered, orthonormal banks, deterministic filler).

    - Uses orthonormal banks: W=DCT-II, V=DCT-IV (size 80x80)
    - Rational golden-angle dithers per layer/axis with large prime denominators (>=1009)
    - Alternating sign masks (RS/CH) with cyclic shifts
    - Time-multiplexed mapping over fixed L0=20 layers, scalable to any number of qubits
    - Leftover slots (if L0*Q > 80) use a deterministic orthonormal filler bank (DST-II) to add diversity

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of time-multiplex layers (L0). Default 20.
        amplitude_scale (float, optional): global multiplier on analytic no-wrap scales. Default 1.0.
        entangler_angle (float, optional): ring IsingZZ entangler angle. Default pi/4.
        prime_start (int, optional): starting prime for rational dithers. Default 1009.
    """

    D: int = 80  # PCA dimension

    _MASK_SHIFT_RS: int = 11
    _MASK_SHIFT_CH: int = 23

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 20,
        amplitude_scale: float = 1.0,
        entangler_angle: float = math.pi / 4.0,
        prime_start: int = 1009,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.amplitude_scale: float = float(amplitude_scale)
        self.entangler_angle: float = float(entangler_angle)
        self.prime_start: int = int(prime_start)

        # analytic bound for x_c in [-0.5,0.5]^D
        self._B: float = 0.5 * math.sqrt(self.D)
        self.alpha_z: float = (math.pi / (2.0 * self._B)) * self.amplitude_scale
        self.alpha_y: float = (math.pi / (4.0 * self._B)) * self.amplitude_scale

        # orthonormal banks
        self.W: np.ndarray = self._dct2_basis(self.D)
        self.V: np.ndarray = self._dct4_basis(self.D)
        self.U_fill: np.ndarray = self._dst2_basis(self.D)  # filler, orthonormal and low coherence with W/V

        # layer-wise rational dithers (distinct primes per (layer, axis))
        self.s_z: np.ndarray
        self.s_y: np.ndarray
        self.s_z, self.s_y = self._make_rational_dithers(self.n_layers, self.prime_start)

        # precompute masks base
        self.mask_rs: np.ndarray = self._make_mask_rs(self.D)
        self.mask_ch: np.ndarray = self._make_mask_ch(self.D)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q: int = self.n_qubits
        D: int = self.D
        x_c: np.ndarray = x.astype(float) - 0.5

        for ell in range(self.n_layers):
            # Hadamard spread-in
            for q in range(Q):
                qml.Hadamard(wires=q)

            # layer mask (alternate patterns with cyclic shifts)
            if (ell % 2) == 0:
                base_mask = self.mask_rs
                shift = self._MASK_SHIFT_RS
            else:
                base_mask = self.mask_ch
                shift = self._MASK_SHIFT_CH
            layer_mask = np.roll(base_mask, int(shift * ell))

            sz = float(self.s_z[ell % len(self.s_z)])
            sy = float(self.s_y[ell % len(self.s_y)])

            for q in range(Q):
                s = ell * Q + q  # lexicographic slot index
                if s < D:
                    # primary cover: unique indices 0..79
                    w_row = self.W[s, :]
                    v_row = self.V[s, :]
                else:
                    # deterministic filler: orthonormal bank (DST-II) with offset shuffle
                    s_fill = s - D
                    idx_u_z = s_fill % D
                    idx_u_y = (s_fill * 3 + 17) % D
                    w_row = self.U_fill[idx_u_z, :]
                    v_row = self.U_fill[idx_u_y, :]

                a_z = float(np.dot(w_row * layer_mask, x_c))
                a_y = float(np.dot(v_row * layer_mask, x_c))

                theta_z = 2.0 * self.alpha_z * sz * a_z
                theta_y = 2.0 * self.alpha_y * sy * a_y

                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # entangling ring
            if Q >= 2:
                for i in range(Q - 1):
                    qml.IsingZZ(phi=self.entangler_angle, wires=[i, i + 1])
                qml.IsingZZ(phi=self.entangler_angle, wires=[Q - 1, 0])

            # light mixer
            for q in range(Q):
                qml.S(wires=q)

    # ----------------------------- helpers -----------------------------
    @staticmethod
    def _dct2_basis(N: int) -> np.ndarray:
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        c = np.sqrt(2.0 / N) * np.ones((N, 1), dtype=float)
        c[0, 0] = np.sqrt(1.0 / N)
        mat = np.cos((math.pi / N) * (n + 0.5) * k)
        return c * mat

    @staticmethod
    def _dct4_basis(N: int) -> np.ndarray:
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        scale = math.sqrt(2.0 / N)
        mat = np.cos((math.pi / N) * (n + 0.5) * (k + 0.5))
        return scale * mat

    @staticmethod
    def _dst2_basis(N: int) -> np.ndarray:
        # Orthonormal DST-II
        n = np.arange(N, dtype=float)
        k = np.arange(1, N + 1, dtype=float)[:, None]
        scale = math.sqrt(2.0 / (N + 1))
        mat = np.sin((math.pi / (N + 1)) * k * (n + 1.0))
        return scale * mat

    @staticmethod
    def _make_mask_rs(N: int) -> np.ndarray:
        return np.where((np.arange(N) % 2) == 0, 1.0, -1.0)

    @staticmethod
    def _make_mask_ch(N: int) -> np.ndarray:
        base = np.array([1.0, 1.0, -1.0, -1.0], dtype=float)
        reps = int(math.ceil(N / 4.0))
        return np.tile(base, reps)[:N]

    def _make_rational_dithers(self, L: int, prime_start: int) -> tuple[np.ndarray, np.ndarray]:
        # Generate 2*L distinct primes >= prime_start
        primes = []
        n = max(2, prime_start)
        while len(primes) < 2 * L:
            if self._is_prime(n):
                primes.append(n)
            n += 1
        tau = (math.sqrt(5.0) - 1.0) / 2.0
        s_z = np.zeros(L, dtype=float)
        s_y = np.zeros(L, dtype=float)
        for ell in range(L):
            qz = primes[2 * ell]
            qy = primes[2 * ell + 1]
            pz = int(round(qz * tau))
            py = int(round(qy * tau))
            s_z[ell] = (pz % qz) / float(qz)
            s_y[ell] = (py % qy) / float(qy)
        return s_z, s_y

    @staticmethod
    def _is_prime(x: int) -> bool:
        if x < 2:
            return False
        if x % 2 == 0:
            return x == 2
        r = int(math.sqrt(x))
        f = 3
        while f <= r:
            if x % f == 0:
                return False
            f += 2
        return True
