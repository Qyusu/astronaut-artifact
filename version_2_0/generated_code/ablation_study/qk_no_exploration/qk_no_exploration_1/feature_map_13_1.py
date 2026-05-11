import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class XORTriadDCTDyadicFeatureMap(BaseFeatureMap):
    """XOR-Triad H/DCT + EC3-Tilt Dyadics feature map.

    - Coverage-guaranteed re-upload: splits the D-dimensional input across layers so every feature is encoded.
    - Alternating mixers: even layers apply Hadamards on all wires; odd layers use a DCT on the classical block before encoding.
    - EC3 triad tilts: per-wire RZ/RY/RX triad with axis weights.
    - Hybrid dyadic entanglers: per layer use local (Δ=1) and multiscale (Δ=2^t) ZZ interactions with 3-color scheduling.
    - Slow GHZ micro-bus: shallow bus around an RZ phase informed by the current block.

    Args:
        n_qubits (int): number of qubits.
        num_covers (int, optional): number of full coverage passes (re-uploads). Defaults to 2.
        encoding_scale (float, optional): global scale for single-qubit encoding angles. Defaults to 0.9*pi.
        axis_weights (Tuple[float, float, float], optional): relative weights for (Z, Y, X) axes. Defaults to (1.0, 0.85, 0.7).
        entangler_scale_local (float, optional): base scale for local ZZ entanglers (Δ=1). Defaults to 0.35*pi.
        entangler_scale_high (float, optional): base scale for high-range ZZ entanglers (Δ=2^t). Defaults to 0.25*pi.
        bus_scale (float, optional): scale for the GHZ micro-bus RZ phase. Defaults to 0.2*pi.
        use_dct (bool, optional): enable classical DCT pre-mixing on odd layers. Defaults to True.
        hadamard_mix (bool, optional): apply all-wire Hadamards on even layers. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        num_covers: int = 2,
        encoding_scale: float = 0.9 * np.pi,
        axis_weights: Tuple[float, float, float] = (1.0, 0.85, 0.7),
        entangler_scale_local: float = 0.35 * np.pi,
        entangler_scale_high: float = 0.25 * np.pi,
        bus_scale: float = 0.2 * np.pi,
        use_dct: bool = True,
        hadamard_mix: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.num_covers: int = max(1, int(num_covers))
        self.encoding_scale: float = float(encoding_scale)
        self.axis_weights: Tuple[float, float, float] = tuple(axis_weights)
        self.entangler_scale_local: float = float(entangler_scale_local)
        self.entangler_scale_high: float = float(entangler_scale_high)
        self.bus_scale: float = float(bus_scale)
        self.use_dct: bool = bool(use_dct)
        self.hadamard_mix: bool = bool(hadamard_mix)

        # derived single-qubit axis coefficients
        self.c_z: float = self.encoding_scale * self.axis_weights[0]
        self.c_y: float = self.encoding_scale * self.axis_weights[1]
        self.c_x: float = self.encoding_scale * self.axis_weights[2]

        # fixed internal safety/normalization targets
        self._target_max_angle: float = 0.4 * np.pi  # keeps rotations in small-angle regime
        self._entangler_max_angle: float = 0.25 * np.pi
        # self._perm_seed_const is provided by the read-only property below

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Validate and center input
        x = np.asarray(x, dtype=float)
        D: int = int(x.size)
        xbar: np.ndarray = x - 0.5  # center to [-0.5, 0.5]

        n: int = self.n_qubits
        if n <= 0:
            return

        # Coverage scheduling: split features into blocks of size n_qubits
        L_cover: int = int(np.ceil(D / max(1, n)))
        total_layers: int = L_cover * self.num_covers

        # Precompute log2 cycling length for high-range dyadic entanglers
        max_exp = int(np.floor(np.log2(max(2, n // 2))))
        max_exp = max(1, max_exp)

        for layer in range(total_layers):
            cover_idx = layer % L_cover
            start = cover_idx * n
            end = min(start + n, D)

            block = np.zeros(n, dtype=float)
            if end > start:
                block[: end - start] = xbar[start:end]

            # Classical pre-mixer: DCT-II on odd layers if enabled
            if self.use_dct and (layer % 2 == 1):
                y = self._dct2_ortho(block)
            else:
                y = block

            # Data-adaptive angle scaling to keep all single-qubit angles <= target
            max_coef = max(self.c_z, self.c_y, self.c_x)
            ymax = float(np.max(np.abs(y))) if y.size > 0 else 0.0
            if ymax > 0 and max_coef > 0:
                s_ang = min(1.0, self._target_max_angle / (max_coef * ymax))
            else:
                s_ang = 0.0

            # Deterministic per-layer permutation of features to wires
            perm = self._permute_indices(n=n, salt=layer + 1)
            y_perm = y[perm]

            # Optional Hadamard mixing on even layers
            if self.hadamard_mix and (layer % 2 == 0):
                for q in range(n):
                    qml.Hadamard(wires=q)

            # EC3 triad tilts: RZ, RY, RX per wire
            for q in range(n):
                v = float(y_perm[q])
                if v == 0.0:
                    continue
                qml.RZ(phi=self.c_z * v * s_ang, wires=q)
                qml.RY(phi=self.c_y * v * s_ang, wires=q)
                qml.RX(phi=self.c_x * v * s_ang, wires=q)

            # GHZ micro-bus (shallow, data-driven phase)
            if n >= 3 and self.bus_scale != 0.0:
                b0 = 0
                b1 = n // 3
                b2 = (2 * n) // 3
                qml.CZ(wires=[b0, b1])
                qml.CZ(wires=[b0, b2])
                qml.Hadamard(wires=b0)
                bus_angle = self.bus_scale * float(np.mean(y_perm)) * s_ang
                qml.RZ(phi=bus_angle, wires=b0)
                qml.Hadamard(wires=b0)
                qml.CZ(wires=[b0, b1])
                qml.CZ(wires=[b0, b2])

            # Hybrid dyadic entangler schedule: Δ=1 and Δ=2^t(layer)
            t_exp = (layer % max_exp) + 1
            delta_high = 1 << t_exp

            # data-adaptive base for entanglers (bounded by entangler_max_angle)
            rms = float(np.sqrt(np.mean(y_perm * y_perm))) if n > 0 else 0.0
            theta_local = min(self._entangler_max_angle, self.entangler_scale_local * rms * s_ang)
            theta_high = min(self._entangler_max_angle, self.entangler_scale_high * rms * s_ang)

            # Apply two scales with 3-color scheduling
            self._apply_dyadic_zz(n=n, delta=1, theta=theta_local)
            self._apply_dyadic_zz(n=n, delta=delta_high, theta=theta_high)

    # ----------------------------- helpers -----------------------------
    def _dct2_ortho(self, v: np.ndarray) -> np.ndarray:
        """Orthonormal DCT-II (no SciPy dependency), O(m^2) which is fine for small m (m<=n_qubits).
        Args:
            v: vector length m
        Returns:
            DCT-II(v) with orthonormal scaling
        """
        m = int(v.size)
        if m == 0:
            return v
        res = np.zeros_like(v, dtype=float)
        # Orthonormal scaling: c0 = sqrt(1/m), ck = sqrt(2/m)
        for k in range(m):
            ck = np.sqrt(1.0 / m) if k == 0 else np.sqrt(2.0 / m)
            n_idx = np.arange(m)
            res[k] = ck * np.sum(v * np.cos(np.pi / m * (n_idx + 0.5) * k))
        return res

    def _permute_indices(self, n: int, salt: int) -> np.ndarray:
        """Deterministic, reproducible permutation of [0..n-1] using a 3-round Feistel-like hash ranking.
        Args:
            n: number of indices
            salt: layer-dependent salt
        Returns:
            perm: array of shape (n,) mapping wire -> feature index
        """
        keys = []
        for q in range(n):
            h = self._feistel_hash32(x=q, salt=salt)
            keys.append((h, q))
        keys.sort(key=lambda t: t[0])
        order = [q for _, q in keys]
        return np.array(order, dtype=int)

    def _feistel_hash32(self, x: int, salt: int) -> int:
        """Simple 3-round Feistel-style mixer over 32 bits.
        Produces a pseudo-random but deterministic 32-bit unsigned integer.
        """
        x &= 0xFFFFFFFF
        L = (x >> 16) & 0xFFFF
        R = x & 0xFFFF
        k0 = (salt * self._perm_seed_const + 0x85EB) & 0xFFFF
        k1 = (salt * (self._perm_seed_const ^ 0xC2B2) + 0x9E37) & 0xFFFF
        k2 = (salt * (self._perm_seed_const ^ 0x27D4) + 0x1657) & 0xFFFF
        for r, kr in enumerate((k0, k1, k2)):
            F = (R * (0x5BD1 + 73 * (r + 1)) + kr) & 0xFFFF
            L, R = R, (L ^ F) & 0xFFFF
        return ((L << 16) | R) & 0xFFFFFFFF

    def _apply_dyadic_zz(self, n: int, delta: int, theta: float) -> None:
        """Apply 3-colored ZZ entanglers for edges (q, (q+delta) mod n).
        Args:
            n: number of qubits
            delta: spacing
            theta: ZZ angle (e^{-i theta/2 ZiZj})
        """
        if n < 2 or theta == 0.0:
            return
        # 3-color scheduling by source index modulo 3; ensure each edge applied once
        for color in range(3):
            edges = []
            for q in range(n):
                if (q % 3) != color:
                    continue
                i = q
                j = (q + delta) % n
                if i < j:  # include each undirected edge once
                    edges.append((i, j))
            for (i, j) in edges:
                qml.IsingZZ(phi=theta, wires=[i, j])

    @property
    def _perm_seed_const(self) -> int:
        # Separated into a property for clarity; constant used in permutation hashing
        return 0x9E3779B1
