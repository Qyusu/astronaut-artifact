import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Tuple


class TriadCPHMixECDyadicDitherFeatureMap(BaseFeatureMap):
    """Triad-CP HMix + EC-Dyadic-Dither (Canonical 128-Proj, Linear Angles).

    - Canonical linear encoding with Hadamard codebook c_r.
    - Deterministic S_full projection to k=128 (default) with exact isometric embed for D<k.
    - Per-layer classical mixing Q_ell (orthogonal): sign dither -> Hadamard -> cyclic shift.
    - Triad indices per qubit via dyadic XOR offsets (g1, g2) for axes (Z, X, Y).
    - Quantum H-mixing per layer plus dyadic IsingZZ entanglers with edge-coloring (disjoint pairs).

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of encoding/entangling layers. Defaults to 3.
        k (int, optional): canonical projection dimension (power of two recommended). Defaults to 128.
        lambda_scale (float, optional): global linear-encoding strength multiplier. Defaults to 1.0.
        epsilon (float, optional): dither floor in [0, 0.5). Defaults to 0.05.
        entangle_strength (float, optional): ZZ coupling strength as fraction of pi. Defaults to 0.6.
        g1 (int, optional): triad dyadic XOR offset for X-axis. Defaults to 1.
        g2 (int, optional): triad dyadic XOR offset for Y-axis. Defaults to 33.
    """

    # Fixed internal constants (not exposed as __init__ args)
    _BASE_STRIDE: int = 13
    _LAYER_STRIDE: int = 53
    _MIX_SHIFT: int = 17

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        k: int = 128,
        lambda_scale: float = 1.0,
        epsilon: float = 0.05,
        entangle_strength: float = 0.6,
        g1: int = 1,
        g2: int = 33,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(max(1, depth))
        # ensure k is power-of-two (canonical Hadamard size)
        self.k: int = self._next_pow2(max(2, int(k)))
        self.lambda_scale: float = float(lambda_scale)
        self.epsilon: float = float(np.clip(epsilon, 0.0, 0.499999))
        self.entangle_strength: float = float(entangle_strength)
        # triad offsets (ensure within [1, k-1] and distinct)
        self.g1: int = int(g1) % self.k
        self.g2: int = int(g2) % self.k
        if self.g1 == 0:
            self.g1 = 1
        if self.g2 == 0 or self.g2 == self.g1:
            self.g2 = (self.g1 + 32) % self.k or 1

        # per-axis incommensurate dither rates (deterministic)
        self._alpha_Z: float = float(np.sqrt(2.0))
        self._alpha_X: float = float((1.0 + np.sqrt(5.0)) / 2.0)  # golden ratio
        self._alpha_Y: float = float(np.e - 1.0)

        # normalized Hadamard H_k (k x k), codebook rows c_r = H_k[r,:]
        self.Hk_norm: np.ndarray = self._hadamard_matrix(self.k)

        # small cache for projection matrices
        self._H_cache: Dict[int, np.ndarray] = {self.k: self.Hk_norm}

    # ======================== helpers (linear preprocessing) ========================
    def _next_pow2(self, n: int) -> int:
        return 1 if n <= 1 else 1 << (int(np.ceil(np.log2(n))))

    def _hadamard_matrix(self, m: int) -> np.ndarray:
        # Sylvester construction, normalized by 1/sqrt(m)
        if m & (m - 1) != 0:
            raise ValueError("Hadamard size must be a power of two.")
        H = np.array([[1.0]], dtype=float)
        r = 1
        while r < m:
            H = np.block([[H, H], [H, -H]])
            r *= 2
        return H / np.sqrt(m)

    def _bit_reversal_perm(self, N: int) -> np.ndarray:
        bits = int(np.log2(N))
        idx = np.arange(N, dtype=int)
        rev = np.zeros(N, dtype=int)
        for i in range(N):
            b = format(i, f"0{bits}b")[::-1]
            rev[i] = int(b, 2)
        return rev

    def _get_H_norm(self, size: int) -> np.ndarray:
        if size not in self._H_cache:
            self._H_cache[size] = self._hadamard_matrix(size)
        return self._H_cache[size]

    def _project_S_full(self, x: np.ndarray) -> np.ndarray:
        # Implements y = S_full x according to the canonical design.
        D = int(x.shape[0])
        k = self.k
        if D < k:
            # exact isometric embed using first D columns of H_k (normalized)
            return self.Hk_norm[:, :D] @ x
        # D >= k branch
        Dp = self._next_pow2(D)
        # zero-pad to D'
        xp = np.zeros(Dp, dtype=float)
        xp[:D] = x
        # deterministic permutation (bit reversal)
        perm = self._bit_reversal_perm(Dp)
        xp = xp[perm]
        # SRWHT via normalized Hadamard of size D'
        Hdp = self._get_H_norm(Dp)
        w = Hdp @ xp  # length D'
        # select first k outputs and scale by sqrt(D'/k)
        scale = np.sqrt(Dp / k)
        return scale * w[:k]

    def _frac(self, t: float) -> float:
        return float(t - np.floor(t))

    def _axis_scale(self, axis: str, layer: int) -> float:
        if axis == 'Z':
            a = self._alpha_Z
        elif axis == 'X':
            a = self._alpha_X
        else:
            a = self._alpha_Y
        frac = self._frac(a * float(layer))
        return self.lambda_scale * np.pi * (self.epsilon + (1.0 - 2.0 * self.epsilon) * frac)

    def _sign_dither(self, k: int, layer: int) -> np.ndarray:
        idx = np.arange(k, dtype=int)
        parity = (idx * (layer + 1)) % 2
        s = (1 - 2 * parity).astype(float)
        return s

    def _mix_vector(self, y: np.ndarray, layer: int) -> np.ndarray:
        # Q_ell = P_shift * H_k * D_sign (all orthogonal)
        s = self._sign_dither(self.k, layer)
        y1 = s * y
        y2 = self.Hk_norm @ y1
        shift = (layer * self._MIX_SHIFT) % self.k
        y3 = np.roll(y2, shift=shift)
        return y3

    # ======================== helpers (entanglers) ========================
    def _dyadic_offset(self, layer: int, n: int) -> int:
        if n <= 1:
            return 0
        max_pow = max(1, int(np.floor(np.log2(n))))
        d = 1 << (((layer - 1) % max_pow))
        if d >= n:
            d = 1
        return d

    def _entangle_pairs(self, layer: int) -> Tuple[np.ndarray, np.ndarray]:
        n = self.n_qubits
        d = self._dyadic_offset(layer, n)
        used = np.zeros(n, dtype=bool)
        pairs = []
        for q in range(n):
            if used[q]:
                continue
            j = (q + d) % n
            if used[j] or j == q:
                continue
            used[q] = True
            used[j] = True
            pairs.append((q, j))
        if not pairs and n >= 2:
            # fallback to nearest-neighbor matching
            for q in range(0, n - 1, 2):
                pairs.append((q, q + 1))
        if not pairs:
            return np.array([], dtype=int), np.array([], dtype=int)
        a = np.array([p[0] for p in pairs], dtype=int)
        b = np.array([p[1] for p in pairs], dtype=int)
        return a, b

    # ======================== main circuit ========================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Triad-CP HMix + EC-Dyadic-Dither feature map.
        The input data is a sample of MNIST image data compressed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # classical preprocessing to k-dim code space
        x = np.asarray(x, dtype=float).reshape(-1)
        y0 = self._project_S_full(x)  # shape (k,)

        # per-layer processing
        wires = list(range(self.n_qubits))
        for ell in range(1, self.depth + 1):
            # layer-dependent classical mixing Q_ell
            y_ell = self._mix_vector(y0, layer=ell)

            # quantum H-mix framing
            for q in wires:
                qml.Hadamard(wires=q)

            # compute axis scales (linear dither factors)
            cZ = self._axis_scale('Z', layer=ell)
            cX = self._axis_scale('X', layer=ell)
            cY = self._axis_scale('Y', layer=ell)

            # prefetch for speed
            Hk = self.Hk_norm
            k = self.k

            # single-qubit linear encodings (strictly linear in y_ell)
            for q in wires:
                base_r = (ell * self._LAYER_STRIDE + q * self._BASE_STRIDE) % k
                rZ = base_r
                rX = base_r ^ self.g1
                rY = base_r ^ self.g2

                theta_z = float(cZ * np.dot(Hk[rZ, :], y_ell))
                theta_x = float(cX * np.dot(Hk[rX, :], y_ell))
                theta_y = float(cY * np.dot(Hk[rY, :], y_ell))

                qml.RZ(phi=theta_z, wires=q)
                qml.RX(phi=theta_x, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # dyadic ZZ entanglers with edge-coloring (disjoint pairs)
            a, b = self._entangle_pairs(layer=ell)
            if a.size > 0:
                zz_angle = float(self.entangle_strength * np.pi)
                for u, v in zip(a.tolist(), b.tolist()):
                    qml.IsingZZ(phi=zz_angle, wires=[u, v])
