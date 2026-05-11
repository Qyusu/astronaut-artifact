import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List


class IDAXFullLatinAltMix80v3FeatureMap(BaseFeatureMap):
    """IDAX‑FullLatin‑AltMix80‑v3 feature map.

    Implements a dynamic, qubit-count independent feature map following the v3 design:
    - Interleaved Z/Y layers with Latin scheduling and RS/TM masks.
    - Orthonormal codebooks W (Walsh-derived, orthogonalized) and V (DCT-II).
    - Two scheduling modes: "additive" (default) and "global_perm" (robust for Q>>80).
    - Ring ZZ entanglers and alternating mixers.

    Args:
        n_qubits (int): number of qubits
        mode (str, optional): scheduling mode, one of {"additive", "global_perm"}. Defaults to "additive".
        depth_scale (int, optional): integer multiplier for the base depth L=ceil(80/Q). Defaults to 1.
        alpha_z (float, optional): Z-encoding strength. Defaults to np.pi.
        alpha_y (float, optional): Y-encoding strength. Defaults to np.pi/2.
        zeta (float, optional): ZZ entangler strength. Defaults to np.pi/4.
    """

    def __init__(
        self,
        n_qubits: int,
        mode: str = "additive",
        depth_scale: int = 1,
        alpha_z: float = np.pi,
        alpha_y: float = np.pi / 2,
        zeta: float = np.pi / 4,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.mode: str = mode if mode in {"additive", "global_perm"} else "additive"
        self.depth_scale: int = max(1, int(depth_scale))
        self.alpha_z: float = float(alpha_z)
        self.alpha_y: float = float(alpha_y)
        self.zeta: float = float(zeta)

        # constants for PCA-80 embedding
        self._dim: int = 80
        self._S: float = 2.0 / np.sqrt(self._dim)  # S = 1/(0.5*sqrt(80)) = 2/sqrt(80)

        # deterministic scheduling parameters (kept fixed by design)
        self._a: int = 3  # multiplicative coeff (coprime with 80)
        self._sb: int = 1  # additive step, coprime with 80
        self._s_RS: int = 13  # RS mask cyclic shift per layer
        self._s_TM: int = 29  # TM mask cyclic shift per layer
        self._dither_strength: float = 0.03  # small deterministic amplitude dithers
        self._mixer_angle: float = np.pi / 2  # RX or RY mixer angle

        # precompute masks, codebooks, and (if used) permutation
        self._mask_RS: np.ndarray = self._build_rs_mask(self._dim)
        self._mask_TM: np.ndarray = self._build_tm_mask(self._dim)
        self._W: np.ndarray = self._build_W(self._dim)
        self._V: np.ndarray = self._build_V(self._dim)

        if self.mode == "global_perm":
            self._pi_Q: List[int] = self._build_global_perm(self.n_qubits)
        else:
            self._pi_Q = []

    # ---------------------- helpers: discrete codebooks ----------------------
    @staticmethod
    def _hadamard_sylvester(n: int) -> np.ndarray:
        """Construct Sylvester-Hadamard matrix for n a power of two."""
        H = np.array([[1.0]])
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H

    def _build_W(self, n: int) -> np.ndarray:
        """Build an orthonormal 80x80 codebook W from a Walsh seed via QR."""
        H128 = self._hadamard_sylvester(128) / np.sqrt(128.0)
        W_raw = H128[:n, :n]  # 80x80 principal block (deterministic)
        # Orthonormalize (Q is orthogonal for square full-rank input)
        Q, _ = np.linalg.qr(W_raw)
        return Q  # Q is orthonormal (rows and columns)

    def _build_V(self, n: int) -> np.ndarray:
        """Build an orthonormal DCT-II matrix of size 80x80 (rows orthonormal)."""
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        V = np.cos(np.pi * (j + 0.5) * k / n)
        V[0, :] *= np.sqrt(1.0 / n)
        V[1:, :] *= np.sqrt(2.0 / n)
        return V

    # --------------------------- helpers: masks ------------------------------
    @staticmethod
    def _popcount(x: int) -> int:
        return int(bin(x).count("1"))

    @staticmethod
    def _count_adjacent_11(x: int) -> int:
        b = bin(x)[2:]
        cnt = 0
        for i in range(len(b) - 1):
            if b[i] == '1' and b[i + 1] == '1':
                cnt += 1
        return cnt

    def _build_tm_mask(self, n: int) -> np.ndarray:
        # Thue-Morse: (-1)^{popcount(n)}
        return np.array([1 if (self._popcount(i) % 2 == 0) else -1 for i in range(n)], dtype=float)

    def _build_rs_mask(self, n: int) -> np.ndarray:
        # Rudin-Shapiro: (-1)^{# of '11' substrings in bin(n)}
        return np.array([1 if (self._count_adjacent_11(i) % 2 == 0) else -1 for i in range(n)], dtype=float)

    # ------------------------ helpers: scheduling ----------------------------
    @staticmethod
    def _next_prime(m: int) -> int:
        def is_prime(p: int) -> bool:
            if p < 2:
                return False
            if p % 2 == 0:
                return p == 2
            r = int(p ** 0.5)
            f = 3
            while f <= r:
                if p % f == 0:
                    return False
                f += 2
            return True
        p = max(2, int(m) + 1)
        while not is_prime(p):
            p += 1
        return p

    def _build_global_perm(self, Q: int) -> List[int]:
        # Affine permutation on Z_p with p>Q: pi(q) = (m*q + c) mod p, with m!=0
        p = self._next_prime(Q)
        m = 7  # fixed nonzero multiplier
        c = 1  # fixed offset
        return [int((m * q + c) % p) for q in range(Q)]

    def _row_index(self, ell: int, q: int) -> int:
        if self.mode == "global_perm" and self._pi_Q:
            base = self._pi_Q[q] % self._dim
            return int((base + (ell * self._sb)) % self._dim)
        # default additive Latin scheduling
        r = q % self._dim
        b_ell = (ell * self._sb) % self._dim
        return int((self._a * r + b_ell) % self._dim)

    def _layer_masked_input(self, x_n: np.ndarray, ell: int, is_Z: bool) -> np.ndarray:
        if is_Z:
            shift = (ell * self._s_RS) % self._dim
            mask = np.take(self._mask_RS, (np.arange(self._dim) + shift) % self._dim)
        else:
            shift = (ell * self._s_TM) % self._dim
            mask = np.take(self._mask_TM, (np.arange(self._dim) + shift) % self._dim)
        return x_n * mask

    def _dither(self, ell: int) -> float:
        # simple deterministic alternating dither around 1.0
        sign = 1.0 if (ell // 2) % 2 == 0 else -1.0
        return 1.0 + sign * self._dither_strength

    # ----------------------------- circuit ----------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare normalized input in [-S/2, S/2]
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size < self._dim:
            pad = np.zeros(self._dim, dtype=float)
            pad[: x.size] = x
            x = pad
        elif x.size > self._dim:
            x = x[: self._dim]
        x_n = self._S * (x - 0.5)

        Q = self.n_qubits
        L_axis = int(np.ceil(self._dim / max(1, Q))) * self.depth_scale
        total_layers = 2 * L_axis  # interleave Z/Y

        for ell in range(total_layers):
            is_Z = (ell % 2 == 0)

            # per-layer basis kick
            for q in range(Q):
                qml.H(wires=q)

            # masked input and angles
            x_m = self._layer_masked_input(x_n=x_n, ell=ell, is_Z=is_Z)
            dither = self._dither(ell=ell)

            if is_Z:
                for q in range(Q):
                    idx = self._row_index(ell=ell, q=q)
                    theta = self.alpha_z * dither * float(np.dot(self._W[idx, :], x_m))
                    qml.RZ(phi=theta, wires=q)
            else:
                for q in range(Q):
                    idx = self._row_index(ell=ell, q=q)
                    theta = self.alpha_y * dither * float(np.dot(self._V[idx, :], x_m))
                    qml.RY(phi=theta, wires=q)

            # entangling ring with ZZ couplings
            if Q >= 2:
                for q in range(Q - 1):
                    qml.IsingZZ(phi=self.zeta, wires=[q, q + 1])
                qml.IsingZZ(phi=self.zeta, wires=[Q - 1, 0])

            # mixers
            if is_Z:
                for q in range(Q):
                    qml.RX(phi=self._mixer_angle, wires=q)
            else:
                for q in range(Q):
                    qml.RY(phi=self._mixer_angle, wires=q)
