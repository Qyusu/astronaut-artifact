import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, Tuple, List
import pennylane as qml


class SLDAXProPolarPlusCoProCRTBIMaskFeatureMap(BaseFeatureMap):
    """SL‑DAX‑ProPolarPlus‑CoProCRT‑BiMask feature map.

    Two-axis linear encoding (RY/RZ) using:
      - Orthonormal DCT-II basis V (80x80) for Y-axis projections.
      - Polar-orthonormalized Walsh subset W (80x80) for Z-axis projections (CoPro surrogate).
      - BiMask (per-layer deterministic ±1 masks) and CRT-inspired row scheduling to cover rows.
      - Ring ZZ entanglers and optional lightweight mixers.

    Independent of the number of qubits; defaults target robust performance for n_qubits=10.

    Args:
        n_qubits (int): number of qubits.
        n_layers (Optional[int]): number of virtual layers. If None, set to ceil(80 / (2*n_qubits)).
        s_y (float): scale for Y-axis encodings.
        s_z (float): scale for Z-axis encodings.
        entangling_angle (float): ZZ entangling angle per layer (radians).
        mixer (str): one of {"none", "rx", "ry", "alternating"}.
        use_crt (bool): use CRT-inspired row scheduling; if False, use permutation fallback.
        max_angle (float): clamp bound for any single-qubit rotation angle (radians).
        mask_seed (int): seed for deterministic mask and permutation generation.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        s_y: float = 0.30,
        s_z: float = 0.35,
        entangling_angle: float = math.pi / 4,
        mixer: str = "alternating",
        use_crt: bool = True,
        max_angle: float = 1.6,
        mask_seed: int = 424242,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.feature_dim: int = 80  # fixed by dataset

        if n_layers is None:
            capacity_per_layer = 2 * max(1, self.n_qubits)
            n_layers = int(math.ceil(self.feature_dim / capacity_per_layer))
        self.n_layers: int = max(1, int(n_layers))

        self.s_y: float = float(s_y)
        self.s_z: float = float(s_z)
        self.entangling_angle: float = float(entangling_angle)
        self.mixer: str = str(mixer).lower()
        self.use_crt: bool = bool(use_crt)
        self.max_angle: float = float(max_angle)
        self.mask_seed: int = int(mask_seed)

        # deterministic tiny mixer angles (ProPolar-plus like frame nudges)
        self._mix_angle_rx: float = 0.18
        self._mix_angle_ry: float = 0.12

        # precompute static resources
        self._V_dct: np.ndarray = self._build_dct_basis(self.feature_dim)
        self._W_polar: np.ndarray = self._build_walsh_polar_basis(self.feature_dim)
        self._units_mod80: List[int] = self._units_coprime_80()
        self._crt_Q: int = self._select_crt_Q(self.n_qubits)
        self._a16, self._b16, self._a5, self._b5 = self._build_crt_sequences(self._crt_Q, self.n_layers)
        self._second_stride: List[int] = self._build_second_stride(self.n_layers)
        self._idxZ, self._idxY = self._build_row_indices(self.n_layers, self.n_qubits)
        self._D_Z, self._D_Y = self._build_bimasks(self.n_layers, self.feature_dim)
        self._ring_edges: List[Tuple[int, int]] = [(q, (q + 1) % self.n_qubits) for q in range(self.n_qubits)]

    # -------------------- matrix builders --------------------

    @staticmethod
    def _build_dct_basis(N: int) -> np.ndarray:
        """Orthogonal DCT-II matrix with rows indexed 0..N-1 (float64)."""
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        M = np.cos((math.pi / N) * (n + 0.5) * k)  # (N,N)
        # Orthonormal scaling
        M[0, :] *= math.sqrt(1.0 / N)
        M[1:, :] *= math.sqrt(2.0 / N)
        return M

    @staticmethod
    def _hadamard_power_of_two(m: int) -> np.ndarray:
        """Construct Sylvester-Hadamard matrix of size 2^m with entries ±1 / sqrt(2^m)."""
        H = np.array([[1.0]], dtype=float)
        for _ in range(m):
            H = np.block([[H, H], [H, -H]])
        H /= math.sqrt(2**m)
        return H

    def _build_walsh_polar_basis(self, N: int) -> np.ndarray:
        """Build W via polar orthogonalization of a Walsh subset drawn from H128."""
        H128 = self._hadamard_power_of_two(7)  # 128x128
        # deterministic 80x80 submatrix: top-left block
        H_sub = H128[:N, :N]
        # polar factor via SVD: W = U V^T
        U, _, Vt = np.linalg.svd(H_sub, full_matrices=False)
        W = U @ Vt
        return W.astype(float)

    @staticmethod
    def _units_coprime_80() -> List[int]:
        """Return small residues coprime to 80 (not divisible by 2 or 5)."""
        S = [k for k in range(1, 40, 2) if k % 5 != 0]
        return S if S else [1]

    @staticmethod
    def _select_crt_Q(n_qubits: int) -> int:
        if n_qubits <= 5:
            return 5
        if n_qubits <= 8:
            return 8
        return 16

    def _build_crt_sequences(self, Q: int, L: int) -> Tuple[List[int], List[int], List[int], List[int]]:
        """Canonical CRT slope/offset sequences per layer (length L)."""
        a16: List[int] = [1] * L
        b16: List[int] = [0] * L
        a5: List[int] = [1] * L
        b5: List[int] = [0] * L

        if Q == 5:
            cyc16 = [1, 3, 5, 7, 9, 11, 13, 15]
            for l in range(L):
                a16[l] = cyc16[l % len(cyc16)]
                if (l // len(cyc16)) % 2 == 1:
                    a16[l] = (16 - a16[l]) % 16 or 1
                b16[l] = l % 16
                a5[l] = 1 + (l % 4)
                b5[l] = (2 * l) % 5
        elif Q == 8:
            seq16 = [1, 3, 5, 7, 9, 11, 13, 15, 1, 3]
            seq5 = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
            for l in range(L):
                a16[l] = seq16[l % len(seq16)]
                b16[l] = (3 * l) % 16
                a5[l] = seq5[l % len(seq5)]
                b5[l] = l % 5
        else:  # Q == 16 (default)
            seq16 = [1, 3, 5, 7, 9]
            seq5b = [0, 1, 2, 3, 4]
            a5s = [1, 2, 3, 4, 1]
            for l in range(L):
                a16[l] = seq16[l % len(seq16)]
                b16[l] = seq5b[l % len(seq5b)]
                a5[l] = a5s[l % len(a5s)]
                b5[l] = seq5b[l % len(seq5b)]
        return a16, b16, a5, b5

    def _build_second_stride(self, L: int) -> List[int]:
        """Deterministic second-stride offsets for Y-axis (coprime to 80)."""
        S = self._units_mod80
        offs = [S[(self.mask_seed + 3 * l) % len(S)] for l in range(L)]
        return offs

    def _crt_index(self, layer: int, q: int) -> int:
        """Map (layer, qubit) -> row index in [0,79] using CRT-inspired formula."""
        i16 = (self._a16[layer] * q + self._b16[layer]) % 16
        i5 = (self._a5[layer] * q + self._b5[layer]) % 5
        return int((i16 * 5 + i5) % 80)

    def _build_row_indices(self, L: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Precompute row indices for Z and Y axes: shape (L, n)."""
        idxZ = np.zeros((L, n), dtype=int)
        idxY = np.zeros((L, n), dtype=int)
        # permutation fallback when CRT is disabled
        rng = np.random.default_rng(self.mask_seed)
        perms = [rng.permutation(self.feature_dim) for _ in range(L)]
        for l in range(L):
            for q in range(n):
                if self.use_crt:
                    base = self._crt_index(l, q)
                else:
                    base = int(perms[l][q % self.feature_dim])
                idxZ[l, q] = base
                idxY[l, q] = (base + self._second_stride[l]) % self.feature_dim
        return idxZ, idxY

    def _build_bimasks(self, L: int, N: int) -> Tuple[np.ndarray, np.ndarray]:
        """Per-layer ±1 masks for Z and Y axes. Shapes: (L, N)."""
        # Z-axis: Rudin–Shapiro with layer-dependent circular shift
        rs = self._rudin_shapiro(N)
        DZ = np.zeros((L, N), dtype=float)
        for l in range(L):
            shift = (self.mask_seed + (l + 1) * (7 + 3 * l)) % N
            DZ[l] = np.roll(rs, shift)
        # Y-axis: sign-permutation from DCT rows
        DY = np.zeros((L, N), dtype=float)
        for l in range(L):
            r_idx = (13 * l + 7) % N
            v = self._V_dct[r_idx]
            s = np.sign(v)
            s[s == 0.0] = 1.0
            DY[l] = s
        return DZ, DY

    @staticmethod
    def _rudin_shapiro(length: int) -> np.ndarray:
        out = np.ones(length, dtype=float)
        for n in range(length):
            b = n
            prev = 0
            cnt = 0
            while b:
                bit = b & 1
                if bit & prev:
                    cnt += 1
                prev = bit
                b >>= 1
            out[n] = 1.0 if (cnt % 2 == 0) else -1.0
        return out

    # -------------------- utilities --------------------

    @staticmethod
    def _clamp(vals: float, bound: float) -> float:
        if bound <= 0:
            return float(vals)
        return float(np.clip(vals, -bound, bound))

    # -------------------- feature map --------------------

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            raise ValueError("Input x must not be None.")
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.feature_dim:
            raise ValueError(f"x must have shape ({self.feature_dim},), got {x.shape}.")

        # Centered features
        x_c = x - 0.5

        L = self.n_layers
        n = self.n_qubits

        # Apply L layers
        for l in range(L):
            # Lightweight mixers (ProPolar-plus style)
            if self.mixer == "rx":
                for q in range(n):
                    qml.RX(phi=self._mix_angle_rx, wires=q)
            elif self.mixer == "ry":
                for q in range(n):
                    qml.RY(phi=self._mix_angle_ry, wires=q)
            elif self.mixer == "alternating":
                if (l % 2) == 0:
                    for q in range(n):
                        qml.RX(phi=self._mix_angle_rx, wires=q)
                else:
                    for q in range(n):
                        qml.RY(phi=self._mix_angle_ry, wires=q)

            # Prepare masked features once per layer
            xz = self._D_Z[l] * x_c
            xy = self._D_Y[l] * x_c

            # Per-qubit encodings
            for q in range(n):
                iz = self._idxZ[l, q]
                iy = self._idxY[l, q]

                # linear projections
                proj_z = float(self._W_polar[iz].dot(xz))  # in [-1,1] ideally
                proj_y = float(self._V_dct[iy].dot(xy))

                # angles
                theta_z = 2.0 * math.pi * self.s_z * proj_z
                theta_y = 1.0 * math.pi * self.s_y * proj_y

                # clamp for stability
                theta_z = self._clamp(theta_z, self.max_angle)
                theta_y = self._clamp(theta_y, self.max_angle)

                # apply encodings (Y then Z)
                if theta_y != 0.0:
                    qml.RY(phi=theta_y, wires=q)
                if theta_z != 0.0:
                    qml.RZ(phi=theta_z, wires=q)

            # entangling ring
            if abs(self.entangling_angle) > 0.0:
                for (qa, qb) in self._ring_edges:
                    qml.IsingZZ(phi=float(self.entangling_angle), wires=[qa, qb])
