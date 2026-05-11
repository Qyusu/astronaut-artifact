import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Sequence


class IDAX2AxisProPolarAnalytic80FeatureMap(BaseFeatureMap):
    """IDAX‑2Axis‑ProPolar‑Analytic80 feature map.

    Dynamic implementation of the logical 80-qubit separated-axis feature map
    with explicit approximation via sliding/blocked windows when n_qubits < 80.

    Structure per (logical) layer:
      - Z-axis data embedding with analytic scaling and small deterministic offsets
      - ZZ ring entanglers with fixed angle zeta
      - Y-axis data embedding with analytic scaling and offsets
      - ZZ ring entanglers with the same angle
      - Lightweight local RX mixers
    Global Hadamard layers are applied as a "sandwich" for additional mixing.

    Args:
        n_qubits (int): number of physical qubits (Q). The logical target uses N_LOGICAL=80 features.
        layers (int, optional): number of windowed layers to apply. If None, chosen as
            ceil(80 / n_qubits) when overlap == 0, else computed from overlap.
        overlap (int, optional): overlap size s for sliding windows (0 <= s < n_qubits).
            s=0 uses tensorized non-overlapping blocks executed sequentially (conservative).
        alpha_z (float, optional): scaling coefficient for Z-axis encodings. Default 2/sqrt(80).
        alpha_y (float, optional): scaling coefficient for Y-axis encodings. Default 1/sqrt(80).
        zeta (float, optional): ZZ ring entangler angle. Default pi/4.
        diag_strength (float, optional): strength of deterministic diagonal masks (ProPolar-like).
            Used to modulate feature angles by smooth masks. Default 0.2.
        mixer_strength (float, optional): local RX mixer angle per layer. Default 0.12.
        use_latin (bool, optional): use Latin slope/shift mapping per layer to permute logical
            indices. Default True.
    """

    # logical target dimensionality (fixed by design)
    N_LOGICAL: int = 80

    # canonical Latin slopes (ordered units mod 80) and shift schedule step
    LATIN_SLOPES: Sequence[int] = (
        1, 3, 7, 9, 11, 13, 17, 19, 21, 23,
        27, 29, 31, 33, 37, 39, 41, 43, 47, 49,
        51, 53, 57, 59, 61, 63, 67, 69, 71, 73,
        77, 79
    )
    SHIFT_STEP: int = 7  # b_ell = (ell * SHIFT_STEP) % 80, gcd(7,80)=1

    # deterministic fallback permutation (length 80), interleaving halves
    FALLBACK_P: Sequence[int] = tuple(
        [0,40,1,41,2,42,3,43,4,44,5,45,6,46,7,47,8,48,9,49,
         10,50,11,51,12,52,13,53,14,54,15,55,16,56,17,57,18,58,19,59,
         20,60,21,61,22,62,23,63,24,64,25,65,26,66,27,67,28,68,29,69,
         30,70,31,71,32,72,33,73,34,74,35,75,36,76,37,77,38,78,39,79]
    )

    # fixed blend coefficient between raw-centered features and DCT-II features
    _BETA_BLEND: float = 0.6

    def __init__(
        self,
        n_qubits: int,
        layers: int | None = None,
        overlap: int = 0,
        alpha_z: float | None = None,
        alpha_y: float | None = None,
        zeta: float = np.pi / 4.0,
        diag_strength: float = 0.2,
        mixer_strength: float = 0.12,
        use_latin: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int | None = layers
        self.overlap: int = int(max(0, min(overlap, max(0, n_qubits - 1))))
        self.alpha_z: float = float(2.0 / np.sqrt(self.N_LOGICAL)) if alpha_z is None else float(alpha_z)
        self.alpha_y: float = float(1.0 / np.sqrt(self.N_LOGICAL)) if alpha_y is None else float(alpha_y)
        self.zeta: float = float(zeta)
        self.diag_strength: float = float(diag_strength)
        self.mixer_strength: float = float(mixer_strength)
        self.use_latin: bool = bool(use_latin)

    # -------------- helpers --------------
    @staticmethod
    def _dct_ii(x: np.ndarray) -> np.ndarray:
        """Compute DCT-II (orthonormal) of length N using NumPy (no SciPy dependency)."""
        x = np.asarray(x, dtype=float)
        N = x.shape[0]
        n = np.arange(N)
        k = n[:, None]
        # scaling coefficients (orthonormal DCT-II)
        c = np.ones((N, 1))
        c[0, 0] = 1.0 / np.sqrt(2.0)
        factor = np.sqrt(2.0 / N)
        # cosine argument: pi/(2N) * (2n+1)k
        arg = (np.pi / (2.0 * N)) * (2.0 * n + 1.0)
        C = factor * c * np.cos(arg[None, :] * k)
        return C @ x

    @classmethod
    def _latin_params(cls, ell: int) -> tuple[int, int]:
        """Return (a_ell, b_ell) with deterministic schedule."""
        a_list = cls.LATIN_SLOPES
        a = a_list[ell % len(a_list)]
        b = (ell * cls.SHIFT_STEP) % cls.N_LOGICAL
        return int(a), int(b)

    @classmethod
    def _window_indices(cls, base: int, size: int, perm: Sequence[int]) -> List[int]:
        """Take a circular slice of length 'size' from 'perm' starting at 'base'."""
        N = len(perm)
        out = []
        for t in range(size):
            out.append(int(perm[(base + t) % N]))
        return out

    def _compute_schedule(self) -> tuple[int, int]:
        """Compute (L, step) given current settings (overlap and n_qubits)."""
        q = self.n_qubits
        s = self.overlap
        if s <= 0:
            step = q
            L = int(np.ceil(self.N_LOGICAL / q)) if (self.layers is None) else int(self.layers)
        else:
            step = max(1, q - s)
            if self.layers is None:
                # number of windows to cover length with overlap
                L = int(np.ceil(max(0, self.N_LOGICAL - q) / step)) + 1
            else:
                L = int(self.layers)
        return L, step

    # -------------- circuit --------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare data and transforms
        assert x is not None
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.N_LOGICAL:
            raise ValueError(f"Expected input of length {self.N_LOGICAL}, got {x.shape[0]}.")

        # centered features and orthogonal transform (DCT-II)
        x_c = x - 0.5
        x_v = self._dct_ii(x_c)

        # scheduling for windows
        L, step = self._compute_schedule()
        q = self.n_qubits
        perm = self.FALLBACK_P  # deterministic base permutation

        # optional collision-free coverage check (when non-overlapping and Q*L <= 80)
        # if self.overlap == 0 and q * L <= self.N_LOGICAL:
        #     covered = []
        #     for ell in range(L):
        #         base = (ell * step) % self.N_LOGICAL
        #         covered.extend(self._window_indices(base, q, perm))
        #     assert len(set(covered)) == len(covered)

        # global Hadamard pre-sandwich
        for w in range(q):
            qml.Hadamard(wires=w)

        # per-layer windows
        for ell in range(L):
            base = (ell * step) % self.N_LOGICAL
            logical_block = self._window_indices(base=base, size=q, perm=perm)

            if self.use_latin:
                a_ell, b_ell = self._latin_params(ell)
                logical_block = [int((a_ell * idx + b_ell) % self.N_LOGICAL) for idx in logical_block]

            # small deterministic offsets per layer (balanced by number of layers)
            delta_scale = 0.01 / max(1, L)

            # diagonal masks (smooth ProPolar-like modulation)
            def masks(j_idx: int) -> tuple[float, float]:
                phi = 2.0 * np.pi * (j_idx % self.N_LOGICAL) / self.N_LOGICAL
                mZ = 1.0 + self.diag_strength * np.cos(phi)
                mY = 1.0 + self.diag_strength * np.sin(phi)
                return float(mZ), float(mY)

            # Z-axis embedding
            for w, j_idx in enumerate(logical_block):
                mZ, _ = masks(j_idx)
                delta_z = delta_scale * np.sin((j_idx + 1) * (ell + 1) * np.pi / self.N_LOGICAL)
                blended = self._BETA_BLEND * x_c[j_idx] + (1.0 - self._BETA_BLEND) * x_v[j_idx]
                theta_z = float(self.alpha_z * mZ * blended + delta_z)
                qml.RZ(phi=theta_z, wires=w)

            # ZZ ring entanglers
            for k in range(q):
                qml.IsingZZ(phi=self.zeta, wires=[k, (k + 1) % q])

            # Y-axis embedding
            for w, j_idx in enumerate(logical_block):
                _, mY = masks(j_idx)
                delta_y = delta_scale * np.cos((j_idx + 1) * (ell + 1) * np.pi / self.N_LOGICAL)
                comp = x_c[j_idx] - x_v[j_idx]
                theta_y = float(self.alpha_y * mY * comp + delta_y)
                qml.RY(phi=theta_y, wires=w)

            # ZZ ring entanglers (second)
            for k in range(q):
                qml.IsingZZ(phi=self.zeta, wires=[k, (k + 1) % q])

            # lightweight RX mixers
            if abs(self.mixer_strength) > 0.0:
                for w in range(q):
                    qml.RX(phi=self.mixer_strength, wires=w)

        # global Hadamard post-sandwich
        for w in range(q):
            qml.Hadamard(wires=w)
