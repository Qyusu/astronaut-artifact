import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional


class TriadPRPLCECv3FeatureMap(BaseFeatureMap):
    """Triad-PRP-LC-EC-v3 feature map (Mixer‑Clarified, Compressibility‑Aware Triads
    with Hybrid Pivoting and Resource‑Guided Surrogates).

    - Classical mixers Q_l (default DCT-80) are applied to input features.
    - Per-layer, per-qubit triad projections set RX/RY/RZ angles.
    - Hybrid pivoting quantizes every T_pivot-th layer to nearest Clifford multiple.
    - Color-split entanglers with small controlled-phase.

    Args:
        n_qubits (int): number of qubits
        layers (Optional[int]): circuit depth L. If None, set via safe rule from the design.
        theta0 (float): base rotation scale.
        lambda0 (float): modulation amplitude on single-qubit angles.
        T_pivot (int): pivot interval for Clifford quantization of single-qubit layers.
        ent_angle (float): controlled-phase entangler angle.
        mixer (str): classical mixer, one of {"dct", "hadamard"}.
        seed (int): RNG seed for reproducible mixers/triads/permutations.
    """

    # fixed design constants (not exposed as __init__ args)
    _N_FEAT: int = 80
    _R_STAR: int = 128  # triad pool size
    _RHO: float = 1.2   # depth inflation factor
    _CENTER_INPUT: bool = True  # center x to improve projection balance

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        theta0: float = np.pi / 48,
        lambda0: float = 0.33,
        T_pivot: int = 4,
        ent_angle: float = np.pi / 16,
        mixer: str = "dct",
        seed: int = 23,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.theta0: float = float(theta0)
        self.lambda0: float = float(lambda0)
        self.T_pivot: int = int(T_pivot) if T_pivot > 0 else 999_999_999
        self.ent_angle: float = float(ent_angle)
        self.mixer: str = mixer.lower()
        self.seed: int = int(seed)

        # derived defaults
        B = int(np.ceil(self._N_FEAT / max(1, n_qubits)))  # block count heuristic
        if layers is None:
            # L >= ceil(rho * 80 * B / (3n)) from the design
            L = int(np.ceil(self._RHO * self._N_FEAT * B / (3 * max(1, n_qubits))))
        else:
            L = int(layers)
        self.layers: int = max(1, L)

        # precompute classical mixers per layer (orthonormal 80x80)
        rng = np.random.RandomState(self.seed)
        if self.mixer == "dct":
            base = self._dct_matrix(self._N_FEAT)
        elif self.mixer == "hadamard":
            base = self._hadamard_block_80()
        else:
            # fallback to DCT
            base = self._dct_matrix(self._N_FEAT)

        self._mix_perm = []  # list of index permutations per layer
        self._mix_sign = []  # list of +/-1 diagonals per layer
        self._mix_base = base  # common orthonormal base
        for _ in range(self.layers):
            perm = rng.permutation(self._N_FEAT)
            signs = rng.choice([-1.0, 1.0], size=self._N_FEAT).astype(float)
            self._mix_perm.append(perm)
            self._mix_sign.append(signs)

        # precompute triad pool: R* triads, each with 3 orthonormal axes in R^80
        self._triads = np.zeros((self._R_STAR, 3, self._N_FEAT), dtype=float)
        for t in range(self._R_STAR):
            M = rng.normal(size=(self._N_FEAT, 3))
            # Householder/QR yields orthonormal columns
            Q, _ = np.linalg.qr(M)
            # store as (axis, feat)
            self._triads[t, :, :] = Q[:, :3].T

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # preprocess input
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._N_FEAT:
            raise ValueError(f"Expected input of shape ({self._N_FEAT},), got {x.shape}.")
        if self._CENTER_INPUT:
            x_vec = x - 0.5
        else:
            x_vec = x

        wires = list(range(self.n_qubits))

        for l in range(self.layers):
            # classical mixer y_l = Q_l x
            y = self._apply_mixer(l, x_vec)

            # single-qubit encodings
            for q in wires:
                triad_idx = self._triad_index(l, q)
                axes = self._triads[triad_idx]  # shape (3, 80)

                # projections
                pX = float(np.dot(axes[0], y))
                pY = float(np.dot(axes[1], y))
                pZ = float(np.dot(axes[2], y))

                # per-axis modulation (deterministic, non-trainable)
                mX = 1.0 + self.lambda0 * np.sin(0.7 * (l + 1) + 0.3 * 0)
                mY = 1.0 + self.lambda0 * np.sin(0.7 * (l + 1) + 0.3 * 1)
                mZ = 1.0 + self.lambda0 * np.sin(0.7 * (l + 1) + 0.3 * 2)

                aX = self.theta0 * mX * pX
                aY = self.theta0 * mY * pY
                aZ = self.theta0 * mZ * pZ

                # hybrid pivoting: quantize to Clifford on every T_pivot-th layer
                if self.T_pivot > 0 and ((l + 1) % self.T_pivot == 0):
                    aX = self._quantize_to_clifford(aX)
                    aY = self._quantize_to_clifford(aY)
                    aZ = self._quantize_to_clifford(aZ)

                qml.RZ(phi=aZ, wires=q)
                qml.RY(phi=aY, wires=q)
                qml.RX(phi=aX, wires=q)

            # color-split dyadic entanglers (linear chain pattern)
            if abs(self.ent_angle) > 0:
                if l % 2 == 0:
                    pairs = [(i, i + 1) for i in range(0, self.n_qubits - 1, 2)]
                else:
                    pairs = [(i, i + 1) for i in range(1, self.n_qubits - 1, 2)]
                for a, b in pairs:
                    qml.CPhase(phi=self.ent_angle, wires=[a, b])

    # ------------------ helpers ------------------
    def _apply_mixer(self, layer: int, x: np.ndarray) -> np.ndarray:
        """Apply classical mixer Q_layer to x (orthonormal transform + perm + sign)."""
        base = self._mix_base
        perm = self._mix_perm[layer]
        signs = self._mix_sign[layer]
        y = base @ x
        y = y[perm] * signs
        return y

    def _triad_index(self, layer: int, q: int) -> int:
        """Permutation-with-residue rule for selecting a triad per (layer, qubit)."""
        # 64-bit mix constants provide good dispersion
        val = (np.uint64(layer) * np.uint64(1315423911) + np.uint64(q) * np.uint64(2654435761) + np.uint64(self.seed))
        return int(val % np.uint64(self._R_STAR))

    @staticmethod
    def _quantize_to_clifford(angle: float) -> float:
        """Quantize angle to nearest multiple of pi/2 (Clifford rotations)."""
        step = np.pi / 2.0
        k = np.round(angle / step)
        a = float(k * step)
        # wrap to [-pi, pi] for numerical hygiene
        if a > np.pi:
            a -= 2 * np.pi
        if a < -np.pi:
            a += 2 * np.pi
        return a

    @staticmethod
    def _dct_matrix(N: int) -> np.ndarray:
        """Create orthonormal DCT-II matrix of size NxN (float64)."""
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        mat = np.cos(np.pi * (n + 0.5) * k / N)
        mat[0, :] *= np.sqrt(1.0 / N)
        mat[1:, :] *= np.sqrt(2.0 / N)
        return mat

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        """Construct normalized Hadamard matrix (n must be power of two)."""
        if n & (n - 1) != 0:
            raise ValueError("Hadamard size must be a power of two.")
        H = np.array([[1.0]])
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        H = H / np.sqrt(n)
        return H

    def _hadamard_block_80(self) -> np.ndarray:
        """Block-diagonal H64 ⊕ H16 to form an 80x80 orthonormal mixer."""
        H64 = self._hadamard(64)
        H16 = self._hadamard(16)
        top = np.pad(H64, ((0, 0), (0, 16)), mode='constant')
        bottom = np.pad(H16, ((64, 0), (64, 0)), mode='constant')
        return top + bottom
