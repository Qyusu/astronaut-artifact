import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, sqrt, pi
from typing import List, Tuple, Optional


class CSCRAMOGPSxPS5FeatureMap(BaseFeatureMap):
    """CSCRAM OGP‑Sx‑PS5: Single Parity with 3/5‑Body Support Cycling.

    - Linear, non-trainable data upload (pre-whitening + orthonormal transform).
    - Local uploads: RY followed by RZ with moderate, irrational-related scalings.
    - Single parity lift per block using CNOT ladders of length 3 or 5 (alternating by block parity).
    - Conservative CZ brickwork entangler with optional ring closure.
    - Deterministic scrambler schedule (I or alternating Hadamards) around entangler.

    Works for any number of qubits; defaults target a strong baseline for Q=10.
    """

    def __init__(
        self,
        n_qubits: int,
        # depth / coverage
        repetitions: int = 2,
        n_blocks: Optional[int] = None,
        # upload scalings (non-trainable)
        alpha_y: float = pi / 2.0,
        alpha_z: float = pi / (2.0 * sqrt(2.0)),
        alpha_p: float = pi / ((1.0 + sqrt(5.0)) / 2.0),
        # entangler topology
        ring_closure: bool = True,
        # preprocessing
        use_dct: bool = True,
        mu: Optional[np.ndarray] = None,
        scale: Optional[np.ndarray] = None,
        scale_eps: float = 1e-8,
    ) -> None:
        """Initialize the CSCRAM OGP‑Sx‑PS5 feature map.

        Args:
            n_qubits (int): number of qubits.
            repetitions (int): target feature coverage R; depth B = ceil(R*F/(2Q)) if n_blocks is None.
            n_blocks (Optional[int]): explicit number of blocks; if None, computed from repetitions.
            alpha_y (float): RY scaling.
            alpha_z (float): local RZ scaling.
            alpha_p (float): parity (conjugated) RZ scaling.
            ring_closure (bool): include (Q-1,0) edge in odd entangler layer.
            use_dct (bool): apply orthonormal DCT-II before parity upload.
            mu (Optional[np.ndarray]): fixed mean for linear preprocessing; default zeros.
            scale (Optional[np.ndarray]): fixed diagonal scale for preprocessing; default ones.
            scale_eps (float): small epsilon to avoid division by zero in preprocessing.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.F: int = 80

        # coverage / depth
        self.repetitions: int = int(max(1, repetitions))
        self.n_blocks: int = int(n_blocks) if n_blocks is not None else int(ceil(self.repetitions * self.F / (2 * max(1, n_qubits))))

        # upload scalings
        self.alpha_y: float = float(alpha_y)
        self.alpha_z: float = float(alpha_z)
        self.alpha_p: float = float(alpha_p)

        # entangler
        self.ring_closure: bool = bool(ring_closure)

        # preprocessing
        self.use_dct: bool = bool(use_dct)
        self.scale_eps: float = float(scale_eps)
        if mu is None:
            self.mu: np.ndarray = np.zeros(self.F, dtype=np.float64)
        else:
            self.mu = np.asarray(mu, dtype=np.float64).reshape(self.F)
        if scale is None:
            self.scale: np.ndarray = np.ones(self.F, dtype=np.float64)
        else:
            s = np.asarray(scale, dtype=np.float64).reshape(self.F)
            self.scale = s

        # index schedule constants (coprime to 80)
        self._r: int = 13
        self._t: int = 7
        self._Delta: int = 21
        self._rS: int = 17
        self._tS: int = 11
        self._DeltaS: int = 27
        self._delta: int = 19

        # LFSR seeds for sign masks (deterministic, distinct seeds per channel)
        self._seed_y: int = 0xACE1
        self._seed_z: int = 0xBEEF
        self._seed_p: int = 0xC0DE

    # -------------------- linear preprocessing --------------------
    def _preprocess(self, x_raw: np.ndarray) -> np.ndarray:
        x_raw = np.asarray(x_raw, dtype=np.float64).reshape(self.F)
        denom = np.where(np.abs(self.scale) < self.scale_eps, 1.0, self.scale)
        return (x_raw - self.mu) / denom

    def _dct_ii_ortho(self, x: np.ndarray) -> np.ndarray:
        # Orthonormal DCT-II (explicit O(F^2) implementation; F=80 is small)
        N = x.shape[0]
        n = np.arange(N, dtype=np.float64)
        k = np.arange(N, dtype=np.float64)[:, None]
        cos_mat = np.cos((np.pi / N) * (n + 0.5)[None, :] * k)
        alpha = np.sqrt(2.0 / N) * np.ones(N, dtype=np.float64)
        alpha[0] = np.sqrt(1.0 / N)
        return (alpha[:, None] * cos_mat) @ x

    # -------------------- deterministic signs via LFSR --------------------
    def _lfsr_step(self, state: int) -> int:
        # 16-bit maximal-length LFSR with taps 16,14,13,11 (poly 0xB400)
        lsb = state & 1
        state >>= 1
        if lsb:
            state ^= 0xB400
        return state & 0xFFFF

    def _lfsr_sign(self, seed: int, idx: int) -> int:
        st = seed & 0xFFFF
        for _ in range(idx + 1):
            st = self._lfsr_step(st)
        bit = st & 1
        return 1 if bit == 1 else -1

    # -------------------- index schedules --------------------
    def _sigma(self, b: int, q: int) -> int:
        return (self._r * q + self._t + b * self._Delta) % self.F

    def _tau(self, b: int, q: int, Q: int) -> int:
        qp1 = (q + 1) % Q
        d_b = (b * self._delta) % self.F
        return (self._sigma(b, qp1) + d_b) % self.F

    def _tauS(self, b: int, q: int) -> int:
        return (self._rS * q + self._tS + b * self._DeltaS) % self.F

    # -------------------- ladder layers and entangler --------------------
    def _L_even(self, wires: List[int]) -> None:
        Q = len(wires)
        for i in range(0, Q - 1, 2):
            qml.CNOT(wires=[wires[i], wires[i + 1]])

    def _L_odd(self, wires: List[int]) -> None:
        Q = len(wires)
        for i in range(1, Q, 2):
            qml.CNOT(wires=[wires[i], wires[(i + 1) % Q]])

    def _apply_UP(self, b: int, wires: List[int]) -> None:
        # U_P^(3) for even b; U_P^(5) for odd b. Palindromic => self-inverse.
        if b % 2 == 0:
            self._L_odd(wires)
            self._L_even(wires)
            self._L_odd(wires)
        else:
            self._L_odd(wires)
            self._L_even(wires)
            self._L_odd(wires)
            self._L_even(wires)
            self._L_odd(wires)

    def _even_pairs(self, Q: int) -> List[Tuple[int, int]]:
        return [(i, i + 1) for i in range(0, Q - 1, 2)]

    def _odd_pairs(self, Q: int, ring: bool) -> List[Tuple[int, int]]:
        pairs = [(i, i + 1) for i in range(1, Q - 1, 2)]
        if ring and Q > 1:
            pairs.append((Q - 1, 0))
        return pairs

    def _apply_scrambler(self, b: int, wires: List[int]) -> None:
        # C_b ∈ {I, H_alt}; choose H on even wires for odd b
        if b % 2 == 1:
            for q in range(0, len(wires), 2):
                qml.Hadamard(wires=wires[q])

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # linear preprocessing
        x_lin = self._preprocess(x)
        y = self._dct_ii_ortho(x_lin) if self.use_dct else x_lin

        Q = self.n_qubits
        wires = list(range(Q))

        # Build blocks
        for b in range(self.n_blocks):
            # 1) Local uploads per qubit: RY then RZ (linear in x)
            for q in range(Q):
                idx_y = self._sigma(b, q)
                idx_z = self._tau(b, q, Q)
                s_y = self._lfsr_sign(self._seed_y, b * Q + q)
                s_z = self._lfsr_sign(self._seed_z, b * Q + q)
                theta_y = self.alpha_y * s_y * x_lin[idx_y]
                theta_z = self.alpha_z * s_z * x_lin[idx_z]
                qml.RY(phi=theta_y, wires=wires[q])
                qml.RZ(phi=theta_z, wires=wires[q])

            # 2) Single parity lift via conjugation U_P^† [RZ_p] U_P
            # Time order: apply U_P, then RZ_p, then U_P (since U_P is self-inverse)
            self._apply_UP(b, wires)
            for q in range(Q):
                idx_p = self._tauS(b, q)
                s_p = self._lfsr_sign(self._seed_p, b * Q + q)
                theta_p = self.alpha_p * s_p * y[idx_p]
                qml.RZ(phi=theta_p, wires=wires[q])
            self._apply_UP(b, wires)

            # 3) Scrambler and entangler: C_b E^{CZ} C_b^{†}
            self._apply_scrambler(b, wires)
            # even-bond CZ
            for i, j in self._even_pairs(Q):
                qml.CZ(wires=[wires[i], wires[j]])
            # odd-bond CZ (+ ring closure optionally)
            for i, j in self._odd_pairs(Q, self.ring_closure):
                qml.CZ(wires=[wires[i], wires[j]])
            # descramble
            self._apply_scrambler(b, wires)
