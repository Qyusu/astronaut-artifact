import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Optional, List


class OGPSxIXZAXFeatureMap(BaseFeatureMap):
    """OGP‑Sx‑IXZ‑AX (final refinement) feature map.

    - Qubit-agnostic unit-cell: local uploads (RY, RZ) → single conjugated parity lift → mixed Ising entangler
    - Orthogonal DCT-II pretransform for parity inputs, linear and non-trainable angles
    - 3/5-body parity mixers via CNOT ladders alternating per block
    - Mixed Ising entangler brickwork: RZZ on even edges, RXX on odd edges (ring-closed)

    Args:
        n_qubits (int): number of qubits (Q)
        n_blocks (Optional[int], optional): number of blocks B. If None, B = ceil(F/(2*Q)). Defaults to None.
        repetitions (int, optional): replicate blocks sequence to increase depth. Defaults to 1.
        simulation_friendly (bool, optional): use Clifford-heavier entangler angles. Defaults to False (expressive variant).
        alpha_y (float, optional): scale for RY uploads. Defaults to pi/2.
        alpha_z (float, optional): scale for local RZ uploads. Defaults to pi/(2*sqrt(2)).
        alpha_p (float, optional): scale for parity-lift RZs. Defaults to pi/phi.
    """

    # Default coprime schedule parameters (adjusted to be coprime to F at runtime)
    _DEF_r: int = 13
    _DEF_DELTA: int = 21
    _DEF_delta: int = 7
    _DEF_delta3: int = 9
    _DEF_delta5: int = 11

    def __init__(
        self,
        n_qubits: int,
        n_blocks: Optional[int] = None,
        repetitions: int = 1,
        simulation_friendly: bool = False,
        alpha_y: float = math.pi / 2.0,
        alpha_z: float = math.pi / (2.0 * math.sqrt(2.0)),
        alpha_p: float = math.pi / ((1.0 + math.sqrt(5.0)) / 2.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: Optional[int] = n_blocks
        self.repetitions: int = max(1, int(repetitions))
        self.simulation_friendly: bool = bool(simulation_friendly)
        self.alpha_y: float = float(alpha_y)
        self.alpha_z: float = float(alpha_z)
        self.alpha_p: float = float(alpha_p)

        # entangler angles
        if self.simulation_friendly:
            self.gamma_z: float = math.pi / 4.0
            self.gamma_x: float = math.pi / 8.0
        else:
            self.gamma_z: float = math.pi / math.sqrt(8.0)
            self.gamma_x: float = math.pi / math.e

        # cache for DCT matrices by feature size
        self._dct_cache: dict[int, np.ndarray] = {}

        # LFSR seeds for deterministic balanced masks
        self._seed_y: int = 0xACE1
        self._seed_z: int = 0xBEEF
        self._seed_p: int = 0xC0DE

    # ------------------------- Math helpers -------------------------
    @staticmethod
    def _ensure_coprime(val: int, mod: int) -> int:
        if mod <= 1:
            return 1
        x = int(val) % mod
        if x == 0:
            x = 1
        while math.gcd(x, mod) != 1:
            x = (x + 1) % mod
            if x == 0:
                x = 1
        return x

    def _dct_ii_orthonormal(self, x: np.ndarray) -> np.ndarray:
        F = x.shape[0]
        if F not in self._dct_cache:
            n = np.arange(F).reshape(-1, 1)
            k = np.arange(F).reshape(1, -1)
            scale = np.sqrt(2.0 / F)
            mat = scale * np.cos(np.pi / F * (n + 0.5) * k)
            mat[:, 0] /= np.sqrt(2.0)
            # cache DCT-II matrix with orthonormal columns (apply y = S x)
            self._dct_cache[F] = mat
        return self._dct_cache[F].T @ x

    @staticmethod
    def _lfsr_bits(length: int, seed: int) -> List[int]:
        # 16-bit LFSR with taps at (16,14,13,11)
        reg = seed & 0xFFFF
        if reg == 0:
            reg = 0xACE1
        out = []
        for _ in range(length):
            bit = ((reg >> 0) ^ (reg >> 2) ^ (reg >> 3) ^ (reg >> 5)) & 1
            reg = ((reg >> 1) | (bit << 15)) & 0xFFFF
            out.append(reg & 1)
        return out

    @classmethod
    def _signs_from_lfsr(cls, length: int, seed: int) -> np.ndarray:
        bits = cls._lfsr_bits(length=length, seed=seed)
        return np.array([1.0 if b == 1 else -1.0 for b in bits], dtype=float)

    # ------------------------- Index schedules -------------------------
    def _sigma(self, b: int, q: int, F: int, Q: int, r: int, t: int, DELTA: int) -> int:
        return (r * q + t + b * DELTA) % F

    def _tau(self, b: int, q: int, F: int, Q: int, r: int, t: int, DELTA: int, delta: int) -> int:
        dq = (q + 1) % Q
        d_b = (b * delta) % F
        return (self._sigma(b, dq, F, Q, r, t, DELTA) + d_b) % F

    def _tauS(self, b: int, q: int, F: int, Q: int, r: int, t: int, DELTA: int, delta3: int, delta5: int) -> int:
        if b % 2 == 0:
            d3 = (b * delta3) % F
            return (self._sigma(b, q, F, Q, r, t, DELTA) + d3) % F
        else:
            q2 = (q + 2) % Q
            d5 = (b * delta5) % F
            return (self._sigma(b, q2, F, Q, r, t, DELTA) + d5) % F

    # ------------------------- Circuit building blocks -------------------------
    @staticmethod
    def _ladder_even(wires: List[int]) -> None:
        Q = len(wires)
        for i in range(0, Q - 1, 2):
            qml.CNOT(wires=[wires[i], wires[i + 1]])

    @staticmethod
    def _ladder_odd(wires: List[int]) -> None:
        Q = len(wires)
        for i in range(1, Q, 2):
            j = (i + 1) % Q
            qml.CNOT(wires=[wires[i], wires[j]])

    def _parity_mixer(self, b: int, wires: List[int]) -> None:
        # U_P^(3) if b even; U_P^(5) if b odd (palindromic -> self-inverse)
        if b % 2 == 0:
            self._ladder_odd(wires)
            self._ladder_even(wires)
            self._ladder_odd(wires)
        else:
            self._ladder_odd(wires)
            self._ladder_even(wires)
            self._ladder_odd(wires)
            self._ladder_even(wires)
            self._ladder_odd(wires)

    def _parity_mixer_dagger(self, b: int, wires: List[int]) -> None:
        # Palindromic sequence -> same as forward
        self._parity_mixer(b=b, wires=wires)

    @staticmethod
    def _apply_Q_b(b: int, wires: List[int]) -> None:
        # Q_b = H^{⊗Q} for even b; Q_b = (S H)^{⊗Q} for odd b (apply H then S)
        for w in wires:
            qml.Hadamard(wires=w)
            if b % 2 == 1:
                qml.S(wires=w)

    @staticmethod
    def _apply_Q_b_dagger(b: int, wires: List[int]) -> None:
        # Q_b^† = H^{⊗Q} for even; Q_b^† = (S H)^† = H S^† for odd
        for w in wires:
            if b % 2 == 1:
                qml.adjoint(qml.S)(wires=w)
            qml.Hadamard(wires=w)

    @staticmethod
    def _apply_C_b(b: int, wires: List[int]) -> None:
        # C_b: conservative scrambler around entangler
        # even b: Identity; odd b: H on even-indexed wires (H_alt)
        if b % 2 == 1:
            for i, w in enumerate(wires):
                if i % 2 == 0:
                    qml.Hadamard(wires=w)

    @staticmethod
    def _apply_C_b_dagger(b: int, wires: List[int]) -> None:
        # H is self-inverse
        OGPSxIXZAXFeatureMap._apply_C_b(b=b, wires=wires)

    def _entangler(self, wires: List[int]) -> None:
        # E_b: RZZ on even edges, then RXX on odd edges (ring-closed)
        Q = len(wires)
        if Q <= 1:
            return
        # Even pairs: (0,1), (2,3), ...
        for i in range(0, Q - 1, 2):
            qml.IsingZZ(phi=self.gamma_z, wires=[wires[i], wires[i + 1]])
        # Odd pairs with ring closure: (1,2), (3,4), ..., (Q-1,0)
        for i in range(1, Q, 2):
            j = (i + 1) % Q
            qml.IsingXX(phi=self.gamma_x, wires=[wires[i], wires[j]])

    # ------------------------- Main feature map -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        assert x.ndim == 1, "x must be 1D"
        F = int(x.shape[0])

        # Device wires
        wires = list(range(self.n_qubits))
        Q = len(wires)
        if Q == 0:
            return

        # Blocks
        default_blocks = math.ceil(F / max(1, 2 * Q))
        B = int(self.n_blocks) if self.n_blocks is not None else default_blocks
        B = max(1, B)

        # Coprime schedule parameters adapted to F
        r = self._ensure_coprime(self._DEF_r, F)
        DELTA = self._ensure_coprime(self._DEF_DELTA, F)
        delta = self._ensure_coprime(self._DEF_delta, F)
        delta3 = self._ensure_coprime(self._DEF_delta3, F)
        delta5 = self._ensure_coprime(self._DEF_delta5, F)
        t = 0

        # Pretransform for parity layer (orthonormal DCT-II)
        y = self._dct_ii_orthonormal(x)

        # Deterministic balanced sign masks
        total = self.repetitions * B * Q
        sY = self._signs_from_lfsr(total, self._seed_y).reshape(self.repetitions, B, Q)
        sZ = self._signs_from_lfsr(total, self._seed_z).reshape(self.repetitions, B, Q)
        sP = self._signs_from_lfsr(total, self._seed_p).reshape(self.repetitions, B, Q)

        # Build circuit: repetitions of B-block unit cell
        for rep in range(self.repetitions):
            for b in range(B):
                # Local uploads (RY then RZ) per wire
                for qi, w in enumerate(wires):
                    idx_sig = self._sigma(b, qi, F, Q, r, t, DELTA)
                    idx_tau = self._tau(b, qi, F, Q, r, t, DELTA, delta)
                    ang_y = self.alpha_y * sY[rep, b, qi] * float(x[idx_sig])
                    ang_z = self.alpha_z * sZ[rep, b, qi] * float(x[idx_tau])
                    qml.RY(phi=ang_y, wires=w)
                    qml.RZ(phi=ang_z, wires=w)

                # Single conjugated parity lift: Q_b^† · U_P^† · (⊗ RZ(α_p s y)) · U_P · Q_b
                self._apply_Q_b_dagger(b=b, wires=wires)
                self._parity_mixer_dagger(b=b, wires=wires)
                for qi, w in enumerate(wires):
                    idx_ts = self._tauS(b, qi, F, Q, r, t, DELTA, delta3, delta5)
                    ang_p = self.alpha_p * sP[rep, b, qi] * float(y[idx_ts])
                    qml.RZ(phi=ang_p, wires=w)
                self._parity_mixer(b=b, wires=wires)
                self._apply_Q_b(b=b, wires=wires)

                # Entangler with conservative scrambler C_b: C_b · E_b · C_b^†
                self._apply_C_b(b=b, wires=wires)
                self._entangler(wires=wires)
                self._apply_C_b_dagger(b=b, wires=wires)

        # No measurements here; state preparation only.
