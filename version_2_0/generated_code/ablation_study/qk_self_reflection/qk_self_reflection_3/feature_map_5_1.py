import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Optional, List


class OGPSxPS5AXFeatureMap(BaseFeatureMap):
    """OGP‑Sx‑PS5‑AX (refined) feature map.

    - Single conjugated parity lift per block with axis-rotated parities
    - Local uploads RY/RZ with balanced sign masks
    - Global orthonormal DCT-II pretransform for parity inputs
    - CZ brickwork entangler
    - Schedule-robust coprime indexers

    Args:
        n_qubits (int): number of available qubits (Q). If use_ancilla is True, one qubit is reserved as ancilla.
        n_blocks (Optional[int], optional): number of encoding blocks B. If None, uses ceil(F/(2*Q_data)). Defaults to None.
        repetitions (int, optional): repeat the B blocks this many times to increase depth. Defaults to 1.
        use_ancilla (bool, optional): enable ancilla reservation (last wire). Defaults to False.
        ancilla_wire (Optional[int], optional): explicit ancilla wire index if use_ancilla is True. Defaults to None (uses last wire).
        alpha_y (float, optional): scale for RY uploads. Defaults to pi/2.
        alpha_z (float, optional): scale for local RZ uploads. Defaults to pi/(2*sqrt(2)).
        alpha_p (float, optional): scale for parity-lift RZs (on conjugated basis). Defaults to pi/phi.
    """

    # Fixed schedule defaults (chosen coprime to F=80; adjusted on-the-fly for other F)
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
        use_ancilla: bool = False,
        ancilla_wire: Optional[int] = None,
        alpha_y: float = math.pi / 2.0,
        alpha_z: float = math.pi / (2.0 * math.sqrt(2.0)),
        alpha_p: float = math.pi / ((1.0 + math.sqrt(5.0)) / 2.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: Optional[int] = n_blocks
        self.repetitions: int = max(1, int(repetitions))
        self.use_ancilla: bool = bool(use_ancilla)
        self.ancilla_wire: Optional[int] = ancilla_wire
        self.alpha_y: float = float(alpha_y)
        self.alpha_z: float = float(alpha_z)
        self.alpha_p: float = float(alpha_p)

        # precomputed cache for DCT matrices by feature dimension
        self._dct_cache: dict[int, np.ndarray] = {}

        # seeds for LFSR-based balanced sign masks
        self._seed_y: int = 0xACE1
        self._seed_z: int = 0xBEEF
        self._seed_p: int = 0xC0DE

    # ------------------------- Helper utilities -------------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        return math.gcd(a, b)

    @staticmethod
    def _ensure_coprime(val: int, mod: int) -> int:
        # Increment until coprime with mod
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
        # Orthonormal DCT-II. y_k = sqrt(2/F) * sum_{n=0}^{F-1} x_n cos(pi/F * (n+0.5) * k)
        # with y_0 further scaled by 1/sqrt(2)
        F = x.shape[0]
        if F not in self._dct_cache:
            n = np.arange(F).reshape(-1, 1)
            k = np.arange(F).reshape(1, -1)
            scale = np.sqrt(2.0 / F)
            mat = scale * np.cos(np.pi / F * (n + 0.5) * k)
            mat[:, 0] = mat[:, 0] / np.sqrt(2.0)
            self._dct_cache[F] = mat
        return self._dct_cache[F].T @ x  # shape (F,)

    @staticmethod
    def _lfsr_bits(length: int, seed: int = 0xACE1) -> List[int]:
        # 16-bit maximal LFSR (taps at 16,14,13,11)
        # Returns list of bits (0/1)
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
        # map bit 0 -> -1, bit 1 -> +1, roughly balanced
        return np.array([1 if b == 1 else -1 for b in bits], dtype=float)

    @staticmethod
    def _apply_entangler(qwires: List[int]) -> None:
        Q = len(qwires)
        if Q <= 1:
            return
        # P_even: (0,1), (2,3), ...
        for i in range(0, Q - 1, 2):
            qml.CZ(wires=[qwires[i], qwires[i + 1]])
        # P_odd with ring closure: (1,2), (3,4), ..., (Q-1,0)
        for i in range(1, Q, 2):
            j = (i + 1) % Q
            qml.CZ(wires=[qwires[i], qwires[j]])

    @staticmethod
    def _apply_scrambler(b: int, qwires: List[int]) -> None:
        # Q_b: even b -> H on even wires; odd b -> H then S on odd wires (maps Z -> Y under conjugation)
        for q in range(len(qwires)):
            w = qwires[q]
            if b % 2 == 0:
                if q % 2 == 0:
                    qml.Hadamard(wires=w)
            else:
                if q % 2 == 1:
                    qml.Hadamard(wires=w)
                    qml.S(wires=w)

    @staticmethod
    def _apply_scrambler_dagger(b: int, qwires: List[int]) -> None:
        for q in range(len(qwires)):
            w = qwires[q]
            if b % 2 == 0:
                if q % 2 == 0:
                    qml.Hadamard(wires=w)
            else:
                if q % 2 == 1:
                    # inverse of (H then S) is (S^† then H)
                    qml.adjoint(qml.S)(wires=w)
                    qml.Hadamard(wires=w)

    @staticmethod
    def _ladder_even(qwires: List[int]) -> None:
        # L_even: CNOT(2k -> 2k+1)
        Q = len(qwires)
        for k in range(0, Q - 1, 2):
            qml.CNOT(wires=[qwires[k], qwires[k + 1]])

    @staticmethod
    def _ladder_odd(qwires: List[int]) -> None:
        # L_odd: CNOT(2k+1 -> 2k+2 mod Q)
        Q = len(qwires)
        for i in range(1, Q, 2):
            j = (i + 1) % Q
            qml.CNOT(wires=[qwires[i], qwires[j]])

    def _apply_parity_mixer(self, b: int, qwires: List[int]) -> None:
        # U_P^(3) for even b; U_P^(5) for odd b
        if b % 2 == 0:
            # L_odd · L_even · L_odd
            self._ladder_odd(qwires)
            self._ladder_even(qwires)
            self._ladder_odd(qwires)
        else:
            # L_odd · L_even · L_odd · L_even · L_odd
            self._ladder_odd(qwires)
            self._ladder_even(qwires)
            self._ladder_odd(qwires)
            self._ladder_even(qwires)
            self._ladder_odd(qwires)

    def _apply_parity_mixer_dagger(self, b: int, qwires: List[int]) -> None:
        # Inverse: apply the same ladders in reverse order
        if b % 2 == 0:
            self._ladder_odd(qwires)
            self._ladder_even(qwires)
            self._ladder_odd(qwires)
        else:
            self._ladder_odd(qwires)
            self._ladder_even(qwires)
            self._ladder_odd(qwires)
            self._ladder_even(qwires)
            self._ladder_odd(qwires)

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

    # ------------------------- Main feature map -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Validate and extract sizes
        assert x.ndim == 1, "x must be a 1D array"
        F = int(x.shape[0])

        # Choose data wires and optional ancilla
        Q_total = self.n_qubits
        if self.use_ancilla:
            anc = self.ancilla_wire if self.ancilla_wire is not None else (Q_total - 1)
            data_wires = [w for w in range(Q_total) if w != anc]
        else:
            anc = None
            data_wires = list(range(Q_total))
        Q = len(data_wires)
        if Q == 0:
            return

        # Depth selection
        default_blocks = math.ceil(F / max(1, 2 * Q))
        B = int(self.n_blocks) if self.n_blocks is not None else default_blocks
        B = max(1, B)

        # Coprime parameters (adjusted if F changes)
        r = self._ensure_coprime(self._DEF_r, F)
        DELTA = self._ensure_coprime(self._DEF_DELTA, F)
        delta = self._ensure_coprime(self._DEF_delta, F)
        delta3 = self._ensure_coprime(self._DEF_delta3, F)
        delta5 = self._ensure_coprime(self._DEF_delta5, F)
        t = 0  # base offset

        # Pretransform for parity layer (orthonormal DCT-II)
        y = self._dct_ii_orthonormal(x)

        # Prepare balanced sign masks via LFSR (deterministic)
        total_slots = self.repetitions * B * Q
        sY = self._signs_from_lfsr(total_slots, self._seed_y).reshape(self.repetitions, B, Q)
        sZ = self._signs_from_lfsr(total_slots, self._seed_z).reshape(self.repetitions, B, Q)
        sP = self._signs_from_lfsr(total_slots, self._seed_p).reshape(self.repetitions, B, Q)

        # Apply blocks
        for rep in range(self.repetitions):
            for b in range(B):
                # Local uploads per wire
                for qi, w in enumerate(data_wires):
                    sig_idx = self._sigma(b, qi, F, Q, r, t, DELTA)
                    tau_idx = self._tau(b, qi, F, Q, r, t, DELTA, delta)
                    angle_y = self.alpha_y * sY[rep, b, qi] * float(x[sig_idx])
                    angle_z = self.alpha_z * sZ[rep, b, qi] * float(x[tau_idx])
                    qml.RY(phi=angle_y, wires=w)
                    qml.RZ(phi=angle_z, wires=w)

                # Axis-rotating Clifford scrambler Q_b
                self._apply_scrambler(b=b, qwires=data_wires)

                # Parity mixer U_{P,b}
                self._apply_parity_mixer(b=b, qwires=data_wires)

                # Single orthogonal parity lift (RZs) in the conjugated basis
                for qi, w in enumerate(data_wires):
                    tS_idx = self._tauS(b, qi, F, Q, r, t, DELTA, delta3, delta5)
                    angle_p = self.alpha_p * sP[rep, b, qi] * float(y[tS_idx])
                    qml.RZ(phi=angle_p, wires=w)

                # Uncompute parity mixer
                self._apply_parity_mixer_dagger(b=b, qwires=data_wires)

                # Unscramble
                self._apply_scrambler_dagger(b=b, qwires=data_wires)

                # CZ brickwork entangler
                self._apply_entangler(qwires=data_wires)

        # Note: No measurements here; this method prepares the feature state only.
