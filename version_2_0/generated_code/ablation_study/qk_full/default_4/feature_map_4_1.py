import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional
import math


class LCWHIPMultiPVFeatureMap(BaseFeatureMap):
    """LC‑WHIP‑MultiP‑V: Legendre‑Chirped WHIP with Large‑Prime Windows and Empirical Validation.

    This feature map implements deterministic Legendre masks, chirped per-layer scaling, a fixed
    Walsh-like ±1 projection bank, and cyclic stride scheduling. It is qubit-count agnostic.

    Args:
        n_qubits (int): number of qubits
        layers (Optional[int], optional): circuit depth (number of logical layers). If None,
            it is set to ceil(bank_size / n_qubits). Defaults to None.
        bank_size (int, optional): size of the fixed projection-bank F. Defaults to 80.
        prime_P (int, optional): prime modulus for Legendre sequence. Defaults to 409.
        shift_stride (int, optional): modular shift stride σ (co-prime to prime_P). Defaults to 7.
        schedule_stride (int, optional): cyclic scheduling stride σ_sched (co-prime to bank_size). Defaults to 9.
        delta (float, optional): chirp strength δ for per-layer scale. Defaults to 0.30.
        angle_scale (float, optional): overall rotation scale for RZ angles. Defaults to np.pi.
        entangling_angle (float, optional): ZZ entangling angle for ring IsingZZ. Defaults to -np.pi / 2
            which implements exp(+i π/4 Z⊗Z) up to a global phase.

    Notes:
        - Expects input x \in [0,1]^{80}. Internally centered: x_c = x - 0.5.
        - Bank rows are generated from a Sylvester-Hadamard of size >= max(bank_size, 80), then
          truncated to 80 columns to form ±1 rows of length 80.
        - Scheduling uses k(t, q) = (t * schedule_stride + q) mod bank_size.
        - Angles per qubit: θ_q^{(t)} = angle_scale * s_t * <w_{k(t,q)} ⊙ c^{(t)}, x_c> / sqrt(80).
    """

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        bank_size: int = 80,
        prime_P: int = 409,
        shift_stride: int = 7,
        schedule_stride: int = 9,
        delta: float = 0.30,
        angle_scale: float = np.pi,
        entangling_angle: float = -np.pi / 2,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.bank_size: int = int(bank_size)
        self.prime_P: int = int(prime_P)
        self.shift_stride: int = int(shift_stride)
        self.schedule_stride: int = int(schedule_stride)
        self.delta: float = float(delta)
        self.angle_scale: float = float(angle_scale)
        self.entangling_angle: float = float(entangling_angle)

        # Derived defaults and constants
        if layers is None:
            self.layers: int = int(math.ceil(self.bank_size / max(1, self.n_qubits)))
        else:
            self.layers: int = int(layers)

        # Golden ratio related constant φ = (sqrt(5)-1)/2
        self._phi: float = (math.sqrt(5.0) - 1.0) / 2.0

        # Ensure strides are co-prime with their moduli; if not, adjust minimally.
        self.schedule_stride = self._make_coprime(self.schedule_stride, self.bank_size)
        self.shift_stride = self._make_coprime(self.shift_stride, self.prime_P)

        # Precompute deterministic bank and per-layer masks/scales
        self._bank_rows: np.ndarray = self._build_walsh_bank(
            rows=self.bank_size, cols=80
        )  # shape (M,80) with entries in {+1,-1}
        self._mask_signs: np.ndarray = self._build_legendre_masks(
            layers=self.layers, length=80, P=self.prime_P, stride=self.shift_stride
        )  # shape (layers,80) in {+1,-1}
        self._scales: np.ndarray = self._build_chirp_scales(
            layers=self.layers, delta=self.delta, phi=self._phi
        )  # shape (layers,)

    # ========================
    # Helper builders
    # ========================
    def _make_coprime(self, a: int, m: int) -> int:
        a = int(a) % m if m > 0 else int(a)
        if m <= 1:
            return a
        g = math.gcd(a, m)
        if g == 1 and a != 0:
            return a
        # Find nearest positive integer co-prime to m
        cand = 1
        while math.gcd(cand, m) != 1:
            cand += 1
        return cand % m

    def _next_pow2(self, n: int) -> int:
        if n <= 1:
            return 1
        return 1 << (int(n - 1).bit_length())

    def _hadamard(self, n: int) -> np.ndarray:
        # Sylvester construction; n must be power of two
        if n == 1:
            return np.array([[1]], dtype=np.int8)
        H = np.array([[1]], dtype=np.int8)
        k = 1
        while k < n:
            top = np.concatenate([H, H], axis=1)
            bottom = np.concatenate([H, -H], axis=1)
            H = np.concatenate([top, bottom], axis=0)
            k <<= 1
        return H

    def _build_walsh_bank(self, rows: int, cols: int) -> np.ndarray:
        # Build a Hadamard of size >= max(rows, cols), then take first `rows` rows and first `cols` cols
        size = max(rows, cols)
        Hn = self._hadamard(self._next_pow2(size)).astype(np.int8)
        bank = Hn[:rows, :cols]
        # Ensure bank contains only ±1
        bank[bank == 0] = 1
        return bank.astype(np.int8)

    def _legendre_symbol(self, a: int, p: int) -> int:
        if a % p == 0:
            return 1  # deterministic zero → +1 mapping
        # Euler's criterion: a^((p-1)/2) mod p ∈ {1, p-1}
        ls = pow(a, (p - 1) // 2, p)
        return 1 if ls == 1 else -1

    def _build_legendre_masks(self, layers: int, length: int, P: int, stride: int) -> np.ndarray:
        masks = np.empty((layers, length), dtype=np.int8)
        for t in range(layers):
            tau = (t * stride) % P
            vec = np.empty(length, dtype=np.int8)
            for j in range(length):
                y = (j + 1 + tau) % P
                vec[j] = 1 if self._legendre_symbol(y, P) == 1 else -1
            masks[t, :] = vec
        return masks

    def _build_chirp_scales(self, layers: int, delta: float, phi: float) -> np.ndarray:
        s = np.empty(layers, dtype=np.float64)
        for t in range(layers):
            frac = (t * phi) % 1.0
            s[t] = 1.0 + delta * (2.0 * frac - 1.0)
        return s

    # ========================
    # Feature-map circuit
    # ========================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare input vector (length 80), center to [-0.5, 0.5]
        x = np.asarray(x).reshape(-1)
        if x.size < 80:
            x_pad = np.zeros(80, dtype=np.float64)
            x_pad[: x.size] = x
            x = x_pad
        elif x.size > 80:
            x = x[:80]
        x_c = x.astype(np.float64) - 0.5

        Q = self.n_qubits
        M = self.bank_size
        sqrtN = math.sqrt(80.0)

        # Generate angles layer-by-layer and apply the unitary blocks
        for t in range(self.layers):
            # H^{\otimes Q}
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Precompute masked input for this layer: c^{(t)} ⊙ x_c
            masked_x = self._mask_signs[t, :].astype(np.float64) * x_c
            scale_t = self._scales[t]

            # Per-qubit RZ angles θ_q^{(t)}
            thetas = np.empty(Q, dtype=np.float64)
            for q in range(Q):
                k = (t * self.schedule_stride + q) % M
                dot = float(self._bank_rows[k, :].astype(np.float64) @ masked_x) / sqrtN
                thetas[q] = self.angle_scale * scale_t * dot

            # Apply parameterized RZ on each qubit
            for q in range(Q):
                qml.RZ(phi=float(thetas[q]), wires=q)

            # Ring entangling with IsingZZ
            for q in range(Q):
                q_next = (q + 1) % Q
                qml.IsingZZ(phi=self.entangling_angle, wires=[q, q_next])

            # Local RX to close the block
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
