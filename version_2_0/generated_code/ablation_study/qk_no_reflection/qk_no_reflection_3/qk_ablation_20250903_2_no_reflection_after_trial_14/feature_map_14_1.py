import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class PLETCH_EchoTriCZFeatureMap(BaseFeatureMap):
    """PLET-CH Echo TriCZ: Paley–Legendre Echo with Coherent Heads and Degree‑2 Tri‑Cycle CZ.

    A scalable, qubit-agnostic feature map implementing echo-style linear embeddings
    with structured sparse Paley–Legendre supports and a commuting two-matching CZ entangler.

    Args:
        n_qubits (int): number of qubits (Q)
        heads (int, optional): number of coherent "heads" (angle groupings). Defaults to 3.
        layers (int | None, optional): circuit depth. If None, L = ceil(80 / (2Q)). Defaults to None.
        gamma (float, optional): Z-axis encoding scale. Defaults to np.pi.
        eta (float, optional): X/Y-axis encoding scale. Defaults to np.pi/2.
        support_size (int, optional): nonzero feature count per slot (m ≈ 6). Defaults to 6.
        far_base (int, optional): base for far matching delta: Δ_far(ℓ) = far_base**ℓ mod Q. Defaults to 3.

    Notes:
        - Input x has shape (80,) with values in [0, 1].
        - No measurements are applied; this is a pure feature embedding.
    """

    def __init__(
        self,
        n_qubits: int,
        heads: int = 3,
        layers: int | None = None,
        gamma: float = np.pi,
        eta: float = np.pi / 2,
        support_size: int = 6,
        far_base: int = 3,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.heads: int = max(1, int(heads))
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.support_size: int = max(2, int(support_size))  # ensure enough to split m/2 per sign
        self.far_base: int = max(2, int(far_base))

        # Derived settings
        if layers is None:
            # L = ceil(80 / (2Q)) ensures both halves cover features before reuse
            self.layers: int = max(1, int(math.ceil(self.n_features / (2 * max(1, self.n_qubits)))))
        else:
            self.layers: int = max(1, int(layers))

        # Scale per head to keep dynamic range stable when aggregating heads
        self._head_scale: float = 1.0 / math.sqrt(self.heads)

        # Precompute Paley–Legendre matrix F = H_128 * Diag(D), then prune to 80 columns
        self._F80: np.ndarray = self._build_paley_legendre_80()

        # Stride choices coprime to 80 for Latin-like supports
        self._coprime_strides: List[int] = [a for a in range(1, self.n_features) if math.gcd(a, self.n_features) == 1]
        if not self._coprime_strides:
            self._coprime_strides = [1]

        # Axis base mask from a fixed m-sequence; per head we use a cyclic shift
        self._axis_mask_base: List[bool] = self._mseq_mask(self.n_qubits)

        # Permutation stride for pi_ell; choose a small odd number coprime to Q
        self._pi_stride: int = self._find_coprime_stride(self.n_qubits)

    # ------------------------------ helpers: combinatorics ------------------------------
    def _find_coprime_stride(self, q: int) -> int:
        if q <= 1:
            return 1
        candidates = [3, 5, 7, 9, 11, 13, 15, 17, 19]
        for a in candidates:
            if math.gcd(a, q) == 1:
                return a
        # Fallback to first coprime in range
        for a in range(2, 2 * q + 1):
            if math.gcd(a, q) == 1:
                return a
        return 1

    def _pi_indices(self, layer: int) -> List[int]:
        # Affine permutation pi(q) = (a*q + b) mod Q with a coprime to Q, b = layer
        Q = self.n_qubits
        if Q <= 0:
            return []
        a = self._pi_stride
        b = layer % Q
        return [int((a * q + b) % Q) for q in range(Q)]

    # ------------------------------ helpers: Paley–Legendre ------------------------------
    def _hadamard_sylvester(self, n: int) -> np.ndarray:
        # Construct ±1 Hadamard (unnormalized) of order n=2^k
        if n == 1:
            return np.array([[1]], dtype=np.int8)
        H = np.array([[1]], dtype=np.int8)
        k = int(round(math.log2(n)))
        for _ in range(k):
            H = np.block([[H, H], [H, -H]]).astype(np.int8)
        return H

    def _legendre_symbol_mod_prime(self, j: int, p: int) -> int:
        # Compute (j|p) for odd prime p; define (0|p) = 1 here (Paley convention used in design)
        if j % p == 0:
            return 1
        r = pow(j, (p - 1) // 2, p)
        return 1 if r == 1 else -1

    def _build_paley_legendre_80(self) -> np.ndarray:
        H128 = self._hadamard_sylvester(128)  # ±1 entries
        p = 127
        D = np.ones(128, dtype=np.int8)
        for j in range(1, 128):
            D[j] = self._legendre_symbol_mod_prime(j, p)
        # F = H128 * Diag(D) => column-wise sign flips
        F = (H128 * D[np.newaxis, :]).astype(np.int8)
        # Prune to first 80 columns
        F80 = F[:, : self.n_features].astype(np.int8)
        return F80

    # ------------------------------ helpers: m-sequence axis mask ------------------------------
    def _mseq_mask(self, length: int) -> List[bool]:
        # Use 7-bit LFSR with primitive feedback taps (7,6) => polynomial x^7 + x^6 + 1, period 127
        if length <= 0:
            return []
        seq_len = 127
        state = 0b1111111  # nonzero seed
        taps = (6, 5)  # 0-indexed bits: use bits 6 and 5 for feedback XOR
        out_bits = []
        for _ in range(seq_len):
            # Output bit (LSB)
            out_bits.append(state & 1)
            # Feedback: XOR of tap bits
            fb = ((state >> taps[0]) ^ (state >> taps[1])) & 1
            state = ((state >> 1) | (fb << 6)) & 0b1111111
        mask = [bool(out_bits[i % seq_len]) for i in range(length)]
        return mask

    # ------------------------------ helpers: supports and angles ------------------------------
    def _slot_rows(self, h: int, ell: int, q: int, half: int) -> Tuple[int, int]:
        # Distinct rows for Z and chi encoders; half=0 for A, 1 for B
        # Use modular linear forms to distribute rows evenly across 0..127
        rz_row = (17 * h + 61 * ell + 43 * q + 11 * (half + 1)) % 128
        rchi_row = (37 * h + 29 * ell + 47 * q + 7 * (half + 1)) % 128
        return rz_row, rchi_row

    def _select_support_indices(self, row: int, seed: int, count: int) -> Tuple[List[int], List[int]]:
        # Balanced supports from ± positions of F[row, :], each of size count
        # Use coprime strides with deterministic start offsets from seed
        row_vec = self._F80[row]
        pos_plus = [i for i, v in enumerate(row_vec) if v > 0]
        pos_minus = [i for i, v in enumerate(row_vec) if v < 0]
        # Safety (Hadamard provides ~40 each, but guard anyway)
        count = min(count, len(pos_plus))
        count = min(count, len(pos_minus))
        stride = self._coprime_strides[seed % len(self._coprime_strides)]
        start_plus = (seed * 3 + 5) % max(1, len(pos_plus))
        start_minus = (seed * 7 + 11) % max(1, len(pos_minus))
        plus = [pos_plus[(start_plus + k * stride) % len(pos_plus)] for k in range(count)]
        minus = [pos_minus[(start_minus + k * stride) % len(pos_minus)] for k in range(count)]
        return plus, minus

    def _dot_from_support(self, x: np.ndarray, plus: List[int], minus: List[int]) -> float:
        s_plus = float(np.sum(x[plus])) if plus else 0.0
        s_minus = float(np.sum(x[minus])) if minus else 0.0
        return (s_plus - s_minus) / max(1, self.support_size)

    def _angles_for_slot(
        self,
        x: np.ndarray,
        h: int,
        ell: int,
        q: int,
        half: int,
        axis_is_y: bool,
    ) -> Tuple[float, float]:
        # Compute (theta, phi) for Z and chi respectively for slot (h, ell, q, half)
        rz_row, rchi_row = self._slot_rows(h=h, ell=ell, q=q, half=half)
        # independent seeds for Z/chi to decorrelate supports
        seed_z = (rz_row + 13 * h + 17 * ell + 19 * q + 23 * half) & 0x7FFFFFFF
        seed_c = (rchi_row + 29 * h + 31 * ell + 37 * q + 41 * half) & 0x7FFFFFFF
        m_half = self.support_size // 2
        plus_z, minus_z = self._select_support_indices(rz_row, seed_z, m_half)
        plus_c, minus_c = self._select_support_indices(rchi_row, seed_c, m_half)
        val_z = self._dot_from_support(x, plus_z, minus_z)
        val_c = self._dot_from_support(x, plus_c, minus_c)
        theta = 0.5 * self.gamma * val_z * self._head_scale
        phi = 0.5 * self.eta * val_c * self._head_scale
        # axis_is_y is consumed by the caller to select RX or RY; angle value identical
        return theta, phi

    # ------------------------------ helpers: entangler ------------------------------
    def _entangler_layer(self, permuted_wires: List[int], layer: int) -> None:
        Q = len(permuted_wires)
        if Q < 2:
            return
        # Matching 1: ring nearest-neighbour pairs
        for i in range(0, Q - (Q % 2), 2):
            a = permuted_wires[i]
            b = permuted_wires[(i + 1) % Q]
            qml.CZ(wires=[a, b])
        # Matching 2: distance-2 on even layers, far on odd layers
        if layer % 2 == 0:
            # distance-2 pairs
            for i in range(0, Q - (Q % 2), 2):
                a = permuted_wires[i]
                b = permuted_wires[(i + 2) % Q]
                if a != b:
                    qml.CZ(wires=[a, b])
        else:
            # far matching with Δ_far(ℓ) = g^ℓ mod Q (use ℓ+1 to avoid delta=1 at ℓ=0)
            delta = pow(self.far_base, layer + 1, Q)
            if delta in (0, 1):
                delta = 2 % Q if Q > 2 else 1
            for i in range(0, Q - (Q % 2), 2):
                a = permuted_wires[i]
                b = permuted_wires[(i + delta) % Q]
                if a != b:
                    qml.CZ(wires=[a, b])

    # ------------------------------ main feature map ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the PLET-CH Echo TriCZ feature map.
        The input data is decomposed into 80 PCA features.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Basic validation and clipping for numerical safety
        if x is None:
            raise ValueError("Input x must not be None.")
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.n_features:
            raise ValueError(f"Expected x of shape (80,), got {x.shape}.")
        # Optional clamp to [0,1]
        x = np.clip(x, 0.0, 1.0)

        Q = self.n_qubits
        L = self.layers

        # Hadamard priming
        for w in range(Q):
            qml.Hadamard(wires=w)

        # Echo layers
        for ell in range(L):
            pi = self._pi_indices(ell)

            # Half A: RZ then Rchi for all heads, shared entangler, Half B: Rchi then RZ
            # Half A encoders (aggregate heads around shared entangler)
            for h in range(self.heads):
                for q in range(Q):
                    wire = pi[q]
                    # Axis mask with head-dependent cyclic shift; Half A uses mask as-is
                    axis_is_y = self._axis_mask_base[(q + h) % Q] if Q > 0 else True
                    theta, phi = self._angles_for_slot(x=x, h=h, ell=ell, q=q, half=0, axis_is_y=axis_is_y)
                    # Apply RZ then Rχ
                    qml.RZ(phi=theta, wires=wire)
                    if axis_is_y:
                        qml.RY(phi=phi, wires=wire)
                    else:
                        qml.RX(phi=phi, wires=wire)

            # Degree-2 commuting entangler
            self._entangler_layer(permuted_wires=pi, layer=ell)

            # Half B encoders: use complement axis mask; apply Rχ then RZ
            for h in range(self.heads):
                for q in range(Q):
                    wire = pi[q]
                    axis_is_y = self._axis_mask_base[(q + h) % Q] if Q > 0 else True
                    axis_is_y_B = not axis_is_y  # complement mask
                    theta, phi = self._angles_for_slot(x=x, h=h, ell=ell, q=q, half=1, axis_is_y=axis_is_y_B)
                    if axis_is_y_B:
                        qml.RY(phi=phi, wires=wire)
                    else:
                        qml.RX(phi=phi, wires=wire)
                    qml.RZ(phi=theta, wires=wire)
