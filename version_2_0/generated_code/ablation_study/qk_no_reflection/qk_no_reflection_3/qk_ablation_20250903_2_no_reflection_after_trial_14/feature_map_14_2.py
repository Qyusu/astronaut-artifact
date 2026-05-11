import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class SPHE_Echo_CZ2TriFeatureMap(BaseFeatureMap):
    """SPHE‑Echo CZ2Tri: Sparse Phase Hypergraph Echo with Degree‑2 CZ and optional 3‑body phases.

    Device-agnostic feature map with echo ordering, Paley–Legendre sparse uploads, and
    commuting degree-2 CZ unions. Optionally injects a sparse 3-body diagonal phase every
    third layer to uplift 3-body parities.

    Args:
        n_qubits (int): number of qubits (Q)
        heads (int, optional): number of coherent heads aggregated around shared entanglers. Defaults to 3.
        layers (int | None, optional): circuit depth; if None, L = ceil(80 / (2Q)). Defaults to None.
        gamma (float, optional): Z-axis encoding scale. Defaults to np.pi.
        eta (float, optional): X/Y-axis encoding scale. Defaults to np.pi/2.
        support_size (int, optional): nonzero feature count per slot (m ≈ 6). Defaults to 6.
        far_base (int, optional): base for far matching Δ_far(ℓ) = far_base**ℓ mod Q. Defaults to 3.
        use_three_body (bool, optional): enable sparse 3-body diagonal phase insertion. Defaults to True.
        zeta (float, optional): 3-body phase strength ζ in e^{-i ζ Z_i Z_j Z_k}. Defaults to np.pi/16.
        three_body_period (int, optional): apply 3-body phase every this many layers. Defaults to 3.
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
        use_three_body: bool = True,
        zeta: float = np.pi / 16,
        three_body_period: int = 3,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.heads: int = max(1, int(heads))
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.support_size: int = max(2, int(support_size))  # ensure split m/2
        self.far_base: int = max(2, int(far_base))
        self.use_three_body: bool = bool(use_three_body)
        self.zeta: float = float(zeta)
        self.three_body_period: int = max(1, int(three_body_period))

        # depth default: L = ceil(80 / (2Q))
        if layers is None:
            self.layers: int = max(1, int(math.ceil(self.n_features / (2 * max(1, self.n_qubits)))))
        else:
            self.layers: int = max(1, int(layers))

        # normalization when aggregating multiple heads
        self._head_scale: float = 1.0 / math.sqrt(self.heads)

        # Paley–Legendre matrix F80 = H128 * Diag(D) with Legendre modulation, pruned to 80 columns
        self._F80: np.ndarray = self._build_paley_legendre_80()

        # coprime strides with respect to 80 for Latin-like support selection
        self._coprime_strides: List[int] = [a for a in range(1, self.n_features) if math.gcd(a, self.n_features) == 1]
        if not self._coprime_strides:
            self._coprime_strides = [1]

        # axis mask base from a short m-sequence; per head we use cyclic shifts
        self._axis_mask_base: List[bool] = self._mseq_mask(self.n_qubits)

        # stride for affine permutation pi_ell(q) = (a*q + b) mod Q with gcd(a,Q)=1
        self._pi_stride: int = self._find_coprime_stride(self.n_qubits)

    # ------------------------------ Paley–Legendre construction ------------------------------
    def _hadamard_sylvester(self, n: int) -> np.ndarray:
        if n == 1:
            return np.array([[1]], dtype=np.int8)
        H = np.array([[1]], dtype=np.int8)
        k = int(round(math.log2(n)))
        for _ in range(k):
            H = np.block([[H, H], [H, -H]]).astype(np.int8)
        return H

    def _legendre_symbol_mod_prime(self, j: int, p: int) -> int:
        if j % p == 0:
            return 1
        r = pow(j, (p - 1) // 2, p)
        return 1 if r == 1 else -1

    def _build_paley_legendre_80(self) -> np.ndarray:
        H128 = self._hadamard_sylvester(128)
        p = 127
        D = np.ones(128, dtype=np.int8)
        for j in range(1, 128):
            D[j] = self._legendre_symbol_mod_prime(j, p)
        F = (H128 * D[np.newaxis, :]).astype(np.int8)
        return F[:, : self.n_features].astype(np.int8)

    # ------------------------------ combinatorics and masks ------------------------------
    def _mseq_mask(self, length: int) -> List[bool]:
        if length <= 0:
            return []
        seq_len = 127
        state = 0b1111111  # nonzero seed
        taps = (6, 5)  # feedback from bits 6 and 5 (x^7 + x^6 + 1)
        out_bits = []
        for _ in range(seq_len):
            out_bits.append(state & 1)
            fb = ((state >> taps[0]) ^ (state >> taps[1])) & 1
            state = ((state >> 1) | (fb << 6)) & 0b1111111
        return [bool(out_bits[i % seq_len]) for i in range(length)]

    def _find_coprime_stride(self, q: int) -> int:
        if q <= 1:
            return 1
        for a in [3, 5, 7, 9, 11, 13, 15, 17, 19]:
            if math.gcd(a, q) == 1:
                return a
        for a in range(2, 2 * q + 1):
            if math.gcd(a, q) == 1:
                return a
        return 1

    def _pi_indices(self, layer: int) -> List[int]:
        Q = self.n_qubits
        if Q <= 0:
            return []
        a = self._pi_stride
        b = layer % Q
        return [int((a * q + b) % Q) for q in range(Q)]

    # ------------------------------ DSU supports and angles ------------------------------
    def _slot_rows(self, h: int, ell: int, q: int, half: int) -> Tuple[int, int]:
        # Distinct rows for Z and chi encoders; half=0 (A), 1 (B)
        rz_row = (17 * h + 61 * ell + 43 * q + 11 * (half + 1)) % 128
        rchi_row = (37 * h + 29 * ell + 47 * q + 7 * (half + 1)) % 128
        return rz_row, rchi_row

    def _select_support_indices(self, row: int, seed: int, count: int) -> Tuple[List[int], List[int]]:
        row_vec = self._F80[row]
        pos_plus = [i for i, v in enumerate(row_vec) if v > 0]
        pos_minus = [i for i, v in enumerate(row_vec) if v < 0]
        count = min(count, len(pos_plus), len(pos_minus))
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
    ) -> Tuple[float, float]:
        rz_row, rchi_row = self._slot_rows(h=h, ell=ell, q=q, half=half)
        seed_z = (rz_row + 13 * h + 17 * ell + 19 * q + 23 * half) & 0x7FFFFFFF
        seed_c = (rchi_row + 29 * h + 31 * ell + 37 * q + 41 * half) & 0x7FFFFFFF
        m_half = self.support_size // 2
        plus_z, minus_z = self._select_support_indices(rz_row, seed_z, m_half)
        plus_c, minus_c = self._select_support_indices(rchi_row, seed_c, m_half)
        val_z = self._dot_from_support(x, plus_z, minus_z)
        val_c = self._dot_from_support(x, plus_c, minus_c)
        theta = 0.5 * self.gamma * val_z * self._head_scale
        phi = 0.5 * self.eta * val_c * self._head_scale
        return theta, phi

    # ------------------------------ entanglers ------------------------------
    def _entangler_layer(self, permuted_wires: List[int], layer: int) -> None:
        Q = len(permuted_wires)
        if Q < 2:
            return
        used_pairs = set()
        # Matching 1: ring nearest-neighbour (disjoint): (0,1), (2,3), ...
        for i in range(0, Q - (Q % 2), 2):
            a = permuted_wires[i]
            b = permuted_wires[(i + 1) % Q]
            pair = tuple(sorted((a, b)))
            if a != b and pair not in used_pairs:
                qml.CZ(wires=[a, b])
                used_pairs.add(pair)
        # Matching 2: distance-2 (even layers) or far (odd layers)
        if layer % 2 == 0:
            for i in range(0, Q - (Q % 2), 2):
                a = permuted_wires[i]
                b = permuted_wires[(i + 2) % Q]
                pair = tuple(sorted((a, b)))
                if a != b and pair not in used_pairs:
                    qml.CZ(wires=[a, b])
                    used_pairs.add(pair)
        else:
            delta = pow(self.far_base, layer + 1, Q)
            if delta in (0, 1):
                delta = 2 % Q if Q > 2 else 1
            for i in range(0, Q - (Q % 2), 2):
                a = permuted_wires[i]
                b = permuted_wires[(i + delta) % Q]
                pair = tuple(sorted((a, b)))
                if a != b and pair not in used_pairs:
                    qml.CZ(wires=[a, b])
                    used_pairs.add(pair)

    def _three_body_layer(self, permuted_wires: List[int], layer: int) -> None:
        if not self.use_three_body:
            return
        Q = len(permuted_wires)
        if Q < 3:
            return
        if (layer + 1) % self.three_body_period != 0:
            return
        delta = pow(self.far_base, layer + 1, Q)
        if delta in (0, 1):
            delta = 2 % Q if Q > 2 else 1
        used = set()
        theta = 2.0 * self.zeta  # MultiRZ(θ) = exp(-i θ/2 Z⊗n) => θ = 2ζ
        max_k = Q // 2
        for k in range(max_k):
            i0 = (2 * k) % Q
            i1 = (2 * k + 1) % Q
            i2 = (2 * k + delta) % Q
            a = permuted_wires[i0]
            b = permuted_wires[i1]
            c = permuted_wires[i2]
            if len({a, b, c}) < 3:
                continue
            if a in used or b in used or c in used:
                continue
            qml.MultiRZ(theta=theta, wires=[a, b, c])
            used.update([a, b, c])

    # ------------------------------ main feature map ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the SPHE‑Echo CZ2Tri feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            raise ValueError("Input x must not be None.")
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.n_features:
            raise ValueError(f"Expected x of shape (80,), got {x.shape}.")
        x = np.clip(x, 0.0, 1.0)

        Q = self.n_qubits
        L = self.layers

        # Priming: H⊗Q
        for w in range(Q):
            qml.Hadamard(wires=w)

        # Echo layers with shared entanglers
        for ell in range(L):
            pi = self._pi_indices(ell)

            # Half A: RZ then Rχ for all heads
            for h in range(self.heads):
                for q in range(Q):
                    wire = pi[q]
                    theta, phi = self._angles_for_slot(x=x, h=h, ell=ell, q=q, half=0)
                    qml.RZ(phi=theta, wires=wire)
                    # axis mask per head with cyclic shift; Half A uses mask as-is
                    axis_is_y = self._axis_mask_base[(q + h) % Q] if Q > 0 else True
                    if axis_is_y:
                        qml.RY(phi=phi, wires=wire)
                    else:
                        qml.RX(phi=phi, wires=wire)

            # Degree‑2 commuting entangler
            self._entangler_layer(permuted_wires=pi, layer=ell)

            # Optional 3‑body diagonal injection (commutes with CZ)
            self._three_body_layer(permuted_wires=pi, layer=ell)

            # Half B: Rχ then RZ; complement axis mask
            for h in range(self.heads):
                for q in range(Q):
                    wire = pi[q]
                    theta, phi = self._angles_for_slot(x=x, h=h, ell=ell, q=q, half=1)
                    axis_is_y = self._axis_mask_base[(q + h) % Q] if Q > 0 else True
                    axis_is_y_B = not axis_is_y
                    if axis_is_y_B:
                        qml.RY(phi=phi, wires=wire)
                    else:
                        qml.RX(phi=phi, wires=wire)
                    qml.RZ(phi=theta, wires=wire)
