import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, ceil
from typing import List, Tuple


class LDPairV12FeatureMap(BaseFeatureMap):
    """LD-PAIR v1.2 — Rationalized Micro‑Dither with Deterministic Hash Scaling and Exact Frequency Diagnostics

    This feature map implements the LD-PAIR v1.2 idea with:
    - Deterministic rational micro-dither via small integer hashing per (axis, layer, feature)
    - Layered encoding with axis switching mid-way
    - Sparse linear RZZ entanglers on odd layers (pairwise ring with coprime stride)
    - Lightweight layer mixing and diagonal phases to improve spread

    Notes:
    - Works with any number of qubits (dynamic wiring)
    - Designed for inputs x of shape (F,) with F features (default MNIST-PCA F=80)
    - No measurements are performed; this is a pure feature-state preparation
    """

    def __init__(self, n_qubits: int, epsilon: float = 1 / 32, use_rzz: bool = True, use_mixing: bool = True) -> None:
        """Initialize the LD-PAIR v1.2 feature map.

        Args:
            n_qubits (int): number of qubits
            epsilon (float, optional): micro-dither strength (dyadic in {1/64, 1/32, 1/16, 1/8, 1/4}). Defaults to 1/32.
            use_rzz (bool, optional): include linear RZZ entanglers on odd layers. Defaults to True.
            use_mixing (bool, optional): include lightweight CZ mixing each layer. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = n_qubits
        self.epsilon: float = epsilon
        self.use_rzz: bool = use_rzz
        self.use_mixing: bool = use_mixing

        # deterministic hashing constants
        self._P: int = 257  # prime modulus
        self._g: int = 3    # primitive base
        self._H: int = 7    # hash bound (h in [-H, H])
        self._allowed_eps = {1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4}
        if self.epsilon not in self._allowed_eps:
            # set to robust default without raising error
            self.epsilon = 1 / 32

        # global scaling of raw features before encoding (3σ -> π/2 heuristic)
        self._s: float = np.pi / 6

        # axis coefficients (kept fixed as per design)
        self._alpha_A: float = np.pi / 2
        self._beta_A: float = np.pi
        self._alpha_B: float = np.pi / np.sqrt(2)
        self._beta_B: float = np.pi / np.sqrt(3)
        self._gamma: float = np.pi / 4  # RZZ strength

    # -------------------------- helper utilities --------------------------
    def _kappa(self, axis: str, layer: int) -> int:
        """Axis-specific layer offset κ_a(ℓ)."""
        if axis == "x":
            return 2 * layer - 1
        if axis == "y":
            return 3 * layer
        if axis == "z":
            return 5 * layer
        if axis == "zp":
            return 7 * layer
        return layer

    def _hash_int(self, axis: str, layer: int, feat_index_one_based: int) -> int:
        """Compute h_{a,ℓ}(f) in [-H, H] deterministically.

        Args:
            axis: one of {"x", "y", "z", "zp"}
            layer: positive layer index (1-based within its half)
            feat_index_one_based: feature index starting at 1
        """
        kappa = self._kappa(axis, layer)
        exp_arg = feat_index_one_based + kappa
        raw = pow(self._g, exp_arg, self._P)
        h = (raw % (2 * self._H + 1)) - self._H
        return int(h)

    def _r_factor(self, axis: str, layer: int, feat_index_zero_based: int) -> float:
        """Compute r_{a,ℓ,f} = 1 + ε * h/H"""
        f1 = feat_index_zero_based + 1
        h = self._hash_int(axis=axis, layer=layer, feat_index_one_based=f1)
        return 1.0 + self.epsilon * (h / self._H)

    def _sigma(self, layer: int, j_wire: int, F: int) -> int:
        """σ_ℓ(j): map (layer, local wire j) -> feature index (0-based)."""
        return ((layer - 1) * self.n_qubits + j_wire) % F

    def _coprime_stride(self, Q: int, start_from: int = 1) -> int:
        """Smallest d >= start_from with gcd(d, Q) == 1."""
        d = max(1, start_from)
        while True:
            if gcd(d, Q) == 1:
                return d
            d += 1

    def _pairs_for_stride(self, Q: int, d: int) -> List[Tuple[int, int]]:
        """Unique pairs (j, (j+d) mod Q) with j < (j+d) mod Q."""
        pairs = []
        for j in range(Q):
            k = (j + d) % Q
            if j < k:
                pairs.append((j, k))
        return pairs

    # ----------------------------- main circuit ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        F = int(x.shape[0])
        # total layers: L = 2 * ceil(F / Q)
        L = 2 * ceil(F / Q)

        # scaled features (global s factor)
        x_scaled = self._s * x

        # strides
        delta_J = self._coprime_stride(Q, start_from=1)  # typically 1
        delta_M = self._coprime_stride(Q, start_from=2) if Q > 2 else 1

        for layer in range(1, L + 1):
            # H^{⊗Q}
            for w in range(Q):
                qml.Hadamard(wires=w)

            # M_ℓ: lightweight mixing (data-independent CZ ring with stride delta_M)
            if self.use_mixing and Q > 1:
                for u, v in self._pairs_for_stride(Q, delta_M):
                    qml.CZ(wires=[u, v])

            # J_ℓ(x): linear two-feature phases (odd layers only)
            if self.use_rzz and (layer % 2 == 1) and Q > 1:
                for u, v in self._pairs_for_stride(Q, delta_J):
                    fu = self._sigma(layer, u, F)
                    fv = self._sigma(layer, v, F)
                    angle = self._gamma * (x_scaled[fu] + x_scaled[fv])
                    qml.IsingZZ(phi=angle, wires=[u, v])

            # D_ℓ: fixed diagonal micro-phases (break symmetries, data-independent)
            for w in range(Q):
                # small deterministic phase depending on (layer, wire)
                phi = ((layer * (w + 1)) % 8) * (np.pi / 32.0)
                qml.PhaseShift(phi=phi, wires=w)

            # E_ℓ(x): axis-structured single-qubit encoders with hashed rational multipliers
            first_half = (layer <= L // 2)
            # effective layer index for hashing within its half (1-based)
            layer_eff = layer if first_half else (layer - L // 2)

            for j in range(Q):
                f_idx = self._sigma(layer, j, F)
                xj = x_scaled[f_idx]

                if first_half:
                    # RX(alpha_A * r_x * xj) then RZ(beta_A * r_z * xj)
                    r_x = self._r_factor(axis="x", layer=layer_eff, feat_index_zero_based=f_idx)
                    r_z = self._r_factor(axis="z", layer=layer_eff, feat_index_zero_based=f_idx)
                    qml.RX(phi=self._alpha_A * r_x * xj, wires=j)
                    qml.RZ(phi=self._beta_A * r_z * xj, wires=j)
                else:
                    # RY(alpha_B * r_y * xj) then RZ(beta_B * r_z' * xj)
                    r_y = self._r_factor(axis="y", layer=layer_eff, feat_index_zero_based=f_idx)
                    r_zp = self._r_factor(axis="zp", layer=layer_eff, feat_index_zero_based=f_idx)
                    qml.RY(phi=self._alpha_B * r_y * xj, wires=j)
                    qml.RZ(phi=self._beta_B * r_zp * xj, wires=j)
