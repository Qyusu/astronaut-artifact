import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional


class ALTYYXPZZSigmaDeltaTCDitherFeatureMap(BaseFeatureMap):
    """ALT-YY↔XPZZ-ΣΔ-TC+Dither feature map.

    - Alternates YY and XPZZ-style (PauliRot 'XZZ') entanglers with Σ/Δ ZZ blocks.
    - Uses distributed feature mapping and deterministic rational dithering.
    - Angles are linear in features with prime-Q rationalization defaults.

    Args:
        n_qubits (int): number of qubits.
        depth_blocks (int, optional): number of blocks P. Defaults to 8.
        layers_per_block (int, optional): layers per block L. Defaults to 10.
        epsilon (float, optional): dithering strength ε. Defaults to 1.0/16.0.
        alpha_x_scale (float, optional): global multiplier for RX channels. Defaults to 1.0.
        alpha_z_scale (float, optional): global multiplier for RZ channels. Defaults to 1.0.
        alpha_sigma_scale (float, optional): global multiplier for Σ ZZ channels. Defaults to 1.0.
        alpha_delta_scale (float, optional): global multiplier for Δ ZZ channels. Defaults to 1.0.
        alpha_yy_scale (float, optional): global multiplier for YY channels. Defaults to 1.0.
        alpha_xpzz_scale (float, optional): global multiplier for XPZZ channels. Defaults to 0.8.
        seed (int, optional): seed used in dithering quantization. Defaults to 777.
    """

    # Fixed design constants (kept internal for reproducibility)
    _J0: int = 0  # base feature index offset
    _Q_RX: int = 37
    _Q_RZ: int = 41
    _Q_SIG: int = 43
    _Q_DEL: int = 47
    _Q_DITHER: int = 16

    def __init__(
        self,
        n_qubits: int,
        depth_blocks: int = 8,
        layers_per_block: int = 10,
        epsilon: float = float(1.0 / 16.0),
        alpha_x_scale: float = 1.0,
        alpha_z_scale: float = 1.0,
        alpha_sigma_scale: float = 1.0,
        alpha_delta_scale: float = 1.0,
        alpha_yy_scale: float = 1.0,
        alpha_xpzz_scale: float = 0.8,
        seed: int = 777,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.depth_blocks: int = int(depth_blocks)
        self.layers_per_block: int = int(layers_per_block)
        self.epsilon: float = float(epsilon)
        self.alpha_x_scale: float = float(alpha_x_scale)
        self.alpha_z_scale: float = float(alpha_z_scale)
        self.alpha_sigma_scale: float = float(alpha_sigma_scale)
        self.alpha_delta_scale: float = float(alpha_delta_scale)
        self.alpha_yy_scale: float = float(alpha_yy_scale)
        self.alpha_xpzz_scale: float = float(alpha_xpzz_scale)
        self.seed: int = int(seed)

    # ---------------- helpers ----------------
    @staticmethod
    def _frac(u: float) -> float:
        return u - np.floor(u)

    @staticmethod
    def _radical_inverse_base2(k: int) -> float:
        # van der Corput in base 2
        x = 0.0
        f = 0.5
        n = int(k)
        while n > 0:
            x += f * (n & 1)
            n >>= 1
            f *= 0.5
        return x

    def _delta_q(self, q: int) -> float:
        # quantize vdc to denominator Q_DITHER and map to [-1,1]
        r = self._radical_inverse_base2(q + 1 + (self.seed % 997))
        t = np.round(r * self._Q_DITHER) / self._Q_DITHER
        return 2.0 * t - 1.0

    def _alpha_x_base(self, p: int) -> float:
        # alternate 1/Q_RX and 2/Q_RX across blocks
        num = 1 if (p % 2 == 0) else 2
        return num / float(self._Q_RX)

    def _alpha_z_base(self, p: int) -> float:
        # use fractional parts of sqrt(2) and golden ratio, rationalized by Q_RZ
        c = (np.sqrt(2.0) - 1.0) if (p % 2 == 0) else (0.5 * (1.0 + np.sqrt(5.0))) - 1.0
        return np.round(c * self._Q_RZ) / float(self._Q_RZ)

    def _alpha_sigma_base(self, p: int) -> float:
        num = 3 if (p % 2 == 0) else 2
        return num / float(self._Q_SIG)

    def _alpha_delta_base(self, p: int) -> float:
        num = 5 if (p % 3 == 0) else 3
        return num / float(self._Q_DEL)

    def _alpha_yy_base(self, p: int) -> float:
        num = 4 if (p % 2 == 1) else 3
        return num / float(self._Q_SIG)

    def _alpha_xpzz_base(self, p: int) -> float:
        num = 3 if (p % 2 == 0) else 2
        return num / float(self._Q_SIG)

    def _pair_list_ring(self, n: int, skip: int = 1):
        # unique pairs (q, (q+skip)%n) with q < j in modular sense
        pairs = []
        if n <= 1:
            return pairs
        for q in range(n):
            j = (q + skip) % n
            if q < j:
                pairs.append((q, j))
        return pairs

    def _triplet_list_stride(self, n: int, step: int = 2):
        # triplets (q, q+1, q+2) sampled every 'step' starting indices
        trips = []
        if n < 3:
            return trips
        for q in range(0, n, step):
            trips.append((q, (q + 1) % n, (q + 2) % n))
        return trips

    # ---------------- feature map ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the ALT-YY↔XPZZ-ΣΔ-TC+Dither feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = int(self.n_qubits)
        Nf = int(x.shape[0])
        P = int(self.depth_blocks)
        L = int(self.layers_per_block)

        # Per-qubit static dithers (quantized)
        deltas = [self._delta_q(q) for q in range(n)]

        # Block loop
        for p in range(P):
            # RY calibration per block (two-value schedule)
            ry_angle = (np.pi / 32.0) if (p % 2 == 1) else (np.pi / 16.0)
            for q in range(n):
                qml.RY(phi=ry_angle, wires=q)

            # Precompute block-level base alphas with dithering
            ax_base = self._alpha_x_base(p) * self.alpha_x_scale
            az_base = self._alpha_z_base(p) * self.alpha_z_scale
            a_sig_base = self._alpha_sigma_base(p) * self.alpha_sigma_scale
            a_del_base = self._alpha_delta_base(p) * self.alpha_delta_scale
            a_yy_base = self._alpha_yy_base(p) * self.alpha_yy_scale
            a_xpzz_base = self._alpha_xpzz_base(p) * self.alpha_xpzz_scale

            for l in range(L):
                # main feature index for this (l,p)
                i_lp = (l + L * p + self._J0) % Nf

                # Single-qubit encoders (distributed mapping on RX_left via J_offset(q)=q)
                for q in range(n):
                    j_q = (i_lp + (q % Nf)) % Nf

                    # Dithered per-qubit coefficients
                    ax = ax_base * (1.0 + self.epsilon * deltas[q])
                    az = az_base * (1.0 + self.epsilon * deltas[q])

                    # RX_left uses distributed index j_q; RX_right uses i_lp
                    theta_xL = 2.0 * np.pi * ax * x[j_q]
                    theta_z = 2.0 * np.pi * az * x[i_lp]
                    theta_xR = 2.0 * np.pi * (0.6 * ax) * x[i_lp]

                    qml.RX(phi=theta_xL, wires=q)
                    qml.RZ(phi=theta_z, wires=q)
                    qml.RX(phi=theta_xR, wires=q)

                # Entanglers
                if n > 1:
                    if (l % 2) == 0:
                        # Even layers: Σ/Δ ZZ on nearest-neighbor ring
                        for (a, b) in self._pair_list_ring(n, skip=1):
                            j_a = (i_lp + (a % Nf)) % Nf
                            j_b = (i_lp + (b % Nf)) % Nf
                            sig = 0.5 * (x[j_a] + x[j_b])
                            dif = (x[j_a] - x[j_b])

                            a_sig = a_sig_base * (1.0 + self.epsilon * 0.5 * (deltas[a] + deltas[b]))
                            a_del = a_del_base * (1.0 + self.epsilon * 0.5 * (deltas[a] + deltas[b]))

                            phi_sig = 2.0 * np.pi * a_sig * sig
                            phi_del = 2.0 * np.pi * a_del * dif

                            qml.IsingZZ(phi=phi_sig, wires=[a, b])
                            qml.IsingZZ(phi=phi_del, wires=[a, b])
                    else:
                        # Odd layers: long-range YY on skip-2 ring and XPZZ triplets
                        for (a, b) in self._pair_list_ring(n, skip=2):
                            j_a = (i_lp + (a % Nf)) % Nf
                            j_b = (i_lp + (b % Nf)) % Nf
                            sig2 = 0.5 * (x[j_a] + x[j_b])
                            a_yy = a_yy_base * (1.0 + self.epsilon * 0.5 * (deltas[a] + deltas[b]))
                            phi_yy = 2.0 * np.pi * a_yy * sig2
                            qml.IsingYY(phi=phi_yy, wires=[a, b])

                        # XPZZ-like PauliRot on triplets, stride to control depth
                        for (a, b, c) in self._triplet_list_stride(n, step=2):
                            j_a = (i_lp + (a % Nf)) % Nf
                            j_b = (i_lp + (b % Nf)) % Nf
                            j_c = (i_lp + (c % Nf)) % Nf
                            contrast = 0.5 * (x[j_a] + x[j_b] - x[j_c])
                            a_xp = a_xpzz_base * (
                                1.0 + self.epsilon * (deltas[a] + deltas[b] + deltas[c]) / 3.0
                            )
                            theta_xp = 2.0 * np.pi * a_xp * contrast
                            qml.PauliRot(theta=theta_xp, pauli_word="XZZ", wires=[a, b, c])

            # mild inter-block symmetry breaker
            for q in range(n):
                qml.RY(phi=0.5 * ry_angle, wires=q)

        return None
