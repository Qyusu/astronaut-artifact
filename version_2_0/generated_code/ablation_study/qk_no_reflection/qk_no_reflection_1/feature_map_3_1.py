import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Dict
import pennylane as qml


class SPARTA3FeatureMap(BaseFeatureMap):
    """SPARTA-3: Sparse Pair + Anti-commute Re-uploads with Triadic Augmentation and Irrational Scales.

    Two-pass re-uploads (A: RZ+RX, B: RZ+RY) with layer-wise sparse triadic injections,
    alternating mixers (odd: CZ-expander, even: XY brickwork), global H, and co-prime
    wire permutations and feature strides. Angles include micro-dither via Legendre sign codes.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of layers L. Defaults to 8.
        epsilon (float, optional): micro-dither amplitude for sign-coded angle dither. Defaults to 1/8.
        theta_xy (float, optional): XY brickwork strength. Defaults to np.pi/4.
    """

    def __init__(self, n_qubits: int, layers: int = 8, epsilon: float = 1 / 8, theta_xy: float = np.pi / 4) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # core hyperparameters
        self.layers: int = int(max(1, layers))
        self.epsilon: float = float(epsilon)
        self.theta_xy: float = float(theta_xy)

        # fixed design constants
        self._alpha_A: float = np.pi / 2
        self._beta_A: float = np.pi
        self._alpha_B: float = np.pi / np.sqrt(2)
        self._beta_B: float = np.pi / np.sqrt(3)
        self._gamma: float = np.pi / 6
        self._delta3: float = np.pi / 12

        # incommensurate scales r_l cycle
        phi = (1 + np.sqrt(5)) / 2
        self._r_cycle: List[float] = [1.0, 1.0 / np.sqrt(2), 1.0 / phi, 1.0 / np.sqrt(3)]

        # feature scheduling
        self._feat_dim: int = 80
        self._stride_A: int = 13  # co-prime with 80
        self._stride_B: int = 29  # co-prime with 80
        self._offset_A_step: int = 7
        self._offset_B_step: int = 11

        # Legendre codebook setup
        self._prime: int = 97  # small prime for Legendre symbol coding
        # token seeds to diversify sign streams
        self._code_seeds: Dict[str, int] = {
            "AZ": 5,
            "AX": 17,
            "BZ": 23,
            "BY": 31,
            "TRI": 47,
            "JS": 59,
            "JT": 71,
        }

        # CZ expander jumps (degree ~3)
        self._expander_shifts: Tuple[int, int, int] = (1, 3, 5)

    # --------- helper functions ---------
    def _legendre_sign(self, a: int) -> int:
        p = self._prime
        a_mod = a % p
        if a_mod == 0:
            return 1
        val = pow(a_mod, (p - 1) // 2, p)
        return 1 if val == 1 else -1

    def _sign(self, token: str, layer: int, feat_index: int, axis: int = 0) -> int:
        seed = self._code_seeds.get(token, 1)
        # simple affine hash into Z_p
        code = (seed + 37 * layer + 17 * axis + 53 * (feat_index + 1))
        return self._legendre_sign(code)

    def _feature_index(self, pass_tag: str, layer: int, pos: int) -> int:
        if pass_tag == "A":
            base = (layer * self._offset_A_step + pos * self._stride_A) % self._feat_dim
        else:
            base = (layer * self._offset_B_step + pos * self._stride_B) % self._feat_dim
        return int(base)

    def _coprime_shift(self, layer: int) -> int:
        n = self.n_qubits
        if n <= 1:
            return 0
        cand = (2 * layer - 1) % n
        if cand == 0:
            cand = 1
        # ensure gcd(n, cand) == 1
        while math.gcd(n, cand) != 1:
            cand = (cand + 2) % n
            if cand == 0:
                cand = 1
        return cand

    def _permute(self, order: List[int], shift: int) -> List[int]:
        if len(order) == 0:
            return order
        shift = shift % len(order)
        return order[-shift:] + order[:-shift] if shift != 0 else order

    def _apply_xy_pair(self, w1: int, w2: int, theta: float) -> None:
        # e^{-i theta/2 (XX + YY)} via commuting factors
        op_xx = qml.prod(qml.PauliX(wires=w1), qml.PauliX(wires=w2))
        qml.exp(op=op_xx, coeff=-1j * 0.5 * theta)
        op_yy = qml.prod(qml.PauliY(wires=w1), qml.PauliY(wires=w2))
        qml.exp(op=op_yy, coeff=-1j * 0.5 * theta)

    def _cz_expander(self, order: List[int]) -> None:
        n = len(order)
        if n < 2:
            return
        for i in range(n):
            wi = order[i]
            for s in self._expander_shifts:
                j = (i + s) % n
                if i < j:  # avoid duplicates
                    wj = order[j]
                    qml.CZ(wires=[wi, wj])

    def _xy_brickwork(self, order: List[int], theta: float) -> None:
        n = len(order)
        if n < 2:
            return
        for offset in (0, 1):
            for i in range(offset, n - 1, 2):
                w1, w2 = order[i], order[i + 1]
                self._apply_xy_pair(w1=w1, w2=w2, theta=theta)

    # --------- main circuit ---------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the SPARTA-3 quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n == 0:
            return

        # logical wire order (permuted each layer)
        order: List[int] = list(range(n))

        for layer in range(1, self.layers + 1):
            r_ell = self._r_cycle[(layer - 1) % len(self._r_cycle)]

            # Pass A: RZ then RX per wire with micro-dither
            fA_by_wire: Dict[int, int] = {}
            for pos, w in enumerate(order):
                fA = self._feature_index(pass_tag="A", layer=layer, pos=pos)
                cZ = self._sign(token="AZ", layer=layer, feat_index=fA, axis=0)
                cX = self._sign(token="AX", layer=layer, feat_index=fA, axis=1)
                phi_z = (self._beta_A * r_ell + self.epsilon * cZ) * float(x[fA])
                phi_x = (self._alpha_A * r_ell + self.epsilon * cX) * float(x[fA])
                qml.RZ(phi=phi_z, wires=w)
                qml.RX(phi=phi_x, wires=w)
                fA_by_wire[w] = fA

            # Triads after Pass A on odd layers
            if layer % 2 == 1 and n >= 3:
                triad_count = n // 3
                q_sel = (layer - 1) % 3  # 0: ZZZ, 1: XXX, 2: ZXZ
                for t in range(triad_count):
                    a, b, c = order[3 * t], order[3 * t + 1], order[3 * t + 2]
                    fa, fb, fc = fA_by_wire[a], fA_by_wire[b], fA_by_wire[c]
                    s1 = self._sign(token="TRI", layer=layer, feat_index=fa, axis=0)
                    s2 = self._sign(token="TRI", layer=layer, feat_index=fb, axis=1)
                    s3 = self._sign(token="TRI", layer=layer, feat_index=fc, axis=2)
                    theta = self._delta3 * r_ell * (s1 * float(x[fa]) + s2 * float(x[fb]) + s3 * float(x[fc]))
                    if q_sel == 0:
                        op = qml.prod(qml.PauliZ(wires=a), qml.PauliZ(wires=b), qml.PauliZ(wires=c))
                    elif q_sel == 1:
                        op = qml.prod(qml.PauliX(wires=a), qml.PauliX(wires=b), qml.PauliX(wires=c))
                    else:
                        op = qml.prod(qml.PauliZ(wires=a), qml.PauliX(wires=b), qml.PauliZ(wires=c))
                    qml.exp(op=op, coeff=-1j * 0.5 * theta)

            # Mixer A (odd: CZ-expander, even: XY brickwork)
            if layer % 2 == 1:
                self._cz_expander(order=order)
            else:
                self._xy_brickwork(order=order, theta=self.theta_xy)

            # Pair injection J_ell between Pass A and Pass B
            sigma_layer = 1 if (layer % 2 == 1) else -1
            if n >= 2:
                for k in range(0, n - 1, 2):
                    u, v = order[k], order[k + 1]
                    fu, fv = fA_by_wire[u], fA_by_wire[v]
                    s_uv = self._sign(token="JS", layer=layer, feat_index=fu, axis=0)
                    t_uv = self._sign(token="JT", layer=layer, feat_index=fv, axis=1)
                    theta_uv = self._gamma * r_ell * (s_uv * float(x[fu]) + sigma_layer * t_uv * float(x[fv]))
                    # Choose ZZ (anti-commutes with prior RX on each wire)
                    op_pair = qml.prod(qml.PauliZ(wires=u), qml.PauliZ(wires=v))
                    qml.exp(op=op_pair, coeff=-1j * 0.5 * theta_uv)

            # Pass B: RZ then RY per wire with micro-dither
            fB_by_wire: Dict[int, int] = {}
            for pos, w in enumerate(order):
                fB = self._feature_index(pass_tag="B", layer=layer, pos=pos)
                cZ = self._sign(token="BZ", layer=layer, feat_index=fB, axis=0)
                cY = self._sign(token="BY", layer=layer, feat_index=fB, axis=1)
                phi_z = (self._beta_B * r_ell + self.epsilon * cZ) * float(x[fB])
                phi_y = (self._alpha_B * r_ell + self.epsilon * cY) * float(x[fB])
                qml.RZ(phi=phi_z, wires=w)
                qml.RY(phi=phi_y, wires=w)
                fB_by_wire[w] = fB

            # Triads after Pass B on even layers
            if layer % 2 == 0 and n >= 3:
                triad_count = n // 3
                q_sel = layer % 3  # next in cycle
                for t in range(triad_count):
                    a, b, c = order[3 * t], order[3 * t + 1], order[3 * t + 2]
                    fa, fb, fc = fB_by_wire[a], fB_by_wire[b], fB_by_wire[c]
                    s1 = self._sign(token="TRI", layer=layer, feat_index=fa, axis=0)
                    s2 = self._sign(token="TRI", layer=layer, feat_index=fb, axis=1)
                    s3 = self._sign(token="TRI", layer=layer, feat_index=fc, axis=2)
                    theta = self._delta3 * r_ell * (s1 * float(x[fa]) + s2 * float(x[fb]) + s3 * float(x[fc]))
                    if q_sel == 0:
                        op = qml.prod(qml.PauliZ(wires=a), qml.PauliZ(wires=b), qml.PauliZ(wires=c))
                    elif q_sel == 1:
                        op = qml.prod(qml.PauliX(wires=a), qml.PauliX(wires=b), qml.PauliX(wires=c))
                    else:
                        op = qml.prod(qml.PauliZ(wires=a), qml.PauliX(wires=b), qml.PauliZ(wires=c))
                    qml.exp(op=op, coeff=-1j * 0.5 * theta)

            # Mixer B (same alternation)
            if layer % 2 == 1:
                self._cz_expander(order=order)
            else:
                self._xy_brickwork(order=order, theta=self.theta_xy)

            # Global Hadamard
            for w in order:
                qml.Hadamard(wires=w)

            # Circulant wire permutation with co-prime shift
            shift = self._coprime_shift(layer=layer)
            order = self._permute(order=order, shift=shift)
