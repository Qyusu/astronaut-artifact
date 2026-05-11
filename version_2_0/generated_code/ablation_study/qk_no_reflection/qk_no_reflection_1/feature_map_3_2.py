import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Dict
import pennylane as qml


class AXIOMHTFeatureMap(BaseFeatureMap):
    """AXIOM-HT: Anti-commute eX Injection with Incommensurate Multipliers and Hybrid Dithered Triads.

    Layered re-uploading encoder with hybrid dither (Legendre on Z, M-sequence on X/Y),
    anti-commutation-aware pair injection, ultra-sparse triads (even layers, XXX/ZXZ),
    alternating mixers (odd: CZ expander, even: XY brickwork), global H, and co-prime permutations.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of layers L. Defaults to 7.
        epsilon (float, optional): micro-dither amplitude. Defaults to 1/8.
        theta_xy (float, optional): XY brickwork strength. Defaults to np.pi/4.
    """

    def __init__(self, n_qubits: int, layers: int = 7, epsilon: float = 1/8, theta_xy: float = np.pi / 4) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Core hyperparameters
        self.layers: int = int(max(1, layers))
        self.epsilon: float = float(epsilon)
        self.theta_xy: float = float(theta_xy)

        # Fixed design constants
        self._alpha_A: float = np.pi / 2
        self._beta_A: float = np.pi
        self._alpha_B: float = np.pi / np.sqrt(2)
        self._beta_B: float = np.pi / np.sqrt(3)
        self._gamma: float = np.pi / 6
        self._delta3: float = np.pi / 12

        # Incommensurate layer scales r_l
        phi = (1 + np.sqrt(5)) / 2
        self._r_cycle: Tuple[float, float, float, float] = (1.0, 1.0 / np.sqrt(2), 1.0 / phi, 1.0 / np.sqrt(3))

        # Feature scheduling for 80-D input
        self._feat_dim: int = 80
        self._stride_A: int = 13  # coprime with 80
        self._stride_B: int = 29  # coprime with 80
        self._offset_A_step: int = 7
        self._offset_B_step: int = 11

        # Legendre codebook prime and seeds
        self._prime: int = 97
        self._legendre_seeds: Dict[str, int] = {
            "AZ": 5,
            "BZ": 23,
            "PAIR": 41,
            "TRIZ": 73,
        }

        # M-sequence seeds (10-bit LFSR taps [10,7])
        self._mseq_bits: int = 10
        self._mseq_mask: int = (1 << self._mseq_bits) - 1
        self._mseq_tap_hi: int = 9  # zero-based index for bit 10
        self._mseq_tap_lo: int = 6  # zero-based index for bit 7
        self._mseq_seeds: Dict[str, int] = {
            "AX": 0x155,  # Pass A X-axis
            "BY": 0x2D3,  # Pass B Y-axis
            "TRIX": 0x1A7,  # Triad X-positions
        }

        # CZ-expander connectivity (degree ~3)
        self._expander_shifts: Tuple[int, int, int] = (1, 3, 5)

    # ---------- helper: feature scheduling ----------
    def _feature_index(self, pass_tag: str, layer: int, pos: int) -> int:
        if pass_tag == "A":
            return int((layer * self._offset_A_step + pos * self._stride_A) % self._feat_dim)
        else:
            return int((layer * self._offset_B_step + pos * self._stride_B) % self._feat_dim)

    # ---------- helper: Legendre sign ----------
    def _legendre_sign(self, token: str, layer: int, feat_index: int, axis: int = 0) -> int:
        p = self._prime
        seed = self._legendre_seeds.get(token, 1)
        a = (seed + 37 * layer + 17 * axis + 53 * (feat_index + 1)) % p
        if a == 0:
            return 1
        val = pow(a, (p - 1) // 2, p)
        return 1 if val == 1 else -1

    # ---------- helper: M-sequence sign (10-bit LFSR) ----------
    def _mseq_sign(self, token: str, layer: int, feat_index: int, axis: int = 0) -> int:
        base = self._mseq_seeds.get(token, 0x1)
        # ensure non-zero initial state
        state = int(base) & self._mseq_mask
        if state == 0:
            state = 1
        # derive index from inputs
        idx = (layer * 197 + feat_index * 131 + axis * 89 + 17) % 1023  # within maximal period
        for _ in range(idx):
            fb = ((state >> self._mseq_tap_hi) ^ (state >> self._mseq_tap_lo)) & 1
            state = ((state << 1) & self._mseq_mask) | fb
            if state == 0:
                state = 1
        bit = state & 1
        return 1 if bit == 1 else -1

    # ---------- helpers: mixers ----------
    def _cz_expander(self, order: List[int]) -> None:
        n = len(order)
        if n < 2:
            return
        for i in range(n):
            wi = order[i]
            for s in self._expander_shifts:
                j = (i + s) % n
                if i < j:
                    wj = order[j]
                    qml.CZ(wires=[wi, wj])

    def _xy_brickwork(self, order: List[int], theta: float) -> None:
        n = len(order)
        if n < 2:
            return
        for offset in (0, 1):
            for i in range(offset, n - 1, 2):
                w1, w2 = order[i], order[i + 1]
                # Implement e^{-i theta/2 (XX + YY)} as commuting factors
                qml.IsingXX(phi=theta, wires=[w1, w2])
                qml.IsingYY(phi=theta, wires=[w1, w2])

    # ---------- helper: permutation ----------
    def _coprime_shift(self, layer: int) -> int:
        n = self.n_qubits
        if n <= 1:
            return 0
        s = (2 * layer + 1) % n
        if s == 0:
            s = 1
        while math.gcd(n, s) != 1:
            s = (s + 2) % n
            if s == 0:
                s = 1
        return s

    def _permute(self, order: List[int], shift: int) -> List[int]:
        if not order:
            return order
        shift = shift % len(order)
        return order[-shift:] + order[:-shift] if shift else order

    # ---------- helper: triad hypermatching order ----------
    def _triad_hashed_order(self, order: List[int], layer: int) -> List[int]:
        n = len(order)
        if n == 0:
            return []
        stride = (2 * layer + 1) % n
        if stride == 0:
            stride = 1
        while math.gcd(stride, n) != 1:
            stride = (stride + 2) % n
            if stride == 0:
                stride = 1
        return [order[(i * stride) % n] for i in range(n)]

    # ---------- main circuit ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the AXIOM-HT quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n == 0:
            return

        order: List[int] = list(range(n))

        for layer in range(1, self.layers + 1):
            r_l = self._r_cycle[(layer - 1) % len(self._r_cycle)]

            # Pass A: RZ (Legendre) then RX (M-seq)
            fA_by_w: Dict[int, int] = {}
            for pos, w in enumerate(order):
                fA = self._feature_index(pass_tag="A", layer=layer, pos=pos)
                sZ = self._legendre_sign(token="AZ", layer=layer, feat_index=fA, axis=0)
                sX = self._mseq_sign(token="AX", layer=layer, feat_index=fA, axis=1)
                phi_z = (self._beta_A * r_l + self.epsilon * sZ) * float(x[fA])
                phi_x = (self._alpha_A * r_l + self.epsilon * sX) * float(x[fA])
                qml.RZ(phi=phi_z, wires=w)
                qml.RX(phi=phi_x, wires=w)
                fA_by_w[w] = fA

            # Mixer E^(A)
            if layer % 2 == 1:
                self._cz_expander(order=order)
            else:
                self._xy_brickwork(order=order, theta=self.theta_xy)

            # Pair injection J_l (choose ZZ to anti-commute with preceding RX on both wires)
            sigma_l = 1 if (layer % 2 == 1) else -1
            if n >= 2:
                for k in range(0, n - 1, 2):
                    u, v = order[k], order[k + 1]
                    fu, fv = fA_by_w[u], fA_by_w[v]
                    s_uv = self._legendre_sign(token="PAIR", layer=layer, feat_index=fu, axis=0)
                    t_uv = self._legendre_sign(token="PAIR", layer=layer, feat_index=fv, axis=1)
                    theta_uv = self._gamma * r_l * (s_uv * float(x[fu]) + sigma_l * t_uv * float(x[fv]))
                    qml.IsingZZ(phi=theta_uv, wires=[u, v])

            # Ultra-sparse triads on even layers only, using XXX/ZXZ (hybrid dither)
            if layer % 2 == 0 and n >= 3:
                triad_order = self._triad_hashed_order(order=order, layer=layer)
                tri_count = n // 3
                # Alternate Q across even layers: even-indexed even layers -> XXX, else ZXZ
                use_xxx = ((layer // 2) % 2 == 1)
                # Features for triads: use B-schedule to diversify
                fB_sched: List[int] = [self._feature_index(pass_tag="B", layer=layer, pos=pos) for pos in range(n)]
                for t in range(tri_count):
                    a, b, c = triad_order[3 * t], triad_order[3 * t + 1], triad_order[3 * t + 2]
                    # map positions in triad_order back to feature indices using same positions
                    fa, fb, fc = fB_sched[3 * t], fB_sched[3 * t + 1], fB_sched[3 * t + 2]
                    if use_xxx:
                        # Q = XXX, all M-seq signs
                        s1 = self._mseq_sign(token="TRIX", layer=layer, feat_index=fa, axis=0)
                        s2 = self._mseq_sign(token="TRIX", layer=layer, feat_index=fb, axis=1)
                        s3 = self._mseq_sign(token="TRIX", layer=layer, feat_index=fc, axis=2)
                        theta3 = self._delta3 * r_l * (s1 * float(x[fa]) + s2 * float(x[fb]) + s3 * float(x[fc]))
                        op = qml.prod(qml.PauliX(wires=a), qml.PauliX(wires=b), qml.PauliX(wires=c))
                        qml.exp(op=op, coeff=-1j * 0.5 * theta3)
                    else:
                        # Q = ZXZ, Legendre on Z positions, M-seq on X
                        s1 = self._legendre_sign(token="TRIZ", layer=layer, feat_index=fa, axis=0)
                        s2 = self._mseq_sign(token="TRIX", layer=layer, feat_index=fb, axis=1)
                        s3 = self._legendre_sign(token="TRIZ", layer=layer, feat_index=fc, axis=2)
                        theta3 = self._delta3 * r_l * (s1 * float(x[fa]) + s2 * float(x[fb]) + s3 * float(x[fc]))
                        op = qml.prod(qml.PauliZ(wires=a), qml.PauliX(wires=b), qml.PauliZ(wires=c))
                        qml.exp(op=op, coeff=-1j * 0.5 * theta3)

            # Pass B: RZ (Legendre) then RY (M-seq)
            fB_by_w: Dict[int, int] = {}
            for pos, w in enumerate(order):
                fB = self._feature_index(pass_tag="B", layer=layer, pos=pos)
                sZ = self._legendre_sign(token="BZ", layer=layer, feat_index=fB, axis=0)
                sY = self._mseq_sign(token="BY", layer=layer, feat_index=fB, axis=1)
                phi_z = (self._beta_B * r_l + self.epsilon * sZ) * float(x[fB])
                phi_y = (self._alpha_B * r_l + self.epsilon * sY) * float(x[fB])
                qml.RZ(phi=phi_z, wires=w)
                qml.RY(phi=phi_y, wires=w)
                fB_by_w[w] = fB

            # Mixer E^(B)
            if layer % 2 == 1:
                self._cz_expander(order=order)
            else:
                self._xy_brickwork(order=order, theta=self.theta_xy)

            # Global Hadamard and permutation
            for w in order:
                qml.Hadamard(wires=w)

            shift = self._coprime_shift(layer=layer)
            order = self._permute(order=order, shift=shift)
