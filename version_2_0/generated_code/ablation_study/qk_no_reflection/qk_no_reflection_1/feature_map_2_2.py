import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple
from math import gcd


class ECTIMDSFeatureMap(BaseFeatureMap):
    """ECTI-MDS: Edge-Colored Tri-Pauli Injection with M-sequence Dither and Dilated Z-Sketch.

    Depth-L reuploading feature map with:
    - Local Clifford frame twirl per layer
    - M-sequence micro-dithered single-qubit uploads (Pass A/B)
    - Dilated sparse Z-phase sketches
    - Edge-colored tri-Pauli pair injection over 3 perfect matchings
    - Alternating mixers (XY brickwork / CZ expander)
    - Affine co-prime wire permutations
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 7,
        expander_degree: int = 3,
        theta_xy: float = np.pi / 4,
        gamma1: float = np.pi / 6,
        gamma2: float = np.pi / 6,
        gamma3: float = np.pi / 7,
        epsilon: float = 1.0 / 8.0,
        delta: float = np.pi / 9,
        stride_A: int = 13,
        stride_B: int = 29,
    ) -> None:
        """Initialize the ECTI-MDS feature map.

        Args:
            n_qubits (int): number of qubits
            layers (int, optional): number of macro-layers. Defaults to 7.
            expander_degree (int, optional): degree of circulant CZ expander. Defaults to 3.
            theta_xy (float, optional): strength for XY mixer. Defaults to pi/4.
            gamma1 (float, optional): ZZ pair injection strength. Defaults to pi/6.
            gamma2 (float, optional): XX pair injection strength. Defaults to pi/6.
            gamma3 (float, optional): ZX pair injection strength. Defaults to pi/7.
            epsilon (float, optional): M-sequence micro-dither amplitude. Defaults to 1/8.
            delta (float, optional): Z-sketch coefficient. Defaults to pi/9.
            stride_A (int, optional): feature stride for pass A. Defaults to 13.
            stride_B (int, optional): feature stride for pass B. Defaults to 29.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.expander_degree: int = max(0, int(expander_degree))
        self.theta_xy: float = float(theta_xy)
        self.gamma1: float = float(gamma1)
        self.gamma2: float = float(gamma2)
        self.gamma3: float = float(gamma3)
        self.epsilon: float = float(epsilon)
        self.delta: float = float(delta)
        self.stride_A: int = int(stride_A)
        self.stride_B: int = int(stride_B)

        # fixed design constants
        self.num_features: int = 80
        self.alpha_A: float = np.pi / 2
        self.beta_A: float = np.pi
        self.alpha_B: float = np.pi / np.sqrt(2)
        self.beta_B: float = np.pi / np.sqrt(3)

        # permutation step (co-prime with n_qubits when possible)
        self._perm_step: int = self._smallest_coprime_gt1(self.n_qubits)

        # M-sequence settings (7-bit maximal LFSR => period 127)
        self._mseq_period: int = 127
        # independent seeds for four sequences (non-zero 7-bit states)
        self._seed_ZA: int = 0b1011011
        self._seed_XA: int = 0b1100101
        self._seed_ZB: int = 0b1001111
        self._seed_YB: int = 0b1110001
        self._mseq_ZA: np.ndarray = self._gen_mseq(self._seed_ZA)
        self._mseq_XA: np.ndarray = self._gen_mseq(self._seed_XA)
        self._mseq_ZB: np.ndarray = self._gen_mseq(self._seed_ZB)
        self._mseq_YB: np.ndarray = self._gen_mseq(self._seed_YB)

    # -------------------- utilities --------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        return gcd(a, b)

    def _smallest_coprime_gt1(self, n: int) -> int:
        if n <= 2:
            return 1
        for k in range(2, max(3, n)):
            if self._gcd(k, n) == 1:
                return k
        return 1

    def _gen_mseq(self, seed: int) -> np.ndarray:
        """Generate 7-bit maximal-length LFSR sequence (period 127).
        Polynomial: x^7 + x^6 + 1 (left-shift Fibonacci form).
        State vector s[0..6], update: s' = [s1,..,s6, s0 XOR s1].
        Output bit = s6; map 1->+1, 0->-1.
        """
        seed &= 0x7F
        if seed == 0:
            seed = 0x5D
        s = [(seed >> (6 - i)) & 1 for i in range(7)]  # s0 is MSB
        seq = np.empty(self._mseq_period, dtype=int)
        for t in range(self._mseq_period):
            out = s[6]
            seq[t] = 1 if out == 1 else -1
            new_last = s[0] ^ s[1]
            s = [s[1], s[2], s[3], s[4], s[5], s[6], new_last]
        return seq

    def _mseq_sign(self, which: str, layer: int, feat: int) -> int:
        # choose independent layer-dependent offsets to reduce cross-correlation
        if which == "ZA":
            arr = self._mseq_ZA
            off = (17 * (layer + 1) + 3) % self._mseq_period
        elif which == "XA":
            arr = self._mseq_XA
            off = (29 * (layer + 1) + 7) % self._mseq_period
        elif which == "ZB":
            arr = self._mseq_ZB
            off = (43 * (layer + 1) + 11) % self._mseq_period
        else:  # "YB"
            arr = self._mseq_YB
            off = (61 * (layer + 1) + 13) % self._mseq_period
        idx = (off + feat) % self._mseq_period
        return int(arr[idx])

    def _feature_index(self, pass_id: int, layer: int, wire: int) -> int:
        # pass_id: 0 for A, 1 for B
        stride = self.stride_A if pass_id == 0 else self.stride_B
        base_offset = (11 * (layer + 1) + (5 if pass_id == 0 else 9)) % self.num_features
        # layer-wire affine walk with co-prime stride modulo 80
        return (base_offset + (wire % self.num_features) * (stride % self.num_features)) % self.num_features

    def _dilated_sketch_indices(self, pass_id: int, layer: int, wire: int) -> List[Tuple[int, int]]:
        # produce exactly 3 indices with signs in {±1}
        # Toeplitz-like hash: k = ((j XOR (p*l)) * r + q*t + b) mod 80
        p = 23
        r_pool = [13, 29, 37]
        r = r_pool[(layer + pass_id) % len(r_pool)]
        q = 17
        b = (7 * (layer + 1) + (3 if pass_id == 0 else 5)) % self.num_features
        res: List[Tuple[int, int]] = []
        for t in range(3):
            k = (((wire ^ (p * (layer + 1))) * r) + q * (t + 1) + b) % self.num_features
            # sign via simple parity hash combining indices
            sgn = 1 if (((k + 3 * wire + 5 * layer + pass_id) & 1) == 0) else -1
            res.append((k, sgn))
        return res

    def _cz_expander_edges(self) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n < 2 or self.expander_degree <= 0:
            return []
        shifts: List[int] = []
        r = 1
        while len(shifts) < self.expander_degree and r < n:
            if self._gcd(r, n) == 1:
                shifts.append(r)
            r += 1
        edges: List[Tuple[int, int]] = []
        for s in shifts:
            for i in range(n):
                j = (i + s) % n
                if i < j:
                    edges.append((i, j))
        return edges

    def _xy_brickwork_edges(self) -> List[Tuple[int, int]]:
        n = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        for i in range(0, n - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _matching(self, step: int, offset: int) -> List[Tuple[int, int]]:
        # build (near-)perfect matching using step and starting offset
        n = self.n_qubits
        used = [False] * n
        pairs: List[Tuple[int, int]] = []
        for t in range(n):
            i = (offset + t) % n
            if used[i]:
                continue
            j = (i + step) % n
            if i == j or used[j]:
                continue
            used[i] = True
            used[j] = True
            a, b = (i, j) if i < j else (j, i)
            pairs.append((a, b))
        return pairs

    def _edge_colored_matchings(self, layer: int) -> List[List[Tuple[int, int]]]:
        n = self.n_qubits
        if n < 2:
            return [[], [], []]
        # three colored matchings with different steps/offsets
        M1 = self._matching(step=1, offset=0)
        M2 = self._matching(step=1, offset=1 % n)
        if n % 2 == 0:
            M3 = self._matching(step=n // 2, offset=0)
        else:
            # fallback for odd n: use step=2
            M3 = self._matching(step=2 % n, offset=0)
        return [M1, M2, M3]

    def _pair_signs(self, layer: int, color: int, u: int, v: int) -> Tuple[int, int]:
        su = 1 if (((u * 37 + 11 * (layer + 1) + 3 * color) & 1) == 0) else -1
        tv = 1 if (((v * 53 + 7 * (layer + 1) + 5 * color) & 1) == 0) else -1
        return su, tv

    def _frame_twirl_bits(self, layer: int, wire: int) -> Tuple[int, int]:
        # h_l(j), s_l(j) in {0,1} from co-prime linear forms
        h = ((3 * (layer + 1) + 5 * (wire + 1)) % 2)
        s = ((7 * (layer + 1) + 11 * (wire + 1)) % 2)
        return h, s

    def _affine_perm(self, layer: int) -> None:
        # permutation pi_l(j) = (a_l * j + b_l) mod n, with a_l coprime to n
        n = self.n_qubits
        if n <= 1:
            return
        a_candidate = 2 * (layer + 1) + 1
        # find nearest odd co-prime multiplier
        a = a_candidate
        while self._gcd(a, n) != 1:
            a += 2
        b = ((layer + 1) * self._perm_step) % n
        new_order = [(a * j + b) % n for j in range(n)]
        qml.Permute(permutation=new_order, wires=list(range(n)))

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the ECTI-MDS feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n == 0:
            return
        x = np.asarray(x, dtype=float)

        for l in range(self.layers):
            # ---------- A) Local Clifford frame twirl ----------
            for j in range(n):
                h_bit, s_bit = self._frame_twirl_bits(layer=l, wire=j)
                if h_bit == 1:
                    qml.Hadamard(wires=j)
                if s_bit == 1:
                    qml.S(wires=j)

            # ---------- B) Pass A: re-upload + dilated Z-sketch ----------
            for j in range(n):
                fA = self._feature_index(pass_id=0, layer=l, wire=j)
                mZA = self._mseq_sign("ZA", layer=l, feat=fA)
                mXA = self._mseq_sign("XA", layer=l, feat=fA)
                qml.RZ(phi=(self.beta_A + self.epsilon * mZA) * x[fA], wires=j)
                qml.RX(phi=(self.alpha_A + self.epsilon * mXA) * x[fA], wires=j)
            for j in range(n):
                contrib = 0.0
                for k, sgn in self._dilated_sketch_indices(pass_id=0, layer=l, wire=j):
                    contrib += sgn * x[k]
                if contrib != 0.0:
                    qml.RZ(phi=self.delta * contrib, wires=j)

            # Mixer E^{(A)}: odd l(1-based) -> XY; even -> CZ
            if ((l + 1) % 2) == 1:
                for (u, v) in self._xy_brickwork_edges():
                    qml.IsingXY(phi=-2.0 * self.theta_xy, wires=[u, v])
                mixerA = "XY"
            else:
                for (u, v) in self._cz_expander_edges():
                    qml.CZ(wires=[u, v])
                mixerA = "CZ"

            # ---------- C) Edge-colored tri-Pauli pair injection ----------
            matchings = self._edge_colored_matchings(layer=l)
            sigma_l = 1 if ((l + 1) % 2 == 1) else -1  # +1 on odd layers, -1 on even
            gammas = [self.gamma1, self.gamma2, self.gamma3]
            for c, M_c in enumerate(matchings, start=1):
                for (u, v) in M_c:
                    f_u = self._feature_index(pass_id=0, layer=l, wire=u)
                    f_v = self._feature_index(pass_id=0, layer=l, wire=v)
                    s_uv, t_uv = self._pair_signs(layer=l, color=c, u=u, v=v)
                    angle = gammas[c - 1] * (s_uv * x[f_u] + sigma_l * t_uv * x[f_v])
                    if c == 1:
                        # ZZ
                        qml.MultiRZ(theta=angle, wires=[u, v])
                    elif c == 2:
                        # XX via H on both
                        qml.Hadamard(wires=u)
                        qml.Hadamard(wires=v)
                        qml.MultiRZ(theta=angle, wires=[u, v])
                        qml.Hadamard(wires=u)
                        qml.Hadamard(wires=v)
                    else:
                        # ZX via H on second
                        qml.Hadamard(wires=v)
                        qml.MultiRZ(theta=angle, wires=[u, v])
                        qml.Hadamard(wires=v)

            # ---------- D) Pass B: re-upload + sketch, then mixer ----------
            for j in range(n):
                fB = self._feature_index(pass_id=1, layer=l, wire=j)
                mZB = self._mseq_sign("ZB", layer=l, feat=fB)
                mYB = self._mseq_sign("YB", layer=l, feat=fB)
                qml.RZ(phi=(self.beta_B + self.epsilon * mZB) * x[fB], wires=j)
                qml.RY(phi=(self.alpha_B + self.epsilon * mYB) * x[fB], wires=j)
            for j in range(n):
                contrib = 0.0
                for k, sgn in self._dilated_sketch_indices(pass_id=1, layer=l, wire=j):
                    contrib += sgn * x[k]
                if contrib != 0.0:
                    qml.RZ(phi=self.delta * contrib, wires=j)

            # Mixer E^{(B)} mirrors schedule per layer
            if mixerA == "XY":
                # use XY again for consistency with the layer schedule
                for (u, v) in self._xy_brickwork_edges():
                    qml.IsingXY(phi=-2.0 * self.theta_xy, wires=[u, v])
            else:
                for (u, v) in self._cz_expander_edges():
                    qml.CZ(wires=[u, v])

            # Finish with global H
            for j in range(n):
                qml.Hadamard(wires=j)

            # ---------- E) Affine co-prime wire permutation ----------
            self._affine_perm(layer=l)
