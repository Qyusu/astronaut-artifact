import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple
from math import gcd


class TAWPSFeatureMap(BaseFeatureMap):
    """TAW-PS: TriAxis Walsh-dithered Pair Injection with Sparse Phase Sketch.

    Implements a depth-L data-reuploading feature map with micro-dither, sparse Z-phase sketches,
    axis-diversified pair injections, alternating mixers (CZ expander / IsingXY brickwork),
    and co-prime circulant wire permutations. Angles are linear in x and device-agnostic.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 8,
        expander_degree: int = 3,
        theta_xy: float = np.pi / 4,
        gamma: float = np.pi / 6,
        epsilon: float = 1.0 / 8.0,
        delta: float = np.pi / 8,
        stride_A: int = 13,
        stride_B: int = 29,
    ) -> None:
        """Initialize the TAW-PS feature map.

        Args:
            n_qubits (int): number of qubits
            layers (int, optional): circuit depth (number of macro-layers). Defaults to 8.
            expander_degree (int, optional): degree for circulant CZ expander. Defaults to 3.
            theta_xy (float, optional): XY coupling strength parameter. Defaults to pi/4.
            gamma (float, optional): pair injection strength. Defaults to pi/6.
            epsilon (float, optional): micro-dither amplitude. Defaults to 1/8.
            delta (float, optional): sparse Z-phase sketch coefficient. Defaults to pi/8.
            stride_A (int, optional): feature stride for pass A (co-prime with 80). Defaults to 13.
            stride_B (int, optional): feature stride for pass B (co-prime with 80). Defaults to 29.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.expander_degree: int = max(0, int(expander_degree))
        self.theta_xy: float = float(theta_xy)
        self.gamma: float = float(gamma)
        self.epsilon: float = float(epsilon)
        self.delta: float = float(delta)
        self.stride_A: int = int(stride_A)
        self.stride_B: int = int(stride_B)

        # fixed design constants
        self.num_features: int = 80
        self.alpha_A: float = np.pi / 2  # RX scale in A
        self.beta_A: float = np.pi       # RZ scale in A
        self.alpha_B: float = np.pi / np.sqrt(2)  # RY scale in B
        self.beta_B: float = np.pi / np.sqrt(3)   # RZ scale in B

        # Walsh system parameters
        self._walsh_bits: int = int(np.ceil(np.log2(self.num_features)))  # 7 for 80
        self._walsh_size: int = 1 << self._walsh_bits
        # odd steps ensure coverage on 2^m grid
        self._walsh_step: int = 33
        # distinct seeds for Z_A, X_A, Z_B, Y_B
        self._seed_ZA: int = 5
        self._seed_XA: int = 27
        self._seed_ZB: int = 73
        self._seed_YB: int = 101

        # base shift for circulant permutations (co-prime with n_qubits when possible)
        self._perm_step: int = self._smallest_coprime_gt1(self.n_qubits)

    # -------------------- internal utilities --------------------
    @staticmethod
    def _parity_bits(x: int) -> int:
        # returns 0 for even parity, 1 for odd parity
        # use bit_count if available
        try:
            return x.bit_count() & 1
        except AttributeError:
            # fallback
            p = 0
            while x:
                p ^= (x & 1)
                x >>= 1
            return p

    def _walsh_sign(self, row: int, idx: int) -> int:
        # Paley-ordered Walsh with Gray code: w_row(idx) = (-1)^{popcount(row & gray(idx))}
        gray = idx ^ (idx >> 1)
        return 1 if self._parity_bits(row & gray) == 0 else -1

    @staticmethod
    def _is_coprime(a: int, b: int) -> bool:
        return gcd(a, b) == 1

    @staticmethod
    def _mod(a: int, n: int) -> int:
        return ((a % n) + n) % n

    def _smallest_coprime_gt1(self, n: int) -> int:
        if n <= 2:
            return 1
        for k in range(2, n):
            if self._is_coprime(k, n):
                return k
        return 1

    def _feature_index(self, pass_id: int, layer: int, wire: int) -> int:
        # pass_id: 0 for A, 1 for B
        stride = self.stride_A if pass_id == 0 else self.stride_B
        # layer-dependent offset; choose offsets co-prime with 80 to ensure coverage
        off_mult = 17 if pass_id == 0 else 23
        off_bias = 3 if pass_id == 0 else 7
        offset = (off_mult * layer + off_bias) % self.num_features
        # map using a linear permutation over feature indices
        return (offset + (wire % self.num_features) * (stride % self.num_features)) % self.num_features

    def _micro_dither(self, which: str, layer: int, feat: int) -> int:
        # which in {"ZA","XA","ZB","YB"}
        if which == "ZA":
            row = (self._seed_ZA + layer * self._walsh_step) % self._walsh_size
        elif which == "XA":
            row = (self._seed_XA + layer * self._walsh_step) % self._walsh_size
        elif which == "ZB":
            row = (self._seed_ZB + layer * self._walsh_step) % self._walsh_size
        else:  # "YB"
            row = (self._seed_YB + layer * self._walsh_step) % self._walsh_size
        return self._walsh_sign(row=row, idx=feat)

    def _sketch_indices(self, pass_id: int, layer: int, wire: int) -> List[Tuple[int, int]]:
        # returns list of (feature_idx, sign) with size in {3,4,5}
        size = 3 + ((layer + wire + (2 if pass_id == 1 else 0)) % 3)
        # choose a stride co-prime with 80 from a small pool
        pool = [13, 29, 31]
        a = pool[(layer + wire + pass_id) % len(pool)]
        # base offset hash
        b = (7 * (layer + 1) + 11 * (wire + 1) + 19 * (pass_id + 1)) % self.num_features
        res: List[Tuple[int, int]] = []
        for t in range(size):
            k = (b + a * (t + 1)) % self.num_features
            # sign via walsh row depending on (layer, wire, pass)
            row = (13 * (layer + 1) + 7 * (wire + 1) + 3 * (pass_id + 1)) % self._walsh_size
            sgn = self._walsh_sign(row=row, idx=k)
            res.append((k, sgn))
        return res

    def _cz_expander_edges(self) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n < 2 or self.expander_degree <= 0:
            return []
        # collect circulant shifts that are co-prime with n (avoid duplicates)
        shifts: List[int] = []
        r = 1
        while len(shifts) < self.expander_degree and r < n:
            if self._is_coprime(r, n):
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

    def _pair_signs(self, layer: int, u: int, v: int) -> Tuple[int, int]:
        # deterministic ± patterns from simple hashes
        su = 1 if (((u * 37 + 13 * layer) & 1) == 0) else -1
        tv = 1 if (((v * 53 + 7 * layer) & 1) == 0) else -1
        return su, tv

    def _apply_perm(self, layer: int) -> None:
        # co-prime circulant rotation by r_l = (l * step) mod n
        n = self.n_qubits
        if n <= 1:
            return
        r = (layer + 1) * self._perm_step
        r = r % n
        if r == 0:
            r = self._perm_step % n
        new_order = [self._mod(j + r, n) for j in range(n)]
        qml.Permute(permutation=new_order, wires=list(range(n)))

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TAW-PS feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n == 0:
            return
        # ensure x is float array length 80
        x = np.asarray(x, dtype=float)
        # Pass-through if malformed; PennyLane will handle shapes during execution

        for l in range(self.layers):
            # ------- Pass A: upload + sketch -------
            for j in range(n):
                fA = self._feature_index(pass_id=0, layer=l, wire=j)
                cZA = self._micro_dither("ZA", layer=l, feat=fA)
                cXA = self._micro_dither("XA", layer=l, feat=fA)
                phi_rz = (self.beta_A + self.epsilon * cZA) * x[fA]
                phi_rx = (self.alpha_A + self.epsilon * cXA) * x[fA]
                qml.RZ(phi=phi_rz, wires=j)
                qml.RX(phi=phi_rx, wires=j)
            # sparse Z-phase sketch A
            for j in range(n):
                contrib = 0.0
                for k, sgn in self._sketch_indices(pass_id=0, layer=l, wire=j):
                    contrib += sgn * x[k]
                if contrib != 0.0:
                    qml.RZ(phi=self.delta * contrib, wires=j)

            # ------- Mixer A -------
            if (l % 2) == 0:
                # layer index l is 0-based; odd (1-based) -> CZ expander
                for (u, v) in self._cz_expander_edges():
                    qml.CZ(wires=[u, v])
                mixerA = "CZ"
            else:
                # even (1-based) -> IsingXY brickwork
                for (u, v) in self._xy_brickwork_edges():
                    qml.IsingXY(phi=-2.0 * self.theta_xy, wires=[u, v])
                mixerA = "XY"

            # ------- Data-dependent pair injection J_l -------
            # perfect matching on current order: (0,1),(2,3),...
            sigma_l = 1 if ((l % 2) == 0) else -1
            axis_case = (l + 1) % 3  # 1->ZZ, 2->XX, 0->ZX
            for u in range(0, n - 1, 2):
                v = u + 1
                # use features from pass A mapping
                f_u = self._feature_index(pass_id=0, layer=l, wire=u)
                f_v = self._feature_index(pass_id=0, layer=l, wire=v)
                s_uv, t_uv = self._pair_signs(layer=l, u=u, v=v)
                angle = self.gamma * (s_uv * x[f_u] + sigma_l * t_uv * x[f_v])
                if axis_case == 1:  # ZZ
                    qml.MultiRZ(theta=angle, wires=[u, v])
                elif axis_case == 2:  # XX via H⊗H
                    qml.Hadamard(wires=u)
                    qml.Hadamard(wires=v)
                    qml.MultiRZ(theta=angle, wires=[u, v])
                    qml.Hadamard(wires=u)
                    qml.Hadamard(wires=v)
                else:  # ZX via I⊗H
                    qml.Hadamard(wires=v)
                    qml.MultiRZ(theta=angle, wires=[u, v])
                    qml.Hadamard(wires=v)

            # ------- Pass B: upload + sketch -------
            for j in range(n):
                fB = self._feature_index(pass_id=1, layer=l, wire=j)
                cZB = self._micro_dither("ZB", layer=l, feat=fB)
                cYB = self._micro_dither("YB", layer=l, feat=fB)
                phi_rz_b = (self.beta_B + self.epsilon * cZB) * x[fB]
                phi_ry_b = (self.alpha_B + self.epsilon * cYB) * x[fB]
                qml.RZ(phi=phi_rz_b, wires=j)
                qml.RY(phi=phi_ry_b, wires=j)
            # sparse Z-phase sketch B
            for j in range(n):
                contrib = 0.0
                for k, sgn in self._sketch_indices(pass_id=1, layer=l, wire=j):
                    contrib += sgn * x[k]
                if contrib != 0.0:
                    qml.RZ(phi=self.delta * contrib, wires=j)

            # ------- Mixer B (mirror of A) -------
            if mixerA == "CZ":
                # use XY here
                for (u, v) in self._xy_brickwork_edges():
                    qml.IsingXY(phi=-2.0 * self.theta_xy, wires=[u, v])
            else:
                # use CZ expander here
                for (u, v) in self._cz_expander_edges():
                    qml.CZ(wires=[u, v])

            # ------- Global Hadamard -------
            for j in range(n):
                qml.Hadamard(wires=j)

            # ------- Wire permutation -------
            self._apply_perm(layer=l)
