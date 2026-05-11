import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Tuple


class BLENDLRG2Cv2FeatureMap(BaseFeatureMap):
    """BLEND-LR-G2C v2.0 feature map with L1-normalized linear encodings,
    conservative family scaling, and blended long-range two-qubit entanglers.

    Works for any number of qubits (evaluated at n_qubits=10). Angles are
    bounded by a_max via per-row L1 normalization and deterministic beta scaling.

    Args:
        n_qubits (int): number of qubits
        depth (int | None): number of data re-uploading layers; if None, set by heuristic
        a_max (float): maximum absolute angle (radians) for any single unitary argument
        beta_scale (float): global multiplier for per-row beta factors
        beta_eps (float): half-width of per-row beta variability; beta_r in [1-eps,1+eps]
        r_step (int): permutation step for rotating input features each layer (coprime to 80 recommended)
        seed (int): deterministic seed controlling beta sequence and internal shifts
    """

    # problem constants
    TOTAL_FEATURES: int = 80

    # alpha family targets (<= 1 to respect a_max cap by construction)
    _ALPHA_TARGET_SINGLE_X: float = 1.00
    _ALPHA_TARGET_SINGLE_Z: float = 0.90
    _ALPHA_TARGET_XX: float = 0.95
    _ALPHA_TARGET_YY: float = 0.95
    _ALPHA_TARGET_ZZ: float = 0.80

    def __init__(
        self,
        n_qubits: int,
        depth: int | None = None,
        a_max: float = 0.05,
        beta_scale: float = 1.0,
        beta_eps: float = 0.03,
        r_step: int = 17,
        seed: int = 2025,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.a_max: float = float(a_max)
        self.beta_scale: float = float(beta_scale)
        self.beta_eps: float = float(beta_eps)
        self.r_step: int = int(r_step)
        self.seed: int = int(seed)

        # slots per qubit to cover 80 PCA features deterministically
        self._slots_per_qubit: int = int(math.ceil(self.TOTAL_FEATURES / max(1, self.n_qubits)))

        # default depth heuristic: ensure multiple re-uploads while controlling cost
        if depth is None:
            self.depth: int = max(4, math.ceil(self._slots_per_qubit / 2))
        else:
            self.depth: int = int(depth)

        # precompute scaling c_scale so that |theta| <= a_max for |L|<=1 and |beta|<=beta_max
        self._beta_max: float = self.beta_scale * (1.0 + self.beta_eps)
        two_pi = 2.0 * math.pi
        self._c_scale: float = (self.a_max / (two_pi * max(1e-12, self._beta_max)))

        # scaled alpha families
        self._alpha_single_x: float = self._ALPHA_TARGET_SINGLE_X * self._c_scale
        self._alpha_single_z: float = self._ALPHA_TARGET_SINGLE_Z * self._c_scale
        self._alpha_xx: float = self._ALPHA_TARGET_XX * self._c_scale
        self._alpha_yy: float = self._ALPHA_TARGET_YY * self._c_scale
        self._alpha_zz: float = self._ALPHA_TARGET_ZZ * self._c_scale

        # deterministic per-qubit slot shifts for diversity
        rng = np.random.default_rng(self.seed)
        self._wire_shift: np.ndarray = rng.integers(low=0, high=max(1, self._slots_per_qubit), size=self.n_qubits)

    # ------------------------ helpers ------------------------
    @staticmethod
    def _halton(index: int, base: int = 2) -> float:
        # radical-inverse; index>=1
        f, r, i = 1.0, 0.0, index
        while i > 0:
            f /= base
            r += f * (i % base)
            i //= base
        return r

    def _beta_row(self, r: int) -> float:
        # deterministic low-discrepancy beta in [1-eps, 1+eps] times beta_scale
        u = self._halton(r + 1, base=2)
        base = 1.0 + (2.0 * u - 1.0) * self.beta_eps
        return self.beta_scale * base

    def _permute_features(self, x80: np.ndarray, layer: int) -> np.ndarray:
        # rotate features by sigma_p = (p * r_step) mod 80
        shift = (layer * self.r_step) % self.TOTAL_FEATURES
        if shift == 0:
            return x80
        return np.concatenate([x80[-shift:], x80[:-shift]])

    def _slot_index(self, wire: int, layer: int, rshift: int) -> int:
        # choose a slot per (wire, layer) with deterministic shift
        k = (layer + int(self._wire_shift[wire]) + rshift) % self._slots_per_qubit
        return int(k)

    def _feature_index(self, wire: int, layer: int, rshift: int) -> int:
        # map (wire, slot) -> feature index in [0, 79]
        slot = self._slot_index(wire=wire, layer=layer, rshift=rshift)
        idx = wire * self._slots_per_qubit + slot
        return int(idx % self.TOTAL_FEATURES)

    def _linform_single(self, xperm: np.ndarray, wire: int, layer: int, rshift: int) -> Tuple[float, int]:
        # single-feature selector with L1 normalization (=1)
        idx = self._feature_index(wire=wire, layer=layer, rshift=rshift)
        return float(xperm[idx]), idx

    def _linform_pair(self, xperm: np.ndarray, wa: int, wb: int, layer: int, ra: int, rb: int, sign: int) -> Tuple[float, Tuple[int, int]]:
        # two-feature linear form with weights (+1, sign)
        ia = self._feature_index(wire=wa, layer=layer, rshift=ra)
        ib = self._feature_index(wire=wb, layer=layer, rshift=rb)
        num = xperm[ia] + sign * xperm[ib]
        den = 2.0  # L1 norm of [1, |sign|]
        return float(num / den), (ia, ib)

    # distance helpers for LR connections
    def _distance_mid(self) -> int:
        # mid-range partner distance
        n = self.n_qubits
        return max(1, n // 3)

    def _distance_far(self) -> int:
        # far partner distance (approx n/2)
        n = self.n_qubits
        return max(1, n // 2)

    # ------------------------ circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare 80-length vector in [0,1] and center to [-0.5, 0.5] for zero-mean
        x = np.asarray(x).reshape(-1)
        if x.size < self.TOTAL_FEATURES:
            x80 = np.zeros(self.TOTAL_FEATURES, dtype=float)
            x80[: x.size] = x
        else:
            x80 = x[: self.TOTAL_FEATURES]
        x80 = x80 - 0.5

        n = self.n_qubits
        two_pi = 2.0 * math.pi

        # small fixed Y bias to break symmetries (as per design)
        for w in range(n):
            qml.RY(phi=(math.pi / 16.0), wires=w)

        r_id = 0  # global row counter feeding beta sequence

        for p in range(self.depth):
            # permutation for this layer
            xperm = self._permute_features(x80, layer=p)

            # local data re-uploading: RX - RZ - RX with bounded angles
            for w in range(n):
                # RX 1
                beta = self._beta_row(r=r_id)
                L, _ = self._linform_single(xperm=xperm, wire=w, layer=p, rshift=0)
                theta = two_pi * self._alpha_single_x * beta * L
                qml.RX(phi=theta, wires=w)
                r_id += 1

                # RZ
                beta = self._beta_row(r=r_id)
                L, _ = self._linform_single(xperm=xperm, wire=w, layer=p, rshift=1)
                phi = two_pi * self._alpha_single_z * beta * L
                qml.RZ(phi=phi, wires=w)
                r_id += 1

                # RX 2
                beta = self._beta_row(r=r_id)
                L, _ = self._linform_single(xperm=xperm, wire=w, layer=p, rshift=2)
                theta2 = two_pi * self._alpha_single_x * beta * L
                qml.RX(phi=theta2, wires=w)
                r_id += 1

            # blended long-range entanglers, scheduled in two distances and two micro-steps
            d_list = [self._distance_mid(), self._distance_far()]

            for sub_idx, d in enumerate(d_list):
                # choose family per sublayer and layer: cycle XX -> YY -> ZZ
                fam_sel = (p + sub_idx) % 3
                for parity in (0, 1):  # micro-steps to form disjoint matchings
                    for i in range(parity, n, 2):
                        a = i
                        b = (i + d) % n
                        if a == b:
                            continue
                        # ensure each edge used once per micro-step
                        if a < b:
                            # compute normalized linear form for the pair
                            # use sign based on family for diversity
                            sign = +1 if fam_sel != 0 else -1  # XX gets antisymmetric, others symmetric
                            beta = self._beta_row(r=r_id)
                            L, _pair_idx = self._linform_pair(
                                xperm=xperm, wa=a, wb=b, layer=p, ra=3, rb=4, sign=sign
                            )
                            angle = two_pi * (
                                (self._alpha_xx if fam_sel == 0 else (self._alpha_yy if fam_sel == 1 else self._alpha_zz))
                            ) * beta * L

                            if fam_sel == 0:
                                qml.IsingXX(phi=angle, wires=[a, b])
                            elif fam_sel == 1:
                                qml.IsingYY(phi=angle, wires=[a, b])
                            else:
                                qml.IsingZZ(phi=angle, wires=[a, b])
                            r_id += 1
