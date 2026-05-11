import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class TriMixODXXAffineFeatureMap(BaseFeatureMap):
    """TriMix-OD-XXAffine feature map.

    Deterministic two-pass uploader with modular-affine index generation, alias-aware
    global scaling, and alternating entangling mixers (CZ / XX+YY / ZZ).

    Args:
        n_qubits (int): number of qubits
        eta (float, optional): global scaling for all data-driven angles. Default 1.0 (expressive).
        epsilon (float, optional): micro-dither factor applied to beta phases. Default 1/16.
        compose (bool, optional): if True, compose two affine maps for stronger mixing. Default True.

    Notes:
        - Works for any number of qubits; tested target Q=10.
        - Input x must be 1D array with values in [0, 1].
        - No measurements are applied here; BaseFeatureMap handles execution context.
    """

    def __init__(self, n_qubits: int, eta: float = 1.0, epsilon: float = 1.0 / 16.0, compose: bool = True) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.eta: float = float(eta)
        self.epsilon: float = float(epsilon)
        self.compose: bool = bool(compose)
        # fixed coefficients (recommended pre-scale values)
        self._alpha_A: float = math.pi / 2.0
        self._beta_A: float = math.pi
        self._alpha_B: float = math.pi / math.sqrt(2.0)
        self._beta_B: float = math.pi / math.sqrt(3.0)
        self._gamma_A: float = math.pi / 4.0
        self._gamma_B: float = math.pi / 4.0
        # deterministic offsets
        self._c_base: int = 0
        self._c_A: int = 0
        self._c_B: int = 1

    # ------------------------------ helpers ------------------------------
    @staticmethod
    def _units_mod(m: int) -> List[int]:
        return [a for a in range(1, m) if math.gcd(a, m) == 1]

    @staticmethod
    def _mult_order(a: int, m: int) -> int:
        # minimal k>0 s.t. a^k ≡ 1 (mod m); naive but robust for moderate m
        if math.gcd(a, m) != 1:
            return 0
        acc = 1
        for k in range(1, m + 1):
            acc = (acc * a) % m
            if acc == 1:
                return k
        return m

    def _select_affine_bases(self, m: int) -> Tuple[int, int]:
        # pick bases with largest multiplicative order; ties broken by smallest a
        units = self._units_mod(m)
        if not units:
            # degenerate, fallback to identity-like map
            return 1, 1
        orders = [(a, self._mult_order(a, m)) for a in units]
        orders.sort(key=lambda t: (-t[1], t[0]))
        a1 = orders[0][0]
        a2 = orders[1][0] if self.compose and len(orders) > 1 else a1
        return a1, a2

    @staticmethod
    def _affine_perm(length: int, a1: int, a2: int, c1: int = 0, c2: int = 0) -> List[int]:
        # permutation P over S = {0..length-1}
        P = []
        if a1 is None:
            a1 = 1
        if a2 is None:
            a2 = a1
        for s in range(length):
            y = (a1 * s + c1) % length
            y = (a2 * y + c2) % length
            P.append(y)
        return P

    @staticmethod
    def _matching_even(q: int) -> List[Tuple[int, int]]:
        # pairs: (0,1),(2,3),...
        return [(2 * k, 2 * k + 1) for k in range(q // 2)]

    @staticmethod
    def _matching_odd(q: int) -> List[Tuple[int, int]]:
        # pairs: (1,2),(3,4),..., plus ring (q-1,0) if q even
        pairs = [(2 * k + 1, 2 * k + 2) for k in range((q - 2) // 2 + 1) if 2 * k + 2 < q]
        if q % 2 == 0:
            pairs.append((q - 1, 0))
        return pairs

    def _layer_matchings(self, q: int, layer_index: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Alternate even/odd matchings across layers for diversity
        evenM = self._matching_even(q)
        oddM = self._matching_odd(q)
        if layer_index % 2 == 1:  # Pass A layer (1-based index, odd)
            return evenM, oddM  # (for A, for B)
        else:  # Pass B layer (even)
            return oddM, evenM

    # ------------------------------ circuit ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriMix-OD-XXAffine feature map.

        Args:
            x (np.ndarray): input data shape is (F,), values in [0,1].
        """
        # basic sizes
        F: int = int(x.shape[0])
        Q: int = int(self.n_qubits)
        if F <= 0 or Q <= 0:
            return

        M_slots: int = 2 * F
        L: int = (M_slots + Q - 1) // Q  # ceil(2F / Q)

        # deterministic affine permutation over 2F slots
        a1, a2 = self._select_affine_bases(M_slots)
        P = self._affine_perm(M_slots, a1=a1, a2=a2, c1=self._c_base, c2=self._c_base)

        # pre-scale coefficients
        alpha_A = self.eta * self._alpha_A
        beta_A = self.eta * self._beta_A
        alpha_B = self.eta * self._alpha_B
        beta_B = self.eta * self._beta_B
        gamma_A = self.eta * self._gamma_A
        gamma_B = self.eta * self._gamma_B

        # counter for B-pass layers to alternate mixers inside B
        b_pass_count = 0

        # iterate layers
        for ell in range(1, L + 1):
            is_pass_A = (ell % 2 == 1)
            c_pass = self._c_A if is_pass_A else self._c_B

            # determine indices assigned to each wire in this layer
            f_by_wire: List[int] = [-1] * Q
            for j in range(Q):
                t = (ell - 1) * Q + j
                if t >= M_slots:
                    continue  # idle
                s = P[t]
                s_p = (s + c_pass) % M_slots
                f_by_wire[j] = int(s_p % F)

            # single-qubit uploads E_ell(x)
            if is_pass_A:
                # RX + RZ with staggered order and micro-dither on beta
                for j in range(Q):
                    f_idx = f_by_wire[j]
                    if f_idx < 0:
                        continue
                    val = float(x[f_idx])
                    cz = 1.0 if (j % 2 == 0) else -1.0
                    phi_x = alpha_A * val
                    phi_z = beta_A * (1.0 + self.epsilon * cz) * val
                    if (j + ell) % 2 == 0:
                        qml.RX(phi=phi_x, wires=j)
                        qml.RZ(phi=phi_z, wires=j)
                    else:
                        qml.RZ(phi=phi_z, wires=j)
                        qml.RX(phi=phi_x, wires=j)
            else:
                # RY + RZ with staggered order and micro-dither on beta
                for j in range(Q):
                    f_idx = f_by_wire[j]
                    if f_idx < 0:
                        continue
                    val = float(x[f_idx])
                    czp = 1.0 if ((j + ell) % 2 == 0) else -1.0
                    phi_y = alpha_B * val
                    phi_z = beta_B * (1.0 + self.epsilon * czp) * val
                    if (j + ell) % 2 == 1:
                        qml.RY(phi=phi_y, wires=j)
                        qml.RZ(phi=phi_z, wires=j)
                    else:
                        qml.RZ(phi=phi_z, wires=j)
                        qml.RY(phi=phi_y, wires=j)

            # pairwise data-dependent ZZ injections J^(A)_ell
            match_A, match_B = self._layer_matchings(Q, ell)
            # sum/diff sign alternation for diversity
            for (u, v) in match_A:
                fu, fv = f_by_wire[u], f_by_wire[v]
                if fu < 0 or fv < 0:
                    continue
                sgn = 1.0 if ((ell + u + v) % 2 == 0) else -1.0
                angle = gamma_A * (float(x[fu]) + sgn * float(x[fv]))
                qml.IsingZZ(phi=angle, wires=(u, v))

            # XX-like injections via H-conjugated ZZ: J^(B)_ell
            for (u, v) in match_B:
                fu, fv = f_by_wire[u], f_by_wire[v]
                if fu < 0 or fv < 0:
                    continue
                sgn = -1.0 if ((ell + u + v) % 2 == 0) else 1.0
                angle = gamma_B * (float(x[fu]) + sgn * float(x[fv]))
                qml.Hadamard(wires=u)
                qml.Hadamard(wires=v)
                qml.IsingZZ(phi=angle, wires=(u, v))
                qml.Hadamard(wires=u)
                qml.Hadamard(wires=v)

            # mixers M_ell
            if is_pass_A:
                # CZ brickwork on match_A
                for (u, v) in match_A:
                    qml.CZ(wires=(u, v))
            else:
                b_pass_count += 1
                if b_pass_count % 2 == 1:
                    # exp(-i pi/4 (XX+YY)) via commuting factors: XX(pi/2) then YY(pi/2)
                    for (u, v) in match_B:
                        qml.IsingXX(phi=math.pi / 2.0, wires=(u, v))
                        qml.IsingYY(phi=math.pi / 2.0, wires=(u, v))
                else:
                    # ZZ(pi/2)
                    for (u, v) in match_B:
                        qml.IsingZZ(phi=math.pi / 2.0, wires=(u, v))

            # H^{\otimes Q}
            for j in range(Q):
                qml.Hadamard(wires=j)
