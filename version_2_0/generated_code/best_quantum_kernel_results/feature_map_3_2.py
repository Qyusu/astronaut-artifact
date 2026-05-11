import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class TriMixEdgeColorZXFeatureMap(BaseFeatureMap):
    """TriMix-EdgeColor-ZX feature map.

    Deterministic, depth-scalable data reuploading with edge-colored ZX primitives
    (via single-qubit Clifford conjugations of ZZ), diagonal phase layers, and
    alternating mixers. Fully dynamic in the number of qubits.

    Args:
        n_qubits (int): number of qubits
        scale (float, optional): global scaling s in (0,1] applied to all data-driven
            angles and fixed entangling strengths. Default 1.0 (expressive regime).

    Notes:
        - Input x is assumed 1D with values in [0,1].
        - No measurements are applied here; execution/measurement handled externally.
    """

    def __init__(self, n_qubits: int, scale: float = 1.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.scale: float = float(scale)
        # fixed encoder strengths (pre-scale)
        self._alpha_enc: float = math.pi / 2.0  # for RX/RY
        self._beta_enc: float = math.pi         # for RZ
        # fixed two-qubit data-driven strength for ZX primitive (pre-scale)
        self._gamma_zx: float = math.pi / 4.0
        # fixed diagonal phase in D_ell (pre-scale)
        self._phi_diag: float = math.pi / 8.0

    # ---------------------------- helpers ----------------------------
    @staticmethod
    def _units_mod(m: int) -> List[int]:
        return [a for a in range(1, m) if math.gcd(a, m) == 1]

    @staticmethod
    def _mult_order(a: int, m: int) -> int:
        if math.gcd(a, m) != 1:
            return 0
        acc = 1
        for k in range(1, m + 1):
            acc = (acc * a) % m
            if acc == 1:
                return k
        return m

    def _select_base(self, m: int) -> int:
        # pick unit a with maximal multiplicative order (tie -> smallest a)
        units = self._units_mod(m)
        if not units:
            return 1
        best_a, best_ord = units[0], 0
        for a in units:
            o = self._mult_order(a, m)
            if o > best_ord or (o == best_ord and a < best_a):
                best_a, best_ord = a, o
        return best_a

    @staticmethod
    def _matching_even(q: int) -> List[Tuple[int, int]]:
        return [(2 * k, 2 * k + 1) for k in range(q // 2)]

    @staticmethod
    def _matching_odd(q: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for k in range(q):
            u, v = (2 * k + 1) % q, (2 * k + 2) % q
            if u < q and v < q and u != v and (u, v) not in pairs and (v, u) not in pairs:
                # ensure each index appears in at most one pair
                if all((u not in p and v not in p) for p in pairs):
                    pairs.append((u, v))
            if len(pairs) >= q // 2:
                break
        # if q even, ensure a wraparound pair exists
        if q % 2 == 0 and len(pairs) < q // 2:
            if all((q - 1 not in p and 0 not in p) for p in pairs):
                pairs.append((q - 1, 0))
        return pairs[: q // 2]

    def _apply_conjugated_ZZ(self, u: int, v: int, angle: float, kind: str) -> None:
        # Conjugate ZZ by single-qubit Clifford on v to realize ZX/XZ/ZY variants
        if kind == "H":
            qml.Hadamard(wires=v)
            qml.IsingZZ(phi=angle, wires=(u, v))
            qml.Hadamard(wires=v)
        elif kind == "SdgH":  # C = S^\dagger H -> Z -> -Y (angle sign absorbed by pairing sign)
            qml.Hadamard(wires=v)
            qml.adjoint(qml.S)(wires=v)
            qml.IsingZZ(phi=angle, wires=(u, v))
            qml.S(wires=v)
            qml.Hadamard(wires=v)
        elif kind == "SH":  # C = S H -> Z -> Y
            qml.Hadamard(wires=v)
            qml.S(wires=v)
            qml.IsingZZ(phi=angle, wires=(u, v))
            qml.adjoint(qml.S)(wires=v)
            qml.Hadamard(wires=v)
        else:  # fallback: plain ZZ
            qml.IsingZZ(phi=angle, wires=(u, v))

    # ---------------------------- circuit ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriMix-EdgeColor-ZX feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        F: int = int(x.shape[0])
        Q: int = int(self.n_qubits)
        if F <= 0 or Q <= 0:
            return

        # number of layers to cover all features at least once
        L: int = (F + Q - 1) // Q  # ceil(F/Q)

        # deterministic permutation over features using an affine map modulo F
        a_base: int = self._select_base(F)
        perm: List[int] = [((a_base * t) % F) for t in range(F)]

        # scaled coefficients
        alpha = self.scale * self._alpha_enc
        beta = self.scale * self._beta_enc
        gamma = self.scale * self._gamma_zx
        phi_diag = self.scale * self._phi_diag

        # per-layer conjugation schedule cycles through {H, SdgH, SH}
        conj_cycle = ("H", "SdgH", "SH")

        # iterate layers
        for ell in range(1, L + 1):
            # assign features to wires (idle if t>=F)
            f_by_wire: List[int] = [-1] * Q
            for j in range(Q):
                t = (ell - 1) * Q + j
                if t < F:
                    f_by_wire[j] = perm[t]

            # E_ell(s*x): single-qubit uploads (stagger RX/RZ vs RY/RZ by parity)
            for j in range(Q):
                fidx = f_by_wire[j]
                if fidx < 0:
                    continue
                val = float(x[fidx])
                if (j + ell) % 2 == 0:
                    qml.RX(phi=alpha * val, wires=j)
                    qml.RZ(phi=beta * val, wires=j)
                else:
                    qml.RZ(phi=beta * val, wires=j)
                    qml.RY(phi=alpha * val, wires=j)

            # D_ell: fixed diagonal ZZ ring (light entangling, independent of data)
            for j in range(Q):
                u, v = j, (j + 1) % Q
                qml.IsingZZ(phi=phi_diag, wires=(u, v))

            # J_ell^(A-EC)(s*x): edge-colored ZX primitives on two perfect matchings
            match0 = self._matching_even(Q)
            match1 = self._matching_odd(Q)
            conj0 = conj_cycle[(ell - 1) % len(conj_cycle)]
            conj1 = conj_cycle[ell % len(conj_cycle)]

            # color 0
            for (u, v) in match0:
                fu, fv = f_by_wire[u], f_by_wire[v]
                if fu < 0 or fv < 0:
                    continue
                sgn = 1.0 if ((u + v + ell) % 2 == 0) else -1.0
                theta = gamma * (float(x[fu]) + sgn * float(x[fv]))
                # realize ZX/ZY by conjugating on v
                self._apply_conjugated_ZZ(u=u, v=v, angle=theta, kind=conj0)

            # color 1
            for (u, v) in match1:
                fu, fv = f_by_wire[u], f_by_wire[v]
                if fu < 0 or fv < 0:
                    continue
                sgn = -1.0 if ((u + v + ell) % 2 == 0) else 1.0
                theta = gamma * (float(x[fu]) + sgn * float(x[fv]))
                self._apply_conjugated_ZZ(u=u, v=v, angle=theta, kind=conj1)

            # Mixers M_ell: alternate CZ / XY(pi/2) / ZZ(pi/2)
            if ell % 3 == 1:
                for (u, v) in match0:
                    qml.CZ(wires=(u, v))
            elif ell % 3 == 2:
                for (u, v) in match1:
                    qml.IsingXY(phi=math.pi / 2.0, wires=(u, v))
            else:
                for j in range(Q):
                    u, v = j, (j + 1) % Q
                    qml.IsingZZ(phi=math.pi / 2.0, wires=(u, v))

            # H^{\otimes Q}
            for j in range(Q):
                qml.Hadamard(wires=j)
