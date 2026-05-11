import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict


class CZAFDFGrayFeatureMap(BaseFeatureMap):
    """CZ-AF-DF-Gray feature map class.

    Implements the CZ‑Only Asymmetric‑Frame Parity with Full Difference‑Family Pairing
    and Gray‑Indexed Reuploads. Designed to be qubit-agnostic and linear in features.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 5) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits.
            n_blocks (int, optional): number of encoding blocks (circuit depth). Defaults to 5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = max(1, int(n_blocks))

        # fixed constants for schedules
        self._stride_s1: List[int] = [7, 11, 13, 17, 9]
        self._stride_s2: List[int] = [9, 13, 17, 7, 11]
        self._stride_s3: List[int] = [11, 17, 7, 9, 13]
        # full difference-family deltas (length 32)
        self._delta_full: List[int] = [
            1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
            41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79,
        ]
        # asymmetric global frame pair library (cycles with b)
        # Each tuple is (C_left, C_right)
        self._frame_pairs: List[Tuple[str, str]] = [
            ("I", "H"),
            ("H", "S"),
            ("S", "HS"),
            ("HS", "SH"),
            ("SH", "I"),
            ("HT", "TH"),
            ("TH", "ST"),
            ("ST", "TS"),
            ("TS", "HT"),
        ]

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is decomposed into 80 features by PCA, normalized to [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q: int = self.n_qubits
        B: int = self.n_blocks
        feat_dim: int = 80
        phi_const: float = (1.0 + np.sqrt(5.0)) / 2.0

        # precompute Gray order and position map for wires 0..Q-1
        def gray_value(q: int) -> int:
            return q ^ (q >> 1)

        G: List[int] = sorted(range(Q), key=lambda q: gray_value(q))
        pos: Dict[int, int] = {q: i for i, q in enumerate(G)}

        # helper: gray-shifted wire reindexing within block b
        def pi_b(b: int, q: int) -> int:
            if Q == 0:
                return 0
            r_b = b % Q
            return G[(pos[q] + r_b) % Q]

        # helper: CZ brickwork with even/odd staggering; ring closure on odd b
        def apply_cz_brick(b: int) -> None:
            if Q < 2:
                return
            if b % 2 == 0:
                # even start pairs: (0,1), (2,3), ...
                for i in range(0, Q - 1, 2):
                    qml.CZ(wires=[i, i + 1])
            else:
                # odd start pairs: (1,2), (3,4), ... plus ring closure (Q-1,0)
                for i in range(1, Q - 1, 2):
                    qml.CZ(wires=[i, i + 1])
                qml.CZ(wires=[Q - 1, 0])

        # helper: U_M entangler kinds
        def U_M(b: int) -> None:
            if Q < 2:
                return
            kind = b % 3
            if kind == 0:
                # ring CZ: (i, i+1 mod Q) for all i
                for i in range(Q):
                    qml.CZ(wires=[i, (i + 1) % Q])
            elif kind == 1:
                # butterfly (antipodal-ish): (i, i+Q//2 mod Q), unique pairs
                seen = set()
                half = Q // 2
                for i in range(Q):
                    j = (i + half) % Q
                    a, b2 = (i, j) if i < j else (j, i)
                    if a != b2 and (a, b2) not in seen:
                        qml.CZ(wires=[a, b2])
                        seen.add((a, b2))
            else:
                # ladder (offset-2 ring): unique pairs (i, i+2 mod Q)
                seen = set()
                for i in range(Q):
                    j = (i + 2) % Q
                    a, b2 = (i, j) if i < j else (j, i)
                    if a != b2 and (a, b2) not in seen:
                        qml.CZ(wires=[a, b2])
                        seen.add((a, b2))

        # helper: apply frame spec across all wires; spec is string over I/H/S/T letters
        def apply_frame_global(spec: str, dagger: bool = False) -> None:
            if spec == "I" or len(spec) == 0:
                return
            ops = list(spec)
            if dagger:
                # reverse order and apply adjoint for each primitive op
                ops_iter = reversed(ops)
            else:
                ops_iter = ops

            for w in range(Q):
                for g in ops_iter:
                    if g == "I":
                        continue
                    if not dagger:
                        if g == "H":
                            qml.H(wires=w)
                        elif g == "S":
                            qml.S(wires=w)
                        elif g == "T":
                            qml.T(wires=w)
                    else:
                        if g == "H":
                            # H is self-adjoint
                            qml.H(wires=w)
                        elif g == "S":
                            qml.adjoint(qml.S)(wires=w)
                        elif g == "T":
                            qml.adjoint(qml.T)(wires=w)

        # Walsh signs for pair combination: row r in {0,1,2,3}
        def walsh_signs(r: int) -> Tuple[int, int]:
            # rows: 0:(+,+), 1:(+,-), 2:(-,+), 3:(-,-)
            patterns = ((1, 1), (1, -1), (-1, 1), (-1, -1))
            return patterns[r & 3]

        # block loop
        for b in range(B):
            s1_b = self._stride_s1[b % 5]
            s2_b = self._stride_s2[b % 5]
            s3_b = self._stride_s3[b % 5]
            o_b = 11 * b
            op_b = 13 * b  # o'_b
            opp_b = 17 * b  # o"_b
            delta_b = self._delta_full[b % 32]

            # Diffusion scaffold: H^⊗Q → CZ brick → H^⊗Q
            for q in range(Q):
                qml.H(wires=q)
            apply_cz_brick(b=b)
            for q in range(Q):
                qml.H(wires=q)

            # Gray-indexed, in-block schedules (computed on pi_b(q))
            def idx_sigma(q: int) -> int:
                qb = pi_b(b, q)
                return (o_b + s1_b * qb) % feat_dim

            def idx_tau(q: int) -> int:
                qb = pi_b(b, q)
                return (o_b + 23 + s1_b * qb) % feat_dim

            def idx_tau2(q: int) -> int:
                qb = pi_b(b, q)
                return (o_b + 37 + s1_b * qb) % feat_dim

            def idx_sigma2(q: int) -> int:
                qb = pi_b(b, q)
                return (op_b + s2_b * qb) % feat_dim

            def idx_tau_prime(q: int) -> int:
                qb = pi_b(b, q)
                return (op_b + 41 + s2_b * qb) % feat_dim

            def idx_sigma3(q: int) -> int:
                qb = pi_b(b, q)
                return (opp_b + s3_b * qb) % feat_dim

            # Channel-1 upload: RY(pi*x[sigma]) then RZ(pi*x[tau])
            for q in range(Q):
                qml.RY(phi=np.pi * float(x[idx_sigma(q)]), wires=q)
                qml.RZ(phi=np.pi * float(x[idx_tau(q)]), wires=q)

            # Alternating RX micro-upload (pre-parity on odd wires if b odd)
            if b % 2 == 1:
                for q in range(Q):
                    if q % 2 == 1:
                        qml.RX(phi=(np.pi / np.sqrt(3.0)) * float(x[idx_sigma3(q)]), wires=q)

            # Single CZ compute–uncompute parity with asymmetric frame pair
            C_left, C_right = self._frame_pairs[b % len(self._frame_pairs)]
            # Apply U_M · C_left · RZ(…) · C_right^† · U_M^†
            U_M(b=b)
            apply_frame_global(spec=C_left, dagger=False)

            # Phases: sparse pair subset and full difference-family pairing
            for q in range(Q):
                if q % 4 == b % 4:
                    i_idx = (op_b + s2_b * pi_b(b, q)) % feat_dim
                    j_idx = (i_idx + delta_b) % feat_dim
                    s1, s2 = walsh_signs((b + q) % 4)
                    theta = s1 * float(x[i_idx]) + s2 * float(x[j_idx])
                    qml.RZ(phi=np.pi * theta, wires=q)
                else:
                    qml.RZ(phi=np.pi * float(x[idx_tau2(q)]), wires=q)

            apply_frame_global(spec=C_right, dagger=True)
            qml.adjoint(U_M)(b=b)  # U_M is self-adjoint, adjoint call keeps structure

            # Channel-2 upload: RY(pi/sqrt(2)*x[sigma2]) then RZ(pi/phi*x[tau'])
            for q in range(Q):
                qml.RY(phi=(np.pi / np.sqrt(2.0)) * float(x[idx_sigma2(q)]), wires=q)
                qml.RZ(phi=(np.pi / phi_const) * float(x[idx_tau_prime(q)]), wires=q)

            # Alternating RX micro-upload (post-parity on even wires if b even)
            if b % 2 == 0:
                for q in range(Q):
                    if q % 2 == 0:
                        qml.RX(phi=(np.pi / np.sqrt(3.0)) * float(x[idx_sigma3(q)]), wires=q)
