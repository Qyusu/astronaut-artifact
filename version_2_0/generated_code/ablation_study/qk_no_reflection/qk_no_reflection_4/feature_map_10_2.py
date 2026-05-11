import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class CZAFCEPSDFFeatureMap(BaseFeatureMap):
    """CZ-AF-CEPS-DF feature map class.

    CZ-only Asymmetric-Frame Parity with a Commutator-Echo mini-sandwich and
    full difference-family pairing. Angles are linear in features, no trainables.
    Works with any number of qubits; defaults tuned for 10-qubit simulators.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 5, echo_scale: float = float(np.pi / 8.0)) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits.
            n_blocks (int, optional): number of encoding blocks (depth). Defaults to 5.
            echo_scale (float, optional): small echo scale epsilon in the commutator-echo
                mini-sandwich. Defaults to pi/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = max(1, int(n_blocks))
        self.echo_scale: float = float(echo_scale)

        # fixed constants for schedules
        self._stride_s1: List[int] = [7, 11, 13, 17, 9]
        self._stride_s2: List[int] = [9, 13, 17, 7, 11]
        self._stride_s3: List[int] = [11, 17, 7, 9, 13]
        self._delta_full: List[int] = [
            1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
            41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79,
        ]
        # commutator-echo schedule params
        self._stride_ech: List[int] = [19, 23, 29, 31, 37]
        # asymmetric global frame pair library (cycles with b)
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
        The input data is a sample compressed to 80 features by PCA and scaled to [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q: int = self.n_qubits
        B: int = self.n_blocks
        feat_dim: int = 80
        phi_const: float = (1.0 + np.sqrt(5.0)) / 2.0

        # helpers -------------------------------------------------------------
        def apply_cz_brick(b: int) -> None:
            """Alternating CZ brick with ring closure on odd b."""
            if Q < 2:
                return
            if b % 2 == 0:
                for i in range(0, Q - 1, 2):
                    qml.CZ(wires=[i, i + 1])
            else:
                for i in range(1, Q - 1, 2):
                    qml.CZ(wires=[i, i + 1])
                qml.CZ(wires=[Q - 1, 0])

        def U_M(b: int) -> None:
            """Mixer family cycling by b mod 3: ring, butterfly, ladder."""
            if Q < 2:
                return
            kind = b % 3
            if kind == 0:
                # ring: all (i, i+1)
                for i in range(Q):
                    qml.CZ(wires=[i, (i + 1) % Q])
            elif kind == 1:
                # butterfly: (i, i+Q//2) unique pairs
                seen = set()
                half = Q // 2
                for i in range(Q):
                    j = (i + half) % Q
                    a, b2 = (i, j) if i < j else (j, i)
                    if a != b2 and (a, b2) not in seen:
                        qml.CZ(wires=[a, b2])
                        seen.add((a, b2))
            else:
                # ladder: (i, i+2) unique pairs
                seen = set()
                for i in range(Q):
                    j = (i + 2) % Q
                    a, b2 = (i, j) if i < j else (j, i)
                    if a != b2 and (a, b2) not in seen:
                        qml.CZ(wires=[a, b2])
                        seen.add((a, b2))

        def apply_frame_global(spec: str, dagger: bool = False) -> None:
            """Apply single-qubit frame specified by a string like 'HS' to all wires.
            If dagger=True, apply the inverse frame.
            """
            if spec == "I" or spec == "" or Q == 0:
                return
            ops = list(spec)
            for w in range(Q):
                ops_iter = reversed(ops) if dagger else ops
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
                            qml.H(wires=w)  # self-adjoint
                        elif g == "S":
                            qml.adjoint(qml.S)(wires=w)
                        elif g == "T":
                            qml.adjoint(qml.T)(wires=w)

        def walsh_signs(r: int) -> Tuple[int, int]:
            return (1, 1) if (r & 3) == 0 else ((1, -1) if (r & 3) == 1 else ((-1, 1) if (r & 3) == 2 else (-1, -1)))

        # block loop ----------------------------------------------------------
        for b in range(B):
            s1_b = self._stride_s1[b % 5]
            s2_b = self._stride_s2[b % 5]
            s3_b = self._stride_s3[b % 5]
            o_b = 11 * b
            op_b = 13 * b  # o'_b
            opp_b = 17 * b  # o"_b
            delta_b = self._delta_full[b % 32]

            s_ech_b = self._stride_ech[b % 5]
            o_ech_b = (21 + 29 * b) % feat_dim

            # indices (all modulo 80)
            def idx_sigma(q: int) -> int:
                return (o_b + q * s1_b) % feat_dim

            def idx_tau(q: int) -> int:
                return (o_b + 23 + q * s1_b) % feat_dim

            def idx_tau2(q: int) -> int:
                return (o_b + 37 + q * s1_b) % feat_dim

            def idx_sigma2(q: int) -> int:
                return (op_b + q * s2_b) % feat_dim

            def idx_tau_prime(q: int) -> int:
                return (op_b + 41 + q * s2_b) % feat_dim

            def idx_sigma3(q: int) -> int:
                return (opp_b + q * s3_b) % feat_dim

            def idx_i_pair(q: int) -> int:
                return (op_b + q * s2_b) % feat_dim

            def idx_j_pair(i_idx: int) -> int:
                return (i_idx + delta_b) % feat_dim

            def idx_tau_echo(q: int) -> int:
                return (o_ech_b + q * s_ech_b) % feat_dim

            # 1) Diffusion scaffold
            for q in range(Q):
                qml.H(wires=q)
            apply_cz_brick(b=b)
            for q in range(Q):
                qml.H(wires=q)

            # 2) Channel-1 upload
            for q in range(Q):
                qml.RY(phi=np.pi * float(x[idx_sigma(q)]), wires=q)
                qml.RZ(phi=np.pi * float(x[idx_tau(q)]), wires=q)

            # 3) Alternating RX pre-parity on odd wires if b is odd
            if b % 2 == 1:
                for q in range(Q):
                    if q % 2 == 1:
                        qml.RX(phi=(np.pi / np.sqrt(3.0)) * float(x[idx_sigma3(q)]), wires=q)

            # 4) Main compute–uncompute parity with asymmetric frames
            C_left, C_right = self._frame_pairs[b % len(self._frame_pairs)]
            U_M(b=b)
            apply_frame_global(spec=C_left, dagger=False)

            for q in range(Q):
                if q % 4 == b % 4:
                    i_idx = idx_i_pair(q)
                    j_idx = idx_j_pair(i_idx)
                    s1, s2 = walsh_signs((b + q) % 4)
                    theta = s1 * float(x[i_idx]) + s2 * float(x[j_idx])
                    qml.RZ(phi=np.pi * theta, wires=q)
                else:
                    qml.RZ(phi=np.pi * float(x[idx_tau2(q)]), wires=q)

            apply_frame_global(spec=C_right, dagger=True)
            qml.adjoint(U_M)(b=b)

            # 5) Commutator-echo mini-sandwich (swapped frames, tiny scale)
            U_M(b=b)
            apply_frame_global(spec=C_right, dagger=False)
            for q in range(Q):
                qml.RZ(phi=self.echo_scale * float(x[idx_tau_echo(q)]), wires=q)
            apply_frame_global(spec=C_left, dagger=True)
            qml.adjoint(U_M)(b=b)

            # 6) Channel-2 (incommensurate) upload
            for q in range(Q):
                qml.RY(phi=(np.pi / np.sqrt(2.0)) * float(x[idx_sigma2(q)]), wires=q)
                qml.RZ(phi=(np.pi / phi_const) * float(x[idx_tau_prime(q)]), wires=q)

            # 7) Alternating RX post-parity on even wires if b even
            if b % 2 == 0:
                for q in range(Q):
                    if q % 2 == 0:
                        qml.RX(phi=(np.pi / np.sqrt(3.0)) * float(x[idx_sigma3(q)]), wires=q)
