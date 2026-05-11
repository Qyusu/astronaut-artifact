import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import sqrt
from typing import List, Tuple, Dict


class CZAFDFGrayDecRotMaskFeatureMap(BaseFeatureMap):
    """CZ‑AF‑DF‑GrayDec‑RotMask Feature Map.

    Per-block structure:
      - Diffusion scaffold: H^{⊗Q} -> CZ brickwork -> H^{⊗Q}
      - Decoupled Gray reindexing for channel-1/2
      - Channel-1 Y/Z upload; alternating RX pre/post parity
      - Single CZ compute–uncompute with global frame pair
      - Rotating pair-subset mask for RZ deposits
      - Channel-2 incommensurate Y/Z upload

    All angles are linear in the input features; indices are modulo 80.
    Defaults are tuned for a 10-qubit noiseless simulator.
    """

    # deterministic difference-family separations (length 32)
    _DELTA_FULL: List[int] = [
        1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
        41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79,
    ]

    # global frame pairs (left,right)
    _FRAMES: List[Tuple[str, str]] = [
        ("I", "H"), ("H", "S"), ("S", "HS"), ("HS", "SH"), ("SH", "I"),
        ("HT", "TH"), ("TH", "ST"), ("ST", "TS"), ("TS", "HT"),
    ]

    def __init__(self, n_qubits: int, blocks: int = 7) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            blocks (int): number of repetition blocks (circuit depth). Default 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = int(blocks)

        # compute two smallest odd integers >=3 that are coprime with Q
        self.kappa1, self.kappa2 = self._find_coprime_odds(self.n_qubits, count=2)

    # -------------------------- helpers -------------------------- #
    @staticmethod
    def _find_coprime_odds(Q: int, count: int = 2) -> Tuple[int, int]:
        res: List[int] = []
        k = 3
        while len(res) < count:
            if k % 2 == 1 and np.gcd(k, Q) == 1:
                res.append(k)
            k += 2
        while len(res) < count:
            res.append(3)
        return res[0], res[1]

    @staticmethod
    def _gray_order_and_pos(Q: int) -> Tuple[List[int], Dict[int, int]]:
        # Gray ordering of wires by g(q) = q ^ (q >> 1)
        items = [(q, (q ^ (q >> 1))) for q in range(Q)]
        items.sort(key=lambda t: t[1])
        G = [q for q, _ in items]
        pos = {q: i for i, q in enumerate(G)}
        return G, pos

    @staticmethod
    def _walsh_signs_2(r: int) -> Tuple[int, int]:
        # two-term Walsh signs for row r mod 4
        table = [(+1, +1), (+1, -1), (-1, +1), (-1, -1)]
        return table[r % 4]

    @staticmethod
    def _stride_cycle_vals(b: int) -> Tuple[int, int, int, int, int, int]:
        s1_list = [7, 11, 13, 17, 9]
        s2_list = [9, 13, 17, 7, 11]
        s3_list = [11, 17, 7, 9, 13]
        s1 = s1_list[b % 5]
        s2 = s2_list[b % 5]
        s3 = s3_list[b % 5]
        o = 11 * b
        op = 13 * b
        opp = 17 * b
        return s1, s2, s3, o, op, opp

    def _apply_frame_single(self, name: str, wire: int, inverse: bool = False) -> None:
        # primitive single-qubit ops
        def H():
            qml.Hadamard(wires=wire)

        def S():
            qml.S(wires=wire)

        def Sd():
            qml.PhaseShift(phi=-np.pi / 2.0, wires=wire)

        def T():
            qml.PhaseShift(phi=np.pi / 4.0, wires=wire)

        def Td():
            qml.PhaseShift(phi=-np.pi / 4.0, wires=wire)

        if name == "I":
            return
        seq = []
        if name == "H":
            seq = [H]
        elif name == "S":
            seq = [S]
        elif name == "HS":
            seq = [H, S]
        elif name == "SH":
            seq = [S, H]
        elif name == "HT":
            seq = [H, T]
        elif name == "TH":
            seq = [T, H]
        elif name == "ST":
            seq = [S, T]
        elif name == "TS":
            seq = [T, S]

        if not inverse:
            for op in seq:
                op()
        else:
            # apply daggers in reverse order
            for op in reversed(seq):
                if op is H:
                    H()  # H is Hermitian
                elif op is S:
                    Sd()
                elif op is T:
                    Td()

    def _apply_frame_global(self, name: str, inverse: bool = False) -> None:
        for w in range(self.n_qubits):
            self._apply_frame_single(name=name, wire=w, inverse=inverse)

    def _cz_brick(self, b: int) -> None:
        Q = self.n_qubits
        if Q < 2:
            return
        if b % 2 == 0:
            # even brick: (0,1), (2,3), ...
            for i in range(0, Q - 1, 2):
                qml.CZ(wires=[i, i + 1])
        else:
            # odd brick with ring closure: (1,2), (3,4), ... plus (Q-1,0)
            for i in range(1, Q - 1, 2):
                qml.CZ(wires=[i, i + 1])
            if Q > 2:
                qml.CZ(wires=[Q - 1, 0])

    def _mixer_first_layer_pairs(self, mixer: str, parity: int) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        if Q < 2:
            return pairs
        p = parity % 2
        if mixer == "ring":
            # parity 0: (0,1),(2,3),... ; parity 1: (1,2),(3,4),..., plus (Q-1,0)
            if p == 0:
                for i in range(0, Q - 1, 2):
                    pairs.append((i, i + 1))
            else:
                for i in range(1, Q - 1, 2):
                    pairs.append((i, i + 1))
                if Q > 2:
                    pairs.append((Q - 1, 0))
        elif mixer == "ladder":
            # open chain without closure
            start = 0 if p == 0 else 1
            for i in range(start, Q - 1, 2):
                pairs.append((i, i + 1))
        elif mixer == "butterfly":
            # use disjoint nearest-neighbor pairs; stride depends on parity
            start = 0 if p == 0 else 1
            for i in range(start, Q - 1, 2):
                pairs.append((i, i + 1))
        else:
            start = 0 if p == 0 else 1
            for i in range(start, Q - 1, 2):
                pairs.append((i, i + 1))
        return pairs

    def _apply_mixer(self, mixer: str, parity: int) -> None:
        for u, v in self._mixer_first_layer_pairs(mixer=mixer, parity=parity):
            qml.CZ(wires=[u, v])

    def _apply_unmixer(self, mixer: str, parity: int) -> None:
        # CZ is self-adjoint -> same layer
        for u, v in self._mixer_first_layer_pairs(mixer=mixer, parity=parity):
            qml.CZ(wires=[u, v])

    # ----------------------- main feature map ----------------------- #
    def feature_map(self, x: np.ndarray) -> None:
        """Create the CZ‑AF‑DF‑GrayDec‑RotMask circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return
        B = self.blocks
        Lx = 80
        inv_sqrt3 = 1.0 / sqrt(3.0)
        inv_sqrt2 = 1.0 / sqrt(2.0)
        phi_golden = (1.0 + sqrt(5.0)) / 2.0

        # Gray order and position map
        G_order, pos = self._gray_order_and_pos(Q)

        # kappa values
        k1, k2 = self.kappa1, self.kappa2

        for b in range(B):
            # 1) Diffusion scaffold
            for w in range(Q):
                qml.Hadamard(wires=w)
            self._cz_brick(b=b)
            for w in range(Q):
                qml.Hadamard(wires=w)

            # 2) Decoupled Gray reindexing (logical only)
            s_b = +1 if (b % 2 == 0) else -1  # (-1)^b
            r1 = (k1 * b) % Q if Q > 0 else 0
            r2 = (k2 * b) % Q if Q > 0 else 0

            def pi1(q: int) -> int:
                idx = pos[q]
                return G_order[(idx + s_b * r1) % Q]

            def pi2(q: int) -> int:
                idx = pos[q]
                return G_order[(idx - s_b * r2) % Q]

            # 3) schedules
            s1_b, s2_b, s3_b, o_b, op_b, opp_b = self._stride_cycle_vals(b=b)
            Delta_b = self._DELTA_FULL[b % len(self._DELTA_FULL)]

            def sigma(q: int) -> int:
                return (o_b + s1_b * pi1(q)) % Lx

            def tau(q: int) -> int:
                return (o_b + 23 + s1_b * pi1(q)) % Lx

            def tau2(q: int) -> int:
                return (o_b + 37 + s1_b * pi1(q)) % Lx

            def idx_i(q: int) -> int:
                return (op_b + s2_b * pi1(q)) % Lx

            def idx_j(q: int) -> int:
                return (idx_i(q) + Delta_b) % Lx

            def sigma2(q: int) -> int:
                return (op_b + s2_b * pi2(q)) % Lx

            def tau_p(q: int) -> int:
                return (op_b + 41 + s2_b * pi2(q)) % Lx

            def sigma3(q: int) -> int:
                return (opp_b + s3_b * pi1(q)) % Lx

            # 3) Channel-1 upload
            for q in range(Q):
                qml.RY(phi=np.pi * float(x[sigma(q)]), wires=q)
                qml.RZ(phi=np.pi * float(x[tau(q)]), wires=q)

            # 4) Alternating RX pre-parity on odd blocks (odd wires)
            if b % 2 == 1:
                for q in range(Q):
                    if q % 2 == 1:
                        qml.RX(phi=(np.pi * inv_sqrt3) * float(x[sigma3(q)]), wires=q)

            # 5) Parity engine: compute–deposit–uncompute
            mixer_type = ["ring", "butterfly", "ladder"][b % 3]
            pm_parity = 0  # first-layer parity selector for mixers

            # compute
            self._apply_mixer(mixer=mixer_type, parity=pm_parity)

            # frames
            CL, CR = self._FRAMES[b % len(self._FRAMES)]
            self._apply_frame_global(name=CL, inverse=False)

            # rotating pair-subset mask parameters
            m_b = 4 if (b % 2 == 0) else 5
            alpha_b = 1 if m_b == 4 else 2
            beta_b = b % m_b

            # deposit RZ with mask
            for q in range(Q):
                in_pair = ((alpha_b * q + beta_b) % m_b) == 0
                if in_pair:
                    s1_pair, s2_pair = self._walsh_signs_2((b + q) % 4)
                    theta = s1_pair * float(x[idx_i(q)]) + s2_pair * float(x[idx_j(q)])
                    qml.RZ(phi=np.pi * theta, wires=q)
                else:
                    qml.RZ(phi=np.pi * float(x[tau2(q)]), wires=q)

            # right frame dagger and uncompute
            self._apply_frame_global(name=CR, inverse=True)
            self._apply_unmixer(mixer=mixer_type, parity=pm_parity)

            # 6) Channel-2 upload (incommensurate)
            for q in range(Q):
                qml.RY(phi=(np.pi * inv_sqrt2) * float(x[sigma2(q)]), wires=q)
                qml.RZ(phi=(np.pi / phi_golden) * float(x[tau_p(q)]), wires=q)

            # 7) Alternating RX post-parity on even blocks (even wires)
            if b % 2 == 0:
                for q in range(Q):
                    if q % 2 == 0:
                        qml.RX(phi=(np.pi * inv_sqrt3) * float(x[sigma3(q)]), wires=q)
