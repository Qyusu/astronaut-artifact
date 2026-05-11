import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import sqrt
from typing import List, Tuple, Dict


class CZAFDFGrayDecRZZPMFeatureMap(BaseFeatureMap):
    """CZ‑AF‑DF‑GrayDec‑RZZPM Feature Map.

    Implements the design:
    - Diffusion scaffold per block (H^Q -> CZ brick -> H^Q)
    - Decoupled Gray reindexing between two channels
    - Channel-1 upload, alternating RX (pre/post parity)
    - Single-layer CZ compute–uncompute under global frame pair
    - Even-block RZZ perfect-matching with zero-sum enforcement
    - Channel-2 upload

    Notes:
    - Angles are linear in input features, indices modulo 80.
    - Works for any number of qubits; tuned defaults target 10-qubit noiseless simulator.
    """

    # fixed design constants
    _DELTA_FULL: List[int] = [
        1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
        41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79,
    ]
    _FRAMES: List[Tuple[str, str]] = [
        ("I", "H"), ("H", "S"), ("S", "HS"), ("HS", "SH"), ("SH", "I"),
        ("HT", "TH"), ("TH", "ST"), ("ST", "TS"), ("TS", "HT"),
    ]

    def __init__(self, n_qubits: int, blocks: int = 6, rzz_scale: float | None = None) -> None:
        """Initialize the CZ‑AF‑DF‑GrayDec‑RZZPM feature map.

        Args:
            n_qubits (int): number of qubits
            blocks (int): number of repetition blocks (depth). Default 6.
            rzz_scale (float | None): strength for RZZ couplings epsilon (ε). Default pi/64.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = int(blocks)
        self.rzz_scale: float = (np.pi / 64.0) if rzz_scale is None else float(rzz_scale)

        # precompute kappa1,kappa2 = two smallest odd >=3 coprime with Q
        self.kappa1, self.kappa2 = self._find_coprime_odds(self.n_qubits, count=2)

    # ========================= helper utilities ========================= #
    @staticmethod
    def _find_coprime_odds(Q: int, count: int = 2) -> Tuple[int, int]:
        res: List[int] = []
        k = 3
        while len(res) < count:
            if k % 2 == 1 and np.gcd(k, Q) == 1:
                res.append(k)
            k += 2
        # pad if needed (edge case Q=1): though not expected
        while len(res) < count:
            res.append(3)
        return res[0], res[1]

    @staticmethod
    def _gray_order_and_pos(Q: int) -> Tuple[List[int], Dict[int, int]]:
        # Gray order G is the list of wires sorted by Gray code g(q)=q^(q>>1)
        items = [(q, (q ^ (q >> 1))) for q in range(Q)]
        items.sort(key=lambda t: t[1])
        G = [q for q, _ in items]
        pos = {q: i for i, q in enumerate(G)}
        return G, pos

    @staticmethod
    def _apply_frame_single(name: str, wire: int, inverse: bool = False) -> None:
        # Apply a single-qubit frame element or its dagger to one wire
        # Names: I, H, S, HS, SH, HT, TH, ST, TS
        def H(w):
            qml.Hadamard(wires=wire)

        def S(w):
            qml.S(wires=wire)

        def Sd(w):
            qml.PhaseShift(phi=-np.pi / 2.0, wires=wire)

        def T(w):
            qml.PhaseShift(phi=np.pi / 4.0, wires=wire)

        def Td(w):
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
        else:
            seq = []

        if not inverse:
            for op in seq:
                op(wire)
        else:
            # apply daggers in reverse order
            for op in reversed(seq):
                if op is H:
                    H(wire)  # H is Hermitian
                elif op is S:
                    Sd(wire)
                elif op is T:
                    Td(wire)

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

    @staticmethod
    def _walsh_signs_2(r: int) -> Tuple[int, int]:
        # Deterministic two-term signs from Walsh row r mod 4
        # rows: 0:(+,+), 1:(+,-), 2:(-,+), 3:(-,-)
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

    def _mixer_first_layer_pairs(self, mixer: str, parity: int) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        if Q < 2:
            return pairs
        p = parity % 2
        if mixer == "ring":
            # parity 0: (0,1),(2,3),... ; parity 1: (1,2),(3,4),..., plus ring (Q-1,0)
            if p == 0:
                for i in range(0, Q - 1, 2):
                    pairs.append((i, i + 1))
            else:
                for i in range(1, Q - 1, 2):
                    pairs.append((i, i + 1))
                if Q > 2:
                    pairs.append((Q - 1, 0))
        elif mixer == "ladder":
            # chain without closure
            start = 0 if p == 0 else 1
            for i in range(start, Q - 1, 2):
                pairs.append((i, i + 1))
        elif mixer == "butterfly":
            # first layer is disjoint nearest-neighbor pairs, shift by parity
            start = 0 if p == 0 else 1
            for i in range(start, Q - 1, 2):
                pairs.append((i, i + 1))
        else:
            # default to ladder if unknown
            start = 0 if p == 0 else 1
            for i in range(start, Q - 1, 2):
                pairs.append((i, i + 1))
        return pairs

    def _apply_mixer(self, mixer: str, parity: int) -> None:
        # single CZ layer (compute) — self-adjoint
        for u, v in self._mixer_first_layer_pairs(mixer=mixer, parity=parity):
            qml.CZ(wires=[u, v])

    def _apply_unmixer(self, mixer: str, parity: int) -> None:
        # uncompute (CZ is self-adjoint => same as compute)
        for u, v in self._mixer_first_layer_pairs(mixer=mixer, parity=parity):
            qml.CZ(wires=[u, v])

    # ========================= main feature map ========================= #
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the CZ‑AF‑DF‑GrayDec‑RZZPM feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return
        B = self.blocks
        Lx = 80  # defined by PCA compression
        inv_sqrt3 = 1.0 / sqrt(3.0)
        inv_sqrt2 = 1.0 / sqrt(2.0)
        phi_golden = (1.0 + sqrt(5.0)) / 2.0

        # Gray order and positions
        G_order, pos = self._gray_order_and_pos(Q)

        # two odd coprimes (>=3) with Q
        k1, k2 = self.kappa1, self.kappa2

        for b in range(B):
            # Diffusion scaffold D_b = H^Q -> CZ_brick^{(b)} -> H^Q
            for w in range(Q):
                qml.Hadamard(wires=w)
            self._cz_brick(b=b)
            for w in range(Q):
                qml.Hadamard(wires=w)

            # Decoupled Gray logical reindexing
            s_b = +1 if (b % 2 == 0) else -1
            r1 = (k1 * b) % Q if Q > 0 else 0
            r2 = (k2 * b) % Q if Q > 0 else 0

            # pi1 and pi2: maps wire q -> permuted wire index via Gray order shift
            def pi1(q: int) -> int:
                idx = pos[q]
                return G_order[(idx + s_b * r1) % Q]

            def pi2(q: int) -> int:
                idx = pos[q]
                return G_order[(idx - s_b * r2) % Q]

            # stride cycling and offsets
            s1_b, s2_b, s3_b, o_b, op_b, opp_b = self._stride_cycle_vals(b=b)
            Delta_b = self._DELTA_FULL[b % len(self._DELTA_FULL)]

            # schedules (all mod 80)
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

            # Channel-1 upload: RY(pi*x_sigma) then RZ(pi*x_tau)
            for q in range(Q):
                qml.RY(phi=np.pi * float(x[sigma(q)]), wires=q)
                qml.RZ(phi=np.pi * float(x[tau(q)]), wires=q)

            # Alternating RX (pre-parity on odd blocks): act on odd wires
            if b % 2 == 1:
                for q in range(Q):
                    if q % 2 == 1:
                        qml.RX(phi=(np.pi * inv_sqrt3) * float(x[sigma3(q)]), wires=q)

            # Mixer selection cycles with b mod 3
            mixer_type = ["ring", "butterfly", "ladder"][b % 3]

            # Perfect-matching parity for first layer (coordinates E_PM on even b)
            pm_parity = 0
            if b % 2 == 0:
                pm_parity = 0 if ((b // 2) % 2 == 0) else 1

            # Compute
            self._apply_mixer(mixer=mixer_type, parity=pm_parity)

            # Global frame pair (C_{b,L}, C_{b,R})
            CL, CR = self._FRAMES[b % len(self._FRAMES)]
            self._apply_frame_global(name=CL, inverse=False)

            # Deposit region: RZ^{(pair,b)} on all wires
            for q in range(Q):
                if (q % 4) == (b % 4):
                    s1_pair, s2_pair = self._walsh_signs_2(((b + q) % 4))
                    theta_pair = s1_pair * float(x[idx_i(q)]) + s2_pair * float(x[idx_j(q)])
                    qml.RZ(phi=np.pi * theta_pair, wires=q)
                else:
                    qml.RZ(phi=np.pi * float(x[tau2(q)]), wires=q)

            # Even-block RZZ perfect matching with zero-sum enforcement
            if b % 2 == 0 and Q >= 2:
                E_PM = self._mixer_first_layer_pairs(mixer=mixer_type, parity=pm_parity)
                # assign zero-sum per disjoint edge quadruples
                oR_b = (29 + 13 * b) % Lx
                num_edges = len(E_PM)
                g = 0
                while g * 4 < num_edges:
                    start_idx = g * 4
                    end_idx = min(start_idx + 4, num_edges)
                    # base a from first edge of the group
                    a = (oR_b + (start_idx) * s2_b) % Lx
                    b_idx = (a + Delta_b) % Lx
                    c = (a + 2 * Delta_b) % Lx
                    d = (a + 3 * Delta_b) % Lx
                    vals = [
                        float(x[a]) + float(x[b_idx]),
                        float(x[c]) + float(x[d]),
                        -(float(x[a]) + float(x[d])),
                        -(float(x[c]) + float(x[b_idx])),
                    ]
                    # If group incomplete, enforce zero-sum by adjusting last element
                    if end_idx - start_idx < 4:
                        k = end_idx - start_idx
                        if k >= 1:
                            partial = vals[: k - 1]
                            enforce = -sum(partial)
                            vals[k - 1] = enforce
                    for local_i, e_idx in enumerate(range(start_idx, end_idx)):
                        u, v = E_PM[e_idx]
                        theta_e = vals[local_i]
                        qml.IsingZZ(phi=self.rzz_scale * theta_e, wires=[u, v])
                    g += 1

            # Apply right frame dagger and uncompute
            self._apply_frame_global(name=CR, inverse=True)
            self._apply_unmixer(mixer=mixer_type, parity=pm_parity)

            # Channel-2 upload (incommensurate): RY(pi/sqrt2 * x_sigma2) then RZ(pi/phi * x_tau')
            for q in range(Q):
                qml.RY(phi=(np.pi * inv_sqrt2) * float(x[sigma2(q)]), wires=q)
                qml.RZ(phi=(np.pi / phi_golden) * float(x[tau_p(q)]), wires=q)

            # Alternating RX (post-parity on even blocks): act on even wires
            if b % 2 == 0:
                for q in range(Q):
                    if q % 2 == 0:
                        qml.RX(phi=(np.pi * inv_sqrt3) * float(x[sigma3(q)]), wires=q)
