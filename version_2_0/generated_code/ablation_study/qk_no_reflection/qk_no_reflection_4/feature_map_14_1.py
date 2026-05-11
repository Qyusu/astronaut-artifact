import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml


class CZAFGrayMaskLocZeroAltXXZZFeatureMap(BaseFeatureMap):
    """CZ‑AF‑GrayMask‑LocZero‑AltXX/ZZ feature map.

    Backbone: H^⊗Q – CZ brickwork – H^⊗Q per block with a compute–uncompute CZ mixer,
    unified masked-Gray scheduling for all channels, localized zero-centering on a
    sparse pair subset, and an alternating XX/ZZ micro two-qubit layer.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of feature-map blocks (depth). Defaults to 3.

    Notes:
        - Input x must be shape (80,), values in [0, 1].
        - No measurements are performed here.
    """

    # fixed numerical constants from design
    _PHI_GOLDEN: float = (1.0 + math.sqrt(5.0)) / 2.0  # φ
    _EPS_TWOQ: float = math.pi / 64.0  # ε for tiny-angle 2q augmentation
    _DELTA_FULL = [
        1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
        41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79
    ]  # residues coprime to 80
    _FRAMES_LIB = [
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

    def __init__(self, n_qubits: int, n_blocks: int = 3) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)

    # --------------------------- helper utilities ---------------------------
    @staticmethod
    def _gray_list(Q: int) -> list:
        # Generate a Gray-order permutation over 0..Q-1. For non powers of two,
        # build from the next power-of-two sequence and keep values < Q.
        if Q <= 0:
            return []
        L = max(1, int(math.ceil(math.log2(Q))))
        size = 1 << L
        full = [i ^ (i >> 1) for i in range(size)]
        G = []
        seen = set()
        for g in full:
            if g < Q and g not in seen:
                G.append(g)
                seen.add(g)
                if len(G) == Q:
                    break
        if len(G) < Q:
            for g in range(Q):
                if g not in seen:
                    G.append(g)
                    if len(G) == Q:
                        break
        return G

    @staticmethod
    def _gray_pos(G: list) -> list:
        # inverse map: pos_of[q] = position of q in G
        Q = len(G)
        pos = [0] * Q
        for i, g in enumerate(G):
            pos[g] = i
        return pos

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        return math.gcd(a, b)

    @classmethod
    def _smallest_odd_coprime(cls, Q: int) -> int:
        # returns smallest odd integer coprime with Q (1 always works)
        k = 1
        while cls._gcd(k, Q) != 1:
            k += 2
        return k

    @staticmethod
    def _idx80(k: int) -> int:
        return int(k) % 80

    def _pi_star(self, q: int, b: int, G: list, pos_of: list, Q: int) -> int:
        # unified masked Gray permutation π*_b(q)
        if Q == 1:
            return 0
        L = max(1, int(math.ceil(math.log2(Q))))
        lb = b % L
        maskbit = 1 << lb
        kappa = self._smallest_odd_coprime(Q)
        r_b = (kappa * b) % Q
        s_b = 1 if (b % 2 == 0) else -1
        pos_q = pos_of[q]
        t = (pos_q ^ maskbit) + s_b * r_b
        t_mod = t % Q
        return G[t_mod]

    def _strides_offsets(self, b: int):
        s1_tab = [7, 11, 13, 17, 9]
        s2_tab = [9, 13, 17, 7, 11]
        s3_tab = [11, 17, 7, 9, 13]
        s1 = s1_tab[b % 5]
        s2 = s2_tab[b % 5]
        s3 = s3_tab[b % 5]
        o = 11 * b
        op = 13 * b
        opp = 17 * b
        return s1, s2, s3, o, op, opp

    def _apply_frame_on_all(self, label: str, inverse: bool = False) -> None:
        # Apply frame label across all wires; supports I,H,S,T and two-letter combos
        if label == "I":
            return
        seq = list(label)
        if inverse:
            seq = list(reversed(seq))
        for q in range(self.n_qubits):
            for gate in seq:
                if not inverse:
                    if gate == "H":
                        qml.H(wires=q)
                    elif gate == "S":
                        qml.S(wires=q)
                    elif gate == "T":
                        qml.T(wires=q)
                else:
                    if gate == "H":
                        qml.H(wires=q)
                    elif gate == "S":
                        qml.adjoint(qml.S)(wires=q)
                    elif gate == "T":
                        qml.adjoint(qml.T)(wires=q)

    def _apply_brickwork_CZ(self, b: int) -> None:
        # CZ brickwork layer (open chain) alternating parity with surrounding H layers
        # Pre-H
        for q in range(self.n_qubits):
            qml.H(wires=q)
        # Brick CZ
        if self.n_qubits >= 2:
            if b % 2 == 0:
                start = 0
            else:
                start = 1
            for i in range(start, self.n_qubits - 1, 2):
                qml.CZ(wires=[i, i + 1])
        # Post-H
        for q in range(self.n_qubits):
            qml.H(wires=q)

    def _mixer_edges(self, b: int) -> list:
        # CZ mixer pattern cycling: ring / butterfly / ladder
        Q = self.n_qubits
        edges = []
        if Q <= 1:
            return edges
        mode = b % 3
        if mode == 0:
            # ring
            for i in range(Q):
                j = (i + 1) % Q
                edges.append((i, j))
        elif mode == 1:
            # butterfly-like pairing via highest power-of-two bit xor (fallback to modulo)
            visited = set()
            m = 1 if Q == 1 else (1 << (max(0, int(math.ceil(math.log2(Q)) - 1))))
            for i in range(Q):
                j = i ^ m
                if j >= Q:
                    j = (i + m) % Q
                if i == j:
                    continue
                key = (min(i, j), max(i, j))
                if key in visited:
                    continue
                visited.add(key)
                edges.append((i, j))
        else:
            # ladder (skip-1), disjoint using stride 2 anchors
            step = 2 % Q
            anchor_range = range(0, Q, 2)
            for i in anchor_range:
                j = (i + step) % Q
                if i != j:
                    edges.append((i, j))
        return edges

    def _apply_cz_edges(self, edges: list) -> None:
        for (u, v) in edges:
            qml.CZ(wires=[u, v])

    def _walsh_signs(self, r: int):
        # produce (s1, s2) ∈ {±1}^2 for row r in {0,1,2,3}
        # Four orthants: (++), (+-), (-+), (--)
        if r == 0:
            return 1.0, 1.0
        if r == 1:
            return 1.0, -1.0
        if r == 2:
            return -1.0, 1.0
        return -1.0, -1.0

    # ------------------------------ main circuit ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return
        # Precompute Gray structures
        G = self._gray_list(Q)
        pos_of = self._gray_pos(G)

        for b in range(self.n_blocks):
            s1_b, s2_b, s3_b, o_b, op_b, opp_b = self._strides_offsets(b)
            delta_b = self._DELTA_FULL[b % len(self._DELTA_FULL)]

            # RX pre on odd blocks/odd wires
            if b % 2 == 1:
                for q in range(Q):
                    if q % 2 == 1:
                        p = self._pi_star(q=q, b=b, G=G, pos_of=pos_of, Q=Q)
                        idx_s3 = self._idx80(opp_b + s3_b * p)
                        angle = (math.pi / math.sqrt(3.0)) * float(x[idx_s3])
                        qml.RX(phi=angle, wires=q)

            # Channel-1 RY then RZ on all wires
            for q in range(Q):
                p = self._pi_star(q=q, b=b, G=G, pos_of=pos_of, Q=Q)
                idx_sy = self._idx80(o_b + s1_b * p)
                idx_sz = self._idx80(o_b + 23 + s1_b * p)
                qml.RY(phi=math.pi * float(x[idx_sy]), wires=q)
                qml.RZ(phi=math.pi * float(x[idx_sz]), wires=q)

            # D_b = H^⊗ CZ_brick H^⊗
            self._apply_brickwork_CZ(b=b)

            # Mixer U_M^{(b)} and keep first-edge set
            edges = self._mixer_edges(b=b)
            self._apply_cz_edges(edges=edges)

            # Global asymmetric frame pair (C_{b,L}, C_{b,R})
            cL, cR = self._FRAMES_LIB[b % len(self._FRAMES_LIB)]
            self._apply_frame_on_all(label=cL, inverse=False)

            # Pair phases with local zero-centering on Q_pair(b)
            q_subset = [q for q in range(Q) if (q % 4) == (b % 4)]
            # compute θ_{b,q}
            theta_dict = {}
            for q in q_subset:
                p = self._pi_star(q=q, b=b, G=G, pos_of=pos_of, Q=Q)
                i_bq = self._idx80(op_b + s2_b * p)
                j_bq = self._idx80(i_bq + delta_b)
                r = (b + q) % 4
                s1, s2 = self._walsh_signs(r)
                theta = s1 * float(x[i_bq]) + s2 * float(x[j_bq])
                theta_dict[q] = theta

            # Local zero-centering in groups of 4 sorted by π*_b(q)
            if len(q_subset) > 0:
                sorted_qs = sorted(q_subset, key=lambda qq: self._pi_star(q=qq, b=b, G=G, pos_of=pos_of, Q=Q))
                for gi in range(0, len(sorted_qs), 4):
                    group = sorted_qs[gi:gi + 4]
                    denom = float(len(group))
                    mean_val = sum(theta_dict[q] for q in group) / denom
                    for q in group:
                        theta_loc = theta_dict[q] - mean_val
                        qml.RZ(phi=math.pi * theta_loc, wires=q)

            # For remaining wires (not in Q_pair(b)), apply fallback single-qubit Z phase
            for q in range(Q):
                if q not in theta_dict:
                    p = self._pi_star(q=q, b=b, G=G, pos_of=pos_of, Q=Q)
                    idx_t2 = self._idx80(o_b + 37 + s1_b * p)
                    qml.RZ(phi=math.pi * float(x[idx_t2]), wires=q)

            # Two-qubit tiny-angle augmentation on E_first(b) with zero-sum quadruples
            # Alternate family by block residue: {0,2} -> ZZ, {1,3} -> XX
            for ei, (u, v) in enumerate(edges):
                a = self._idx80((29 + 13 * b) + ei * s2_b)
                b_idx = self._idx80(a + delta_b)
                c_idx = self._idx80(a + 2 * delta_b)
                d_idx = self._idx80(a + 3 * delta_b)
                which = ei % 4
                if which == 0:
                    theta_e = float(x[a]) + float(x[b_idx])
                elif which == 1:
                    theta_e = float(x[c_idx]) + float(x[d_idx])
                elif which == 2:
                    theta_e = -(float(x[a]) + float(x[d_idx]))
                else:
                    theta_e = -(float(x[c_idx]) + float(x[b_idx]))
                angle2q = self._EPS_TWOQ * theta_e
                if (b % 4) in (0, 2):
                    qml.IsingZZ(phi=angle2q, wires=[u, v])
                else:
                    qml.IsingXX(phi=angle2q, wires=[u, v])

            # Apply C_{b,R}^{†}
            self._apply_frame_on_all(label=cR, inverse=True)

            # Uncompute mixer: U_M^{(b)†} (CZ is self-adjoint)
            self._apply_cz_edges(edges=edges)

            # Channel-2 after compute–uncompute
            for q in range(Q):
                p = self._pi_star(q=q, b=b, G=G, pos_of=pos_of, Q=Q)
                idx_sy2 = self._idx80(op_b + s2_b * p)
                idx_sz2 = self._idx80(op_b + 41 + s2_b * p)
                qml.RY(phi=(math.pi / math.sqrt(2.0)) * float(x[idx_sy2]), wires=q)
                qml.RZ(phi=(math.pi / self._PHI_GOLDEN) * float(x[idx_sz2]), wires=q)

            # RX post on even blocks/even wires
            if b % 2 == 0:
                for q in range(Q):
                    if q % 2 == 0:
                        p = self._pi_star(q=q, b=b, G=G, pos_of=pos_of, Q=Q)
                        idx_s3 = self._idx80(opp_b + s3_b * p)
                        angle = (math.pi / math.sqrt(3.0)) * float(x[idx_s3])
                        qml.RX(phi=angle, wires=q)
        # end for b
        return
