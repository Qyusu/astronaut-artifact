import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, List, Sequence, Tuple
import pennylane as qml


class CZAFDFGrayRZZ1FeatureMap(BaseFeatureMap):
    """CZ-AF-DF-Gray-RZZ1 feature map.

    Implements the idea: CZ-only Global-Frame Parity with Strengthened Gray Reindexing and Even-Block
    First-Layer Zero-Sum RZZ.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of repetition blocks (circuit depth). Defaults to 6.
        enable_even_rzz (bool, optional): enable the even-block zero-sum RZZ micro-layer. Defaults to True.
        epsilon_scale (float, optional): small RZZ scale epsilon. Defaults to np.pi/64.
    """

    # fixed constants (not exposed as init args)
    _S1_LIST: Sequence[int] = (7, 11, 13, 17, 9)
    _S2_LIST: Sequence[int] = (9, 13, 17, 7, 11)
    _S3_LIST: Sequence[int] = (11, 17, 7, 9, 13)
    _DELTA_FULL: Sequence[int] = (
        1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
        41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79
    )
    _FRAME_CYCLE: Sequence[Tuple[str, str]] = (
        ("I", "H"), ("H", "S"), ("S", "HS"), ("HS", "SH"), ("SH", "I"),
        ("HT", "TH"), ("TH", "ST"), ("ST", "TS"), ("TS", "HT"),
    )
    _PHI_GOLDEN: float = (1.0 + math.sqrt(5.0)) / 2.0

    def __init__(self, n_qubits: int, n_blocks: int = 6, enable_even_rzz: bool = True, epsilon_scale: float = float(np.pi / 64.0)) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)
        self.enable_even_rzz: bool = bool(enable_even_rzz)
        self.epsilon_scale: float = float(epsilon_scale)

        # derived constants
        self._Q: int = int(n_qubits)
        self._feat_dim: int = 80  # PCA-compressed MNIST input size
        self._kappa: int = self._smallest_odd_coprime_ge3(self._Q)
        self._G_list, self._pos_map = self._gray_list_and_pos(self._Q)

        # angle scales (fixed by design)
        self._pi: float = float(np.pi)
        self._rx_micro_scale: float = float(np.pi / math.sqrt(3.0))
        self._ry1_scale: float = float(np.pi)
        self._rz1_scale: float = float(np.pi)
        self._ry2_scale: float = float(np.pi / math.sqrt(2.0))
        self._rz2_scale: float = float(np.pi / self._PHI_GOLDEN)

    # --------------------------- helpers: math / indexing ---------------------------
    @staticmethod
    def _smallest_odd_coprime_ge3(q: int) -> int:
        k = 3
        while math.gcd(k, q) != 1:
            k += 2
        return k

    @staticmethod
    def _gray_list_and_pos(Q: int) -> Tuple[List[int], Dict[int, int]]:
        G = sorted(range(Q), key=lambda t: (t ^ (t >> 1)))
        pos = {q: i for i, q in enumerate(G)}
        return G, pos

    def _pi_b(self, b: int, q: int) -> int:
        # Strengthened Gray reindexing: shift positions in Gray order
        r_b = (self._kappa * b) % self._Q
        s_b = 1 if (b % 2 == 0) else -1
        idx = (self._pos_map[q] + s_b * r_b) % self._Q
        return self._G_list[idx]

    def _modF(self, k: int) -> int:
        # mod over feature dimension 80
        return int(k % self._feat_dim)

    def _stride_params(self, b: int) -> Tuple[int, int, int, int, int, int]:
        s1 = self._S1_LIST[b % 5]
        s2 = self._S2_LIST[b % 5]
        s3 = self._S3_LIST[b % 5]
        o = 11 * b
        op = 13 * b
        od = 17 * b
        return s1, s2, s3, o, op, od

    def _index_schedules(self, b: int, q: int) -> Dict[str, int]:
        # compute all index schedules using π_b(q)
        qp = self._pi_b(b, q)
        s1, s2, s3, o, op, od = self._stride_params(b)
        idx = {
            "sigma": self._modF(o + s1 * qp),
            "tau": self._modF(o + 23 + s1 * qp),
            "tau2": self._modF(o + 37 + s1 * qp),
            "sigma2": self._modF(op + s2 * qp),
            "taup": self._modF(op + 41 + s2 * qp),
            "sigma3": self._modF(od + s3 * qp),
            "i_pair": self._modF(op + s2 * qp),  # i_{b,q}
        }
        return idx

    def _delta_b(self, b: int) -> int:
        return self._DELTA_FULL[b % 32]

    def _walsh_signs(self, r: int) -> Tuple[int, int]:
        # r in {0,1,2,3} -> (s1, s2)
        if r == 0:
            return (1, 1)
        if r == 1:
            return (1, -1)
        if r == 2:
            return (-1, 1)
        return (-1, -1)

    # --------------------------- helpers: frames ---------------------------
    def _apply_frame(self, label: str, wires: Sequence[int], inverse: bool = False) -> None:
        # Apply frame specified by a string of gate letters to each wire, in given order.
        # Supported letters: I,H,S,T. Composites like "HS" mean H then S.
        for ch in label:
            if ch == 'I':
                continue
            elif ch == 'H':
                # H is self-adjoint
                for w in wires:
                    qml.H(wires=w)
            elif ch == 'S':
                for w in wires:
                    if inverse:
                        qml.adjoint(qml.S)(wires=w)
                    else:
                        qml.S(wires=w)
            elif ch == 'T':
                for w in wires:
                    if hasattr(qml, 'T'):
                        if inverse:
                            qml.adjoint(qml.T)(wires=w)
                        else:
                            qml.T(wires=w)
                    else:
                        # Fallback via PhaseShift(pi/4)
                        phi = -np.pi / 4.0 if inverse else np.pi / 4.0
                        qml.PhaseShift(phi=phi, wires=w)
            else:
                # unknown token -> ignore
                continue

    # --------------------------- helpers: mixers ---------------------------
    def _mixer_edges_ring(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        Q = self._Q
        E1: List[Tuple[int, int]] = []
        E2: List[Tuple[int, int]] = []
        # even bonds
        for i in range(0, Q - 1, 2):
            E1.append((i, i + 1))
        # odd bonds
        for i in range(1, Q - 1, 2):
            E2.append((i, i + 1))
        # ring closure on second layer
        E2.append((Q - 1, 0))
        return E1, E2

    def _mixer_edges_ladder(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        Q = self._Q
        E1: List[Tuple[int, int]] = []
        E2: List[Tuple[int, int]] = []
        # pair neighbors (0,1),(2,3),...
        for i in range(0, Q - 1, 2):
            E1.append((i, i + 1))
        # shifted neighbors (1,2),(3,4),...
        for i in range(1, Q - 1, 2):
            E2.append((i, i + 1))
        return E1, E2

    def _mixer_edges_butterfly(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        Q = self._Q
        E1: List[Tuple[int, int]] = []
        E2: List[Tuple[int, int]] = []
        # layer 1: pairs via XOR 1
        seen = set()
        for q in range(Q):
            p = q ^ 1
            if p < Q:
                a, b = (q, p) if q < p else (p, q)
                if (a, b) not in seen:
                    E1.append((a, b))
                    seen.add((a, b))
        # layer 2: pairs via XOR 2
        seen2 = set()
        for q in range(Q):
            p = q ^ 2
            if p < Q:
                a, b = (q, p) if q < p else (p, q)
                if (a, b) not in seen2:
                    E2.append((a, b))
                    seen2.add((a, b))
        return E1, E2

    def _mixer_edges(self, b: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        t = b % 3
        if t == 0:
            return self._mixer_edges_ring()
        elif t == 1:
            return self._mixer_edges_butterfly()
        else:
            return self._mixer_edges_ladder()

    def _apply_cz_edges(self, edges: Sequence[Tuple[int, int]]) -> None:
        for u, v in edges:
            qml.CZ(wires=[u, v])

    # --------------------------- helpers: even-block RZZ micro-layer ---------------------------
    def _apply_evenblock_rzz_zero_sum(self, b: int, E_first: Sequence[Tuple[int, int]], x: np.ndarray) -> None:
        if not self.enable_even_rzz:
            return
        if b % 2 != 0:
            return
        if len(E_first) == 0:
            return
        # assign zero-sum thetas per quadruple of edges
        s2_b = self._S2_LIST[b % 5]
        delta_b = self._delta_b(b)
        oR_b = (29 + 13 * b) % self._feat_dim

        edges = list(E_first)
        m = len(edges)
        gfull = m // 4
        rem = m % 4

        idx_edge = 0
        # full quadruples
        for g in range(gfull):
            a = (oR_b + g * s2_b) % self._feat_dim
            b_idx = (a + delta_b) % self._feat_dim
            c = (a + 2 * delta_b) % self._feat_dim
            d = (a + 3 * delta_b) % self._feat_dim
            vals = [x[a] + x[b_idx], x[c] + x[d], -(x[a] + x[d]), -(x[c] + x[b_idx])]
            for k in range(4):
                u, v = edges[idx_edge]
                phi = self.epsilon_scale * float(vals[k])
                qml.IsingZZ(phi=phi, wires=[u, v])
                idx_edge += 1
        # remainder handling to keep zero-sum across remainder
        if rem > 0:
            g = gfull
            a = (oR_b + g * s2_b) % self._feat_dim
            b_idx = (a + delta_b) % self._feat_dim
            c = (a + 2 * delta_b) % self._feat_dim
            d = (a + 3 * delta_b) % self._feat_dim
            if rem == 1:
                vals = [0.0]
            elif rem == 2:
                tA = float(x[a] + x[b_idx])
                vals = [tA, -tA]
            else:  # rem == 3
                tA = float(x[a] + x[b_idx])
                tB = float(x[c] + x[d])
                vals = [tA, tB, -(tA + tB)]
            for k in range(rem):
                u, v = edges[idx_edge]
                phi = self.epsilon_scale * float(vals[k])
                qml.IsingZZ(phi=phi, wires=[u, v])
                idx_edge += 1

    # --------------------------- helpers: diffusion scaffold ---------------------------
    def _apply_diffusion_scaffold(self, b: int, wires: Sequence[int]) -> None:
        # D_b = H^{⊗Q} -> CZ_brick^{(b)} -> H^{⊗Q}
        for w in wires:
            qml.H(wires=w)
        # brickwork layer parity alternates by block; ring closure on odd b
        parity = b % 2
        # nearest-neighbor brick, one sublayer
        for i in range(parity, self._Q - 1, 2):
            qml.CZ(wires=[i, i + 1])
        if b % 2 == 1 and self._Q >= 2:
            qml.CZ(wires=[self._Q - 1, 0])
        for w in wires:
            qml.H(wires=w)

    # --------------------------- main feature map ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure array shape
        x = np.asarray(x).reshape(-1)
        wires = list(range(self.n_qubits))

        for b in range(self.n_blocks):
            # 1) Diffusion scaffold
            self._apply_diffusion_scaffold(b=b, wires=wires)

            # 2) Strengthened Gray reindexing is implicit in index schedules via π_b(q)

            # 3) Channel-1 upload: RY(pi*x[sigma]) then RZ(pi*x[tau])
            for q in wires:
                idx = self._index_schedules(b=b, q=q)
                qml.RY(phi=self._ry1_scale * float(x[idx["sigma"]]), wires=q)
                qml.RZ(phi=self._rz1_scale * float(x[idx["tau"]]), wires=q)

            # 4) Alternating RX micro-upload pre-parity on odd blocks (odd wires only)
            if b % 2 == 1:
                for q in wires:
                    if q % 2 == 1:
                        idx = self._index_schedules(b=b, q=q)
                        qml.RX(phi=self._rx_micro_scale * float(x[idx["sigma3"]]), wires=q)

            # 5) Single CZ compute–uncompute parity with global frames and even-block RZZ
            # mixer U_M^{(b)}
            E1, E2 = self._mixer_edges(b=b)
            self._apply_cz_edges(E1)
            self._apply_cz_edges(E2)

            # frames selection
            C_L, C_R = self._FRAME_CYCLE[b % len(self._FRAME_CYCLE)]
            self._apply_frame(label=C_L, wires=wires, inverse=False)

            # deposit region: R_Z^{(pair,b)} and even-block RZZ on first layer edges
            # R_Z^{(pair,b)}
            delta_b = self._delta_b(b)
            for q in wires:
                idx = self._index_schedules(b=b, q=q)
                if q % 4 == b % 4:
                    # balanced two-term with Walsh signs r=(b+q) mod 4
                    i_idx = idx["i_pair"]
                    j_idx = self._modF(i_idx + delta_b)
                    r = (b + q) % 4
                    s1, s2 = self._walsh_signs(r)
                    theta = float(s1) * float(x[i_idx]) + float(s2) * float(x[j_idx])
                    qml.RZ(phi=self._pi * theta, wires=q)
                else:
                    qml.RZ(phi=self._pi * float(x[idx["tau2"]]), wires=q)

            # Even-block RZZ micro-layer on first layer edges with zero-sum assignment
            self._apply_evenblock_rzz_zero_sum(b=b, E_first=E1, x=x)

            # right frame adjoint
            self._apply_frame(label=C_R, wires=wires, inverse=True)

            # uncompute mixer
            self._apply_cz_edges(E2)
            self._apply_cz_edges(E1)

            # 6) Channel-2 upload: RY(pi/sqrt2 * x[sigma2]) then RZ(pi/phi * x[tau'])
            for q in wires:
                idx = self._index_schedules(b=b, q=q)
                qml.RY(phi=self._ry2_scale * float(x[idx["sigma2"]]), wires=q)
                qml.RZ(phi=self._rz2_scale * float(x[idx["taup"]]), wires=q)

            # 7) Alternating RX post-parity on even blocks (even wires only)
            if b % 2 == 0:
                for q in wires:
                    if q % 2 == 0:
                        idx = self._index_schedules(b=b, q=q)
                        qml.RX(phi=self._rx_micro_scale * float(x[idx["sigma3"]]), wires=q)
