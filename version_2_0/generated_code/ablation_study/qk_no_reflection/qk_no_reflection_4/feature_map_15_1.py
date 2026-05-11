import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import sqrt
from math import gcd
from typing import List, Tuple, Dict, Iterable


class CZAFGrayUNILocZeroRZZStrictFeatureMap(BaseFeatureMap):
    """CZ-AF-GrayUNI-LocZero-RZZ-Strict feature map class.

    Implements the Unified-Gray CZ Parity with Local Group Zero-Centered Pair Phases
    and Even-Block Full-Layer ZZ Micro-Coupling.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of blocks (circuit depth). Defaults to 4.
        kappa (int | None, optional): odd integer coprime with n_qubits for Gray shift; if None, set to smallest odd coprime. Defaults to None.
        epsilon_zz (float, optional): strength of the even-block RZZ micro-layer. Defaults to np.pi/64.
        enable_evenblock_zz (bool, optional): whether to include the even-block ZZ micro-coupling. Defaults to True.

    Notes:
        - Angles are deterministic linear functions of the data; no trainable parameters are used here.
        - Works with any number of qubits Q >= 1; evaluated on Q=10.
    """

    def __init__(
        self,
        n_qubits: int,
        n_blocks: int = 4,
        kappa: int | None = None,
        epsilon_zz: float = np.pi / 64.0,
        enable_evenblock_zz: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = max(1, int(n_blocks))
        self.enable_evenblock_zz: bool = bool(enable_evenblock_zz)
        self.epsilon_zz: float = float(epsilon_zz)
        # choose smallest odd integer kappa that is coprime with Q
        self.kappa: int = self._choose_kappa(n_qubits) if kappa is None else int(kappa)
        if self.kappa % 2 == 0 or gcd(self.kappa, self.n_qubits) != 1:
            # sanitize to safe choice
            self.kappa = self._choose_kappa(self.n_qubits)
        # constants
        self._phi_golden: float = (1.0 + sqrt(5.0)) / 2.0
        # stride/delta tables
        self._s1_table: List[int] = [7, 11, 13, 17, 9]
        self._s2_table: List[int] = [9, 13, 17, 7, 11]
        self._s3_table: List[int] = [11, 17, 7, 9, 13]
        self._delta_full: List[int] = [
            1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
            41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79,
        ]
        # frame library: (C_L, C_R) as strings of single-qubit gates
        self._frame_lib: List[Tuple[str, str]] = [
            ("I", "H"), ("H", "S"), ("S", "HS"), ("HS", "SH"), ("SH", "I"),
            ("HT", "TH"), ("TH", "ST"), ("ST", "TS"), ("TS", "HT"),
        ]

    # ----------------------- helpers -----------------------
    def _choose_kappa(self, q: int) -> int:
        for k in range(1, 2 * q + 1, 2):
            if gcd(k, q) == 1:
                return k
        return 1

    def _idx80(self, i: int) -> int:
        return int(i) % 80

    def _gray_order(self, Q: int) -> List[int]:
        # Gray list G is the list of qubit labels ordered by gray_value(q) = q ^ (q >> 1)
        def gray_val(v: int) -> int:
            return v ^ (v >> 1)

        G = list(range(Q))
        G.sort(key=lambda q: gray_val(q))
        return G

    def _unified_gray_perm(self, b: int) -> Tuple[List[int], Dict[int, int]]:
        # returns (pi_b_list, pos map)
        Q = self.n_qubits
        G = self._gray_order(Q)
        pos: Dict[int, int] = {q: i for i, q in enumerate(G)}
        s_b = 1 if (b % 2 == 0) else -1
        r_b = (self.kappa * b) % Q
        pi: List[int] = []
        for q in range(Q):
            idx = (pos[q] + s_b * r_b) % Q
            pi.append(G[idx])
        return pi, pos

    def _cz_layer_adjacent(self, start: int) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        for w in range(start, Q - 1, 2):
            pairs.append((w, w + 1))
        return pairs

    def _cz_brick_layers(self, ring_close: bool) -> List[List[Tuple[int, int]]]:
        # two-layer brickwork with optional ring closure on second layer
        Q = self.n_qubits
        layer1 = self._cz_layer_adjacent(start=0)
        layer2 = self._cz_layer_adjacent(start=1)
        if ring_close and Q > 2:
            layer2 = layer2 + [(Q - 1, 0)]
        return [layer1, layer2]

    def _apply_cz_layer(self, edges: Iterable[Tuple[int, int]]) -> None:
        for u, v in edges:
            qml.CZ(wires=(u, v))

    def _mixer_layers(self, b: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # returns (E_first, E_second) for U_M^{(b)}
        Q = self.n_qubits
        typ = b % 3
        if typ == 0:  # ring brick
            e1 = self._cz_layer_adjacent(start=0)
            e2 = self._cz_layer_adjacent(start=1)
            if Q > 2:
                e2 = e2 + [(Q - 1, 0)]
            return e1, e2
        if typ == 1:  # butterfly (2 layers: xor 1 then xor 2)
            e1: List[Tuple[int, int]] = []
            e2: List[Tuple[int, int]] = []
            # layer k = 0: xor 1, select q with bit0 == 0
            for q in range(Q):
                if (q & 1) == 0:
                    v = q ^ 1
                    if v < Q:
                        e1.append((q, v))
            # layer k = 1: xor 2, select q with bit1 == 0
            for q in range(Q):
                if ((q >> 1) & 1) == 0:
                    v = q ^ 2
                    if v < Q and q != v:
                        e2.append((q, v))
            return e1, e2
        # ladder: single layer of adjacent disjoint pairs
        e1 = self._cz_layer_adjacent(start=0)
        e2: List[Tuple[int, int]] = []
        return e1, e2

    def _apply_frame_seq(self, seq: str, wires: int) -> None:
        # apply sequence of single-qubit gates given by string over {I,H,S,T}
        for ch in seq:
            if ch == 'I':
                continue
            if ch == 'H':
                qml.Hadamard(wires=wires)
            elif ch == 'S':
                qml.S(wires=wires)
            elif ch == 'T':
                qml.T(wires=wires)
            else:
                # ignore unknown tokens safely
                continue

    def _apply_frame_seq_dagger(self, seq: str, wires: int) -> None:
        # inverse of a sequence is applying adjoint in reverse order
        for ch in reversed(seq):
            if ch == 'I':
                continue
            if ch == 'H':
                qml.Hadamard(wires=wires)  # H is self-adjoint
            elif ch == 'S':
                qml.adjoint(qml.S)(wires=wires)
            elif ch == 'T':
                qml.adjoint(qml.T)(wires=wires)
            else:
                continue

    def _walsh_row(self, r: int) -> List[int]:
        # 4x4 Walsh-Hadamard (Hadamard order)
        W = [
            [1, 1, 1, 1],
            [1, -1, 1, -1],
            [1, 1, -1, -1],
            [1, -1, -1, 1],
        ]
        return W[r % 4]

    def _schedules(self, b: int, pi_b: List[int]) -> Dict[str, List[int]]:
        # compute schedules for indices modulo 80
        s1 = self._s1_table[b % 5]
        s2 = self._s2_table[b % 5]
        s3 = self._s3_table[b % 5]
        o = 11 * b
        op = 13 * b
        oo = 17 * b

        Q = self.n_qubits
        sigma = [self._idx80(o + s1 * pi_b[q]) for q in range(Q)]
        tau = [self._idx80(o + 23 + s1 * pi_b[q]) for q in range(Q)]
        tau2 = [self._idx80(o + 37 + s1 * pi_b[q]) for q in range(Q)]
        sigma2 = [self._idx80(op + s2 * pi_b[q]) for q in range(Q)]
        tau_p = [self._idx80(op + 41 + s2 * pi_b[q]) for q in range(Q)]
        sigma3 = [self._idx80(oo + s3 * pi_b[q]) for q in range(Q)]
        # pairing indices
        i_idx = [self._idx80(op + s2 * pi_b[q]) for q in range(Q)]
        delta = self._delta_full[b % 32]
        j_idx = [self._idx80(i_idx[q] + delta) for q in range(Q)]
        return {
            'sigma': sigma,
            'tau': tau,
            'tau2': tau2,
            'sigma2': sigma2,
            'tau_p': tau_p,
            'sigma3': sigma3,
            'i_idx': i_idx,
            'j_idx': j_idx,
            'delta': delta,
        }

    def _apply_diffusion_block(self, b: int) -> None:
        # D_b = H^{⊗Q} -> CZ_brick^{(b)} -> H^{⊗Q}
        Q = self.n_qubits
        for q in range(Q):
            qml.Hadamard(wires=q)
        layers = self._cz_brick_layers(ring_close=(b % 2 == 1))
        for layer in layers:
            self._apply_cz_layer(edges=layer)
        for q in range(Q):
            qml.Hadamard(wires=q)

    def _pair_channel_loc_zero(self, b: int, x: np.ndarray, pi_b: List[int], sched: Dict[str, List[int]]) -> List[float]:
        # returns per-wire angle (in units of x) for RZ before multiplying by pi
        Q = self.n_qubits
        # raw theta
        theta = [0.0] * Q
        for q in range(Q):
            r = (b + q) % 4
            W = self._walsh_row(r)
            s1 = float(W[q % 2])
            s2 = float(W[2 + (q % 2)])
            i_i = sched['i_idx'][q]
            j_i = sched['j_idx'][q]
            theta[q] = s1 * float(x[i_i]) + s2 * float(x[j_i])
        # select Q_pair(b) and order by pi_b(q)
        cls = b % 4
        q_pair = [q for q in range(Q) if (q % 4) == cls]
        # order by pi_b value
        q_pair.sort(key=lambda q: pi_b[q])
        # group into size-4 groups (last may be 2 or 3)
        theta_loc = [0.0] * Q
        gsize = 4
        for i in range(0, len(q_pair), gsize):
            group = q_pair[i:i + gsize]
            if len(group) == 0:
                continue
            mean_val = float(np.mean([theta[q] for q in group]))
            for q in group:
                theta_loc[q] = theta[q] - mean_val
        # fill non-pair wires with tau2 channel raw x
        for q in range(Q):
            if q not in q_pair:
                idx = sched['tau2'][q]
                theta_loc[q] = float(x[idx])
        return theta_loc

    def _evenblock_rzz_thetas(self, b: int, edges_first: List[Tuple[int, int]], s2_b: int, delta_b: int, x: np.ndarray) -> List[float]:
        # build zero-sum ϑ_e(x) values aligned to edges_first order using edge quadruples
        thetas: List[float] = [0.0] * len(edges_first)
        if not self.enable_evenblock_zz or len(edges_first) == 0:
            return thetas
        opR = (29 + 13 * b) % 80
        # group edges in quadruples
        for gstart in range(0, len(edges_first), 4):
            group_indices = list(range(gstart, min(gstart + 4, len(edges_first))))
            if len(group_indices) < 4:
                # to strictly enforce zero-sum across all edges, set leftover group's thetas to zero
                for gi in group_indices:
                    thetas[gi] = 0.0
                continue
            # compute a,b,c,d indices from base a = oR_b + idx(e)*s2_b
            a = self._idx80(opR + group_indices[0] * s2_b)
            b_idx = self._idx80(a + delta_b)
            c = self._idx80(a + 2 * delta_b)
            d = self._idx80(a + 3 * delta_b)
            xv_a = float(x[a])
            xv_b = float(x[b_idx])
            xv_c = float(x[c])
            xv_d = float(x[d])
            vals = [xv_a + xv_b, xv_c + xv_d, -(xv_a + xv_d), -(xv_c + xv_b)]
            for local_i, gi in enumerate(group_indices):
                thetas[gi] = vals[local_i]
        return thetas

    # ----------------------- main circuit -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        # blocks
        for b in range(self.n_blocks):
            # 1) strict diffusion prelude
            self._apply_diffusion_block(b=b)

            # unified Gray permutation and schedules
            pi_b, _ = self._unified_gray_perm(b=b)
            sched = self._schedules(b=b, pi_b=pi_b)

            # 3) Channel-1 upload: RY(pi*x_sigma) then RZ(pi*x_tau)
            for q in range(Q):
                qml.RY(phi=np.pi * float(x[sched['sigma'][q]]), wires=q)
                qml.RZ(phi=np.pi * float(x[sched['tau'][q]]), wires=q)

            # 4) alternating RX micro-upload (pre-parity on odd blocks for odd wires)
            if (b % 2) == 1:
                for q in range(Q):
                    if (q % 2) == 1:
                        qml.RX(phi=(np.pi / sqrt(3.0)) * float(x[sched['sigma3'][q]]), wires=q)

            # 5) compute-uncompute parity sandwich with frames and even-block RZZ
            # mixer layers
            E_first, E_second = self._mixer_layers(b=b)
            # choose frame pair
            C_L, C_R = self._frame_lib[b % len(self._frame_lib)]

            # U_M
            self._apply_cz_layer(edges=E_first)
            if len(E_second) > 0:
                self._apply_cz_layer(edges=E_second)

            # C_{b,L}
            for q in range(Q):
                self._apply_frame_seq(seq=C_L, wires=q)

            # inner: pair-local zero-centered RZ and optional even-block RZZ layer
            # pair-local RZ angles (linear)
            theta_loc = self._pair_channel_loc_zero(b=b, x=x, pi_b=pi_b, sched=sched)
            for q in range(Q):
                qml.RZ(phi=np.pi * theta_loc[q], wires=q)

            # even-block two-qubit augmentation (ZZ only) on E_first
            if (b % 2) == 0 and self.enable_evenblock_zz and len(E_first) > 0:
                s2_b = self._s2_table[b % 5]
                delta_b = self._delta_full[b % 32]
                thetas_edges = self._evenblock_rzz_thetas(
                    b=b, edges_first=E_first, s2_b=s2_b, delta_b=delta_b, x=x
                )
                for idx, (u, v) in enumerate(E_first):
                    qml.IsingZZ(phi=self.epsilon_zz * float(thetas_edges[idx]), wires=(u, v))

            # C_{b,R}†
            for q in range(Q):
                self._apply_frame_seq_dagger(seq=C_R, wires=q)

            # U_M† (CZ is self-inverse)
            if len(E_second) > 0:
                self._apply_cz_layer(edges=E_second)
            self._apply_cz_layer(edges=E_first)

            # 6) Channel-2 upload after parity
            for q in range(Q):
                qml.RY(phi=(np.pi / sqrt(2.0)) * float(x[sched['sigma2'][q]]), wires=q)
                qml.RZ(phi=(np.pi / self._phi_golden) * float(x[sched['tau_p'][q]]), wires=q)

            # 7) alternating RX post-parity on even blocks for even wires
            if (b % 2) == 0:
                for q in range(Q):
                    if (q % 2) == 0:
                        qml.RX(phi=(np.pi / sqrt(3.0)) * float(x[sched['sigma3'][q]]), wires=q)
