import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, sqrt, pi
from typing import Dict, List, Tuple


class CZAFDFGrayUNIRZZFullTheta0(BaseFeatureMap):
    """CZ‑AF‑DF‑GrayUNI‑RZZFull‑θ0 feature map.

    Unified‑Gray CZ Parity with Even‑Block Full‑Layer RZZ and Zero‑Centered Pair Phases.
    Works for any number of qubits and uses linear, deterministic encodings.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 4, kappa: int | None = None) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            n_blocks (int, optional): number of repeat blocks (circuit depth). Defaults to 4.
            kappa (int | None, optional): odd integer coprime with n_qubits for Gray shift. If None,
                selects the smallest odd >=3 coprime with n_qubits (or 1 if Q<=1). Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_blocks: int = max(1, int(n_blocks))
        self.kappa: int = self._choose_kappa(n_qubits) if kappa is None else (
            kappa if (kappa % 2 == 1 and gcd(max(1, n_qubits), kappa) == 1) else self._choose_kappa(n_qubits)
        )

        # constants
        self._feat_dim: int = 80
        self._phi: float = (1.0 + sqrt(5.0)) / 2.0
        self.epsilon_rzz: float = pi / 64.0

        # frame pairs cycling (C_L, C_R)
        self._frame_pairs: List[Tuple[str, str]] = [
            ("I", "H"), ("H", "S"), ("S", "HS"), ("HS", "SH"), ("SH", "I"),
            ("HT", "TH"), ("TH", "ST"), ("ST", "TS"), ("TS", "HT"),
        ]

        # difference-family deltas (length 32)
        self._delta_full: List[int] = [
            1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
            41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79,
        ]

        # stride cycles (period 5)
        self._s1_cycle: List[int] = [7, 11, 13, 17, 9]
        self._s2_cycle: List[int] = [9, 13, 17, 7, 11]
        self._s3_cycle: List[int] = [11, 17, 7, 9, 13]

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q: int = self.n_qubits
        B: int = self.n_blocks
        if Q <= 0:
            return

        # Precompute Gray ordering and inverse positions
        gray_order: List[int] = self._gray_order(Q)
        pos_in_gray: Dict[int, int] = {q: i for i, q in enumerate(gray_order)}

        for b in range(B):
            # 1) Diffusion scaffold D_b = H^⊗Q -> CZ_brick^(b) -> H^⊗Q
            for q in range(Q):
                qml.H(wires=q)
            for (u, v) in self._diffusion_brick_edges(Q=Q, block=b):
                qml.CZ(wires=[u, v])
            for q in range(Q):
                qml.H(wires=q)

            # 2) Unified strengthened Gray permutation π_b
            s_b: int = 1 if (b % 2 == 0) else -1
            r_b: int = (self.kappa * b) % Q if Q > 0 else 0
            pi_b_map: Dict[int, int] = {q: gray_order[(pos_in_gray[q] + s_b * r_b) % Q] for q in range(Q)}

            # schedules (mod 80)
            s1_b: int = self._s1_cycle[b % 5]
            s2_b: int = self._s2_cycle[b % 5]
            s3_b: int = self._s3_cycle[b % 5]
            o_b: int = 11 * b
            op_b: int = 13 * b
            oo_b: int = 17 * b
            delta_b: int = self._delta_full[b % 32]

            def idx80(v: int) -> int:
                return v % self._feat_dim

            def sigma(q: int) -> int:
                return idx80(o_b + s1_b * pi_b_map[q])

            def tau(q: int) -> int:
                return idx80(o_b + 23 + s1_b * pi_b_map[q])

            def tau2(q: int) -> int:
                return idx80(o_b + 37 + s1_b * pi_b_map[q])

            def sigma2(q: int) -> int:
                return idx80(op_b + s2_b * pi_b_map[q])

            def taup(q: int) -> int:
                return idx80(op_b + 41 + s2_b * pi_b_map[q])

            def sigma3(q: int) -> int:
                return idx80(oo_b + s3_b * pi_b_map[q])

            def i_idx(q: int) -> int:
                return idx80(op_b + s2_b * pi_b_map[q])

            def j_idx(q: int) -> int:
                return idx80(i_idx(q) + delta_b)

            # 3) Channel-1 upload
            for q in range(Q):
                qml.RY(phi=pi * float(x[sigma(q)]), wires=q)
                qml.RZ(phi=pi * float(x[tau(q)]), wires=q)

            # 4) Alternating RX (pre on odd blocks, odd wires)
            if b % 2 == 1:
                for q in range(Q):
                    if q % 2 == 1:
                        qml.RX(phi=(pi / sqrt(3.0)) * float(x[sigma3(q)]), wires=q)

            # 5) Parity compute–deposit–uncompute
            layers, first_edges = self._mixer_layers(Q=Q, block=b)
            # U_M compute
            for layer in layers:
                for (u, v) in layer:
                    qml.CZ(wires=[u, v])

            # frames
            C_L, C_R = self._frame_pairs[b % len(self._frame_pairs)]
            self._apply_frame(frame=C_L, inverse=False, Q=Q)

            # deposit: zero-centered pair channel on Q_pair(b)
            pair_mod: int = b % 4
            pair_indices: List[int] = [q for q in range(Q) if (q % 4) == pair_mod]
            thetas: Dict[int, float] = {}
            if len(pair_indices) > 0:
                # initial Walsh-signed two-term projections
                for q in pair_indices:
                    r_w = (b + q) % 4
                    s1, s2 = self._walsh_pair_signs(row=r_w)
                    th = s1 * float(x[i_idx(q)]) + s2 * float(x[j_idx(q)])
                    thetas[q] = th
                # zero-center: subtract mean so sum over Q_pair(b) is exactly 0
                mu = sum(thetas.values()) / float(len(pair_indices))
                for q in pair_indices:
                    theta_c = thetas[q] - mu
                    qml.RZ(phi=pi * theta_c, wires=q)
            # remaining wires: one-to-one RZ with tau2
            for q in range(Q):
                if q not in pair_indices:
                    qml.RZ(phi=pi * float(x[tau2(q)]), wires=q)

            # even-block RZZ micro-layer with global zero-sum across first_edges
            if b % 2 == 0 and len(first_edges) > 0:
                oR_b: int = (29 + 13 * b) % self._feat_dim
                nE: int = len(first_edges)
                full_quad: int = (nE // 4) * 4
                # regular quadruples
                for base in range(0, full_quad, 4):
                    for k in range(4):
                        e_idx = base + k
                        (u, v) = first_edges[e_idx]
                        a = (oR_b + e_idx * s2_b) % self._feat_dim
                        b_idx = (a + delta_b) % self._feat_dim
                        c = (a + 2 * delta_b) % self._feat_dim
                        d = (a + 3 * delta_b) % self._feat_dim
                        vab = float(x[a]) + float(x[b_idx])
                        vcd = float(x[c]) + float(x[d])
                        vad = float(x[a]) + float(x[d])
                        vcb = float(x[c]) + float(x[b_idx])
                        if k == 0:
                            theta_e = vab
                        elif k == 1:
                            theta_e = vcd
                        elif k == 2:
                            theta_e = -vad
                        else:
                            theta_e = -vcb
                        qml.IsingZZ(phi=self.epsilon_rzz * theta_e, wires=[u, v])
                # leftover edges: enforce local zero-sum
                rem = nE - full_quad
                if rem > 0:
                    edges_rem = first_edges[full_quad:]
                    base_idx = full_quad
                    a = (oR_b + base_idx * s2_b) % self._feat_dim
                    b_idx = (a + delta_b) % self._feat_dim
                    c = (a + 2 * delta_b) % self._feat_dim
                    d = (a + 3 * delta_b) % self._feat_dim
                    vab = float(x[a]) + float(x[b_idx])
                    vcd = float(x[c]) + float(x[d])
                    if rem == 1:
                        (u0, v0) = edges_rem[0]
                        qml.IsingZZ(phi=0.0, wires=[u0, v0])
                    elif rem == 2:
                        (u0, v0) = edges_rem[0]
                        (u1, v1) = edges_rem[1]
                        qml.IsingZZ(phi=self.epsilon_rzz * vab, wires=[u0, v0])
                        qml.IsingZZ(phi=self.epsilon_rzz * (-vab), wires=[u1, v1])
                    else:  # rem == 3
                        (u0, v0) = edges_rem[0]
                        (u1, v1) = edges_rem[1]
                        (u2, v2) = edges_rem[2]
                        theta0 = vab
                        theta1 = vcd
                        theta2 = -(theta0 + theta1)
                        qml.IsingZZ(phi=self.epsilon_rzz * theta0, wires=[u0, v0])
                        qml.IsingZZ(phi=self.epsilon_rzz * theta1, wires=[u1, v1])
                        qml.IsingZZ(phi=self.epsilon_rzz * theta2, wires=[u2, v2])

            # apply right frame inverse and uncompute mixer
            self._apply_frame(frame=C_R, inverse=True, Q=Q)
            for layer in reversed(layers):
                for (u, v) in reversed(layer):
                    qml.CZ(wires=[u, v])

            # 6) Channel-2 upload
            for q in range(Q):
                qml.RY(phi=(pi / sqrt(2.0)) * float(x[sigma2(q)]), wires=q)
                qml.RZ(phi=(pi / self._phi) * float(x[taup(q)]), wires=q)

            # 7) Alternating RX (post on even blocks, even wires)
            if b % 2 == 0:
                for q in range(Q):
                    if q % 2 == 0:
                        qml.RX(phi=(pi / sqrt(3.0)) * float(x[sigma3(q)]), wires=q)

    # --------------------- helpers ---------------------
    @staticmethod
    def _choose_kappa(Q: int) -> int:
        if Q <= 1:
            return 1
        k = 3
        while True:
            if gcd(k, Q) == 1:
                return k
            k += 2

    @staticmethod
    def _gray_order(Q: int) -> List[int]:
        # Gray list G by sorting indices by Gray value g(i)=i^(i>>1)
        pairs: List[Tuple[int, int]] = [(i ^ (i >> 1), i) for i in range(Q)]
        pairs.sort(key=lambda t: t[0])
        return [idx for _, idx in pairs]

    @staticmethod
    def _diffusion_brick_edges(Q: int, block: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if Q < 2:
            return edges
        if block % 2 == 0:
            for i in range(0, Q - 1, 2):
                edges.append((i, i + 1))
        else:
            for i in range(1, Q - 1, 2):
                edges.append((i, i + 1))
            edges.append((Q - 1, 0))
        return edges

    @staticmethod
    def _mixer_layers(Q: int, block: int) -> Tuple[List[List[Tuple[int, int]]], List[Tuple[int, int]]]:
        # cycle among ring, butterfly, ladder
        def ring_layers() -> List[List[Tuple[int, int]]]:
            l0: List[Tuple[int, int]] = []
            l1: List[Tuple[int, int]] = []
            for i in range(0, Q - 1, 2):
                l0.append((i, i + 1))
            for i in range(1, Q - 1, 2):
                l1.append((i, i + 1))
            l1.append((Q - 1, 0))
            return [l0, l1]

        def ladder_layers() -> List[List[Tuple[int, int]]]:
            l0: List[Tuple[int, int]] = []
            l1: List[Tuple[int, int]] = []
            for i in range(0, Q - 1, 2):
                l0.append((i, i + 1))
            for i in range(1, Q - 1, 2):
                l1.append((i, i + 1))
            return [l0, l1]

        def butterfly_layers() -> List[List[Tuple[int, int]]]:
            l0_set: set[Tuple[int, int]] = set()
            l1_set: set[Tuple[int, int]] = set()
            for i in range(Q):
                j = i ^ 1
                if 0 <= j < Q:
                    a, b = (i, j) if i < j else (j, i)
                    if a != b:
                        l0_set.add((a, b))
            for i in range(Q):
                j = i ^ 2
                if 0 <= j < Q:
                    a, b = (i, j) if i < j else (j, i)
                    if a != b:
                        l1_set.add((a, b))
            l0 = sorted(list(l0_set))
            l1 = sorted(list(l1_set))
            return [l0, l1]

        pattern = block % 3
        if pattern == 0:
            layers = ring_layers()
        elif pattern == 1:
            layers = butterfly_layers()
        else:
            layers = ladder_layers()
        first_edges = layers[0]
        return layers, first_edges

    def _apply_frame(self, frame: str, inverse: bool, Q: int) -> None:
        # Apply global single-qubit frame composed of characters in {I,H,S,T}
        seq: List[str] = list(frame) if frame else []
        if len(seq) == 0:
            return
        if inverse:
            seq = list(reversed(seq))
        for gate_char in seq:
            if gate_char == 'I':
                continue
            if gate_char == 'H':
                for q in range(Q):
                    qml.H(wires=q)
            elif gate_char == 'S':
                if inverse:
                    for q in range(Q):
                        qml.S(wires=q); qml.S(wires=q); qml.S(wires=q)
                else:
                    for q in range(Q):
                        qml.S(wires=q)
            elif gate_char == 'T':
                if inverse:
                    for q in range(Q):
                        for _ in range(7):
                            qml.T(wires=q)
                else:
                    for q in range(Q):
                        qml.T(wires=q)
            else:
                continue

    @staticmethod
    def _walsh_pair_signs(row: int) -> Tuple[int, int]:
        r = row % 4
        if r == 0:
            return (1, 1)
        if r == 1:
            return (1, -1)
        if r == 2:
            return (-1, 1)
        return (-1, -1)
