import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class ACNPaMDFRZZPlusFeatureMap(BaseFeatureMap):
    """ACN‑PaM‑DF‑RZZ+ feature map.

    Asymmetric CNOT Mixer with Sparse RZZ Micro‑Deposits on Mixer Edges.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of encoding blocks (depth). Defaults to 6.

    Notes:
        - Angles and schedules are fixed and linear in the input; all indices wrap mod 80.
        - Works for any n_qubits >= 1; entangling/permutation steps are skipped when not applicable.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 6) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)

        # fixed constants per design
        self.pi: float = np.pi
        self.gamma_rx: float = np.pi / np.sqrt(3.0)
        self.ry2_scale: float = np.pi / np.sqrt(2.0)
        self.rz2_scale: float = np.pi / ((1.0 + np.sqrt(5.0)) / 2.0)  # pi / phi
        self.eps_pair: float = np.pi / 48.0

        # stride schedules (cycle length 5)
        self.s1_cycle: List[int] = [7, 11, 13, 17, 9]
        self.s2_cycle: List[int] = [9, 13, 17, 7, 11]
        self.s3_cycle: List[int] = [11, 17, 7, 9, 13]
        # difference-family cycle (length 16)
        self.delta_cycle: List[int] = [1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39]
        # permutation shift cycle over blocks
        self.perm_shift_cycle: List[int] = [1, 2, 3]
        # asymmetric global frames (left, right) per block (cycle length 5)
        self.frame_pairs: List[Tuple[str, str]] = [
            ("I", "H"),
            ("H", "S"),
            ("S", "HS"),
            ("HS", "SH"),
            ("SH", "I"),
        ]
        # Walsh-like sign mapping for two-term projections
        self.sign_pairs: List[Tuple[int, int]] = [
            (+1, +1),
            (+1, -1),
            (-1, +1),
            (-1, -1),
        ]
        # 1D sign pattern for edge deposits
        self.sign_1d: List[int] = [1, -1, 1, -1]

    # ---------------- index helpers ----------------
    @staticmethod
    def _mod80(idx: int) -> int:
        return int(idx) % 80

    def _s_params(self, b: int) -> Tuple[int, int, int]:
        return (
            self.s1_cycle[b % len(self.s1_cycle)],
            self.s2_cycle[b % len(self.s2_cycle)],
            self.s3_cycle[b % len(self.s3_cycle)],
        )

    def _offsets(self, b: int) -> Tuple[int, int, int]:
        # o_b, o'_b, o"_b
        return 11 * b, 13 * b, 17 * b

    def _sigma(self, b: int, q: int) -> int:
        s1, _, _ = self._s_params(b)
        o, _, _ = self._offsets(b)
        return self._mod80(o + q * s1)

    def _tau(self, b: int, q: int) -> int:
        s1, _, _ = self._s_params(b)
        o, _, _ = self._offsets(b)
        return self._mod80(o + 23 + q * s1)

    def _tau2(self, b: int, q: int) -> int:
        s1, _, _ = self._s_params(b)
        o, _, _ = self._offsets(b)
        return self._mod80(o + 37 + q * s1)

    def _sigma2(self, b: int, q: int) -> int:
        _, s2, _ = self._s_params(b)
        _, op, _ = self._offsets(b)
        return self._mod80(op + q * s2)

    def _tau_prime(self, b: int, q: int) -> int:
        _, s2, _ = self._s_params(b)
        _, op, _ = self._offsets(b)
        return self._mod80(op + 41 + q * s2)

    def _sigma3(self, b: int, q: int) -> int:
        _, _, s3 = self._s_params(b)
        _, _, opp = self._offsets(b)
        return self._mod80(opp + q * s3)

    # ---------------- frames and mixers ----------------
    def _apply_frame_label(self, label: str, dagger: bool = False) -> None:
        # global single-qubit frame over all wires
        wires = list(range(self.n_qubits))

        def _apply_single(op_label: str, inv: bool = False) -> None:
            for w in wires:
                if op_label == "H":
                    if inv:
                        qml.adjoint(qml.H)(wires=w)
                    else:
                        qml.H(wires=w)
                elif op_label == "S":
                    if inv:
                        qml.adjoint(qml.S)(wires=w)
                    else:
                        qml.S(wires=w)
                elif op_label == "I":
                    continue

        if label == "I":
            return
        if label in ("H", "S"):
            _apply_single(label, inv=dagger)
        elif label == "HS":
            if not dagger:
                _apply_single("H", inv=False)
                _apply_single("S", inv=False)
            else:
                _apply_single("S", inv=True)
                _apply_single("H", inv=True)
        elif label == "SH":
            if not dagger:
                _apply_single("S", inv=False)
                _apply_single("H", inv=False)
            else:
                _apply_single("H", inv=True)
                _apply_single("S", inv=True)

    def _mixer_layers_ring(self) -> List[List[Tuple[int, int]]]:
        Q = self.n_qubits
        layers: List[List[Tuple[int, int]]] = []
        if Q < 2:
            return layers
        # even layer
        even_layer: List[Tuple[int, int]] = []
        for i in range(0, Q - 1, 2):
            even_layer.append((i, i + 1))
        layers.append(even_layer)
        # odd layer with ring closure
        odd_layer: List[Tuple[int, int]] = []
        for i in range(1, Q - 1, 2):
            odd_layer.append((i, i + 1))
        odd_layer.append((Q - 1, 0))
        layers.append(odd_layer)
        return layers

    def _mixer_layers_butterfly(self) -> List[List[Tuple[int, int]]]:
        Q = self.n_qubits
        layers: List[List[Tuple[int, int]]] = []
        if Q < 2:
            return layers
        stride = 1
        layer = 0
        while stride < Q:
            current: List[Tuple[int, int]] = []
            if layer % 2 == 0:
                i = 0
                while i < Q:
                    for j in range(stride):
                        a = (i + j) % Q
                        b = (a + stride) % Q
                        if a != b:
                            current.append((a, b))
                    i += 2 * stride
            else:
                i = 0
                while i < Q:
                    for j in range(stride):
                        a = (i + j) % Q
                        b = (a + stride) % Q
                        if a != b:
                            current.append((b, a))
                    i += 2 * stride
            layers.append(current)
            stride *= 2
            layer += 1
        return layers

    def _mixer_layers_ladder(self) -> List[List[Tuple[int, int]]]:
        Q = self.n_qubits
        layers: List[List[Tuple[int, int]]] = []
        if Q < 2:
            return layers
        # single layer chain
        chain: List[Tuple[int, int]] = []
        for i in range(Q - 1):
            chain.append((i, i + 1))
        layers.append(chain)
        return layers

    def _mixer_layers(self, mtype: int) -> List[List[Tuple[int, int]]]:
        if mtype == 0:
            return self._mixer_layers_ring()
        if mtype == 1:
            return self._mixer_layers_butterfly()
        return self._mixer_layers_ladder()

    def _apply_mixer(self, mtype: int, inverse: bool = False) -> None:
        layers = self._mixer_layers(mtype)
        # flatten in order
        edges: List[Tuple[int, int]] = [e for layer in layers for e in layer]
        if inverse:
            edges = list(reversed(edges))
        for c, t in edges:
            qml.CNOT(wires=[c, t])

    # ---------------- building blocks ----------------
    def _diffusion_scaffold(self, b: int) -> None:
        Q = self.n_qubits
        for q in range(Q):
            qml.H(wires=q)
        if Q >= 2:
            if b % 2 == 0:
                for i in range(0, Q - 1, 2):
                    qml.CZ(wires=[i, i + 1])
            else:
                for i in range(1, Q - 1, 2):
                    qml.CZ(wires=[i, i + 1])
                qml.CZ(wires=[Q - 1, 0])
        for q in range(Q):
            qml.H(wires=q)

    def _channel1(self, b: int, x: np.ndarray) -> None:
        for q in range(self.n_qubits):
            qml.RY(phi=self.pi * float(x[self._sigma(b, q)]), wires=q)
            qml.RZ(phi=self.pi * float(x[self._tau(b, q)]), wires=q)

    def _channel2(self, b: int, x: np.ndarray) -> None:
        for q in range(self.n_qubits):
            qml.RY(phi=self.ry2_scale * float(x[self._sigma2(b, q)]), wires=q)
            qml.RZ(phi=self.rz2_scale * float(x[self._tau_prime(b, q)]), wires=q)

    def _micro_rx_pre(self, b: int, x: np.ndarray) -> None:
        if b % 2 == 1:
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.RX(phi=self.gamma_rx * float(x[self._sigma3(b, q)]), wires=q)

    def _micro_rx_post(self, b: int, x: np.ndarray) -> None:
        if b % 2 == 0:
            for q in range(self.n_qubits):
                if q % 2 == 0:
                    qml.RX(phi=self.gamma_rx * float(x[self._sigma3(b, q)]), wires=q)

    def _permute_ring_shift(self, b: int) -> None:
        Q = self.n_qubits
        if Q < 2:
            return
        shift = self.perm_shift_cycle[b % len(self.perm_shift_cycle)]
        wires = list(range(Q))
        perm = wires[shift:] + wires[:shift]
        qml.Permute(permutation=perm, wires=wires)

    def _rz_payload_pairing(self, b: int, x: np.ndarray) -> None:
        Q = self.n_qubits
        delta = self.delta_cycle[b % len(self.delta_cycle)]
        for q in range(Q):
            in_pair = (q % 4) == (b % 4)
            if in_pair:
                i_idx = self._sigma2(b, q)  # i_{b,q} = (o'_b + q s2_b)
                j_idx = self._mod80(i_idx + delta)  # j_{b,q} = i + Δ_b
                s1, s2 = self.sign_pairs[(b + q) % 4]
                theta = s1 * float(x[i_idx]) + s2 * float(x[j_idx])
                qml.RZ(phi=self.pi * theta, wires=q)
            else:
                qml.RZ(phi=self.pi * float(x[self._tau2(b, q)]), wires=q)

    def _select_edge_subset(self, b: int, mtype: int) -> List[Tuple[int, int]]:
        layers = self._mixer_layers(mtype)
        if not layers:
            return []
        if mtype in (0, 2):
            # ring/ladder: take every third edge (shift with block index for diversity)
            all_edges: List[Tuple[int, int]] = [e for layer in layers for e in layer]
            return [e for k, e in enumerate(all_edges) if (k % 3) == (b % 3)]
        # butterfly: use first and last layers only
        first = layers[0]
        last = layers[-1]
        return first + last

    def _rzz_edge_deposits(self, b: int, x: np.ndarray, mtype: int) -> None:
        edges = self._select_edge_subset(b=b, mtype=mtype)
        if not edges:
            return
        # edge index schedule
        _, s2, _ = self._s_params(b)
        oR = (29 + 13 * b) % 80
        delta = self.delta_cycle[b % len(self.delta_cycle)]
        for idx_e, (u, v) in enumerate(edges):
            i_e = self._mod80(oR + idx_e * s2)
            j_e = self._mod80(i_e + delta)
            s_e = self.sign_1d[(b + idx_e) % 4]
            theta_e = float(x[i_e]) + s_e * float(x[j_e])
            qml.IsingZZ(phi=self.eps_pair * theta_e, wires=[u, v])

    # ---------------- main feature map ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        B = self.n_blocks
        x = np.asarray(x).reshape(-1)

        for b in range(B):
            # 1) Diffusion scaffold
            self._diffusion_scaffold(b=b)
            # 2) Channel-1 upload
            self._channel1(b=b, x=x)
            # 3) Alternating RX pre on odd wires if b odd
            self._micro_rx_pre(b=b, x=x)
            # 4) Deterministic permutation ring shift
            self._permute_ring_shift(b=b)
            # 5) Mixer compute–deposit–uncompute with asymmetric frames and sparse RZZ deposits
            mtype = b % 3  # 0=ring,1=butterfly,2=ladder
            cL, cR = self.frame_pairs[b % len(self.frame_pairs)]
            # U_M
            self._apply_mixer(mtype=mtype, inverse=False)
            # C_{b,L}
            self._apply_frame_label(label=cL, dagger=False)
            # RZ payload (pair subset and fallback)
            self._rz_payload_pairing(b=b, x=x)
            # Sparse RZZ edge deposits
            self._rzz_edge_deposits(b=b, x=x, mtype=mtype)
            # C_{b,R}^†
            self._apply_frame_label(label=cR, dagger=True)
            # U_M^†
            self._apply_mixer(mtype=mtype, inverse=True)
            # 6) Channel-2 upload
            self._channel2(b=b, x=x)
            # 7) Alternating RX post on even wires if b even
            self._micro_rx_post(b=b, x=x)
