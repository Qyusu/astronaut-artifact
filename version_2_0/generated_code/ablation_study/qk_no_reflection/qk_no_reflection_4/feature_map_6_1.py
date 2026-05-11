import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class ACNPaMDFPermFeatureMap(BaseFeatureMap):
    """ACN‑PaM‑DF‑Perm feature map.

    Asymmetric CNOT Mixer with Difference‑Family Pairing and Deterministic Permutations.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of encoding blocks (circuit depth control). Defaults to 5.

    Notes:
        - Works with arbitrary number of qubits (>=1). For n_qubits < 2, entangling/mixing and permutation steps are skipped.
        - Angles and schedules follow the design; all feature indices wrap modulo 80.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 5) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)

        # fixed constants per design
        self.pi: float = np.pi
        self.gamma_rx: float = np.pi / np.sqrt(3.0)
        self.ry2_scale: float = np.pi / np.sqrt(2.0)
        self.rz2_scale: float = np.pi / ((1.0 + np.sqrt(5.0)) / 2.0)  # pi / phi

        # stride schedules (cycle)
        self.s1_cycle: List[int] = [7, 11, 13, 17, 9]
        self.s2_cycle: List[int] = [9, 13, 17, 7, 11]
        self.s3_cycle: List[int] = [11, 17, 7, 9, 13]
        # pair difference cycle (length 16), all coprime to 80
        self.delta_cycle: List[int] = [1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39]
        # permutation shift cycle over blocks
        self.perm_shift_cycle: List[int] = [1, 2, 3]
        # frame pair cycle over blocks
        self.frame_pairs: List[Tuple[str, str]] = [
            ("I", "H"),
            ("H", "S"),
            ("S", "HS"),
            ("HS", "SH"),
            ("SH", "I"),
        ]
        # Walsh-like sign mapping for two-term projections (rows r=0..3)
        self.sign_pairs: List[Tuple[int, int]] = [
            (+1, +1),
            (+1, -1),
            (-1, +1),
            (-1, -1),
        ]

    # --------------- index helpers ---------------
    @staticmethod
    def _mod80(idx: int) -> int:
        return int(idx) % 80

    def _s_params(self, b: int) -> Tuple[int, int, int]:
        s1 = self.s1_cycle[b % len(self.s1_cycle)]
        s2 = self.s2_cycle[b % len(self.s2_cycle)]
        s3 = self.s3_cycle[b % len(self.s3_cycle)]
        return s1, s2, s3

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

    # --------------- frames and mixers ---------------
    def _apply_frame_label(self, label: str, dagger: bool = False) -> None:
        # Apply global single-qubit frame on all wires
        # Labels: I, H, S, HS, SH
        wires = list(range(self.n_qubits))

        def _apply_single(op_label: str, inv: bool = False) -> None:
            for w in wires:
                if op_label == "H":
                    # H is self-adjoint
                    qml.H(wires=w)
                elif op_label == "S":
                    if inv:
                        qml.adjoint(qml.S)(wires=w)
                    else:
                        qml.S(wires=w)
                elif op_label == "I":
                    # identity → no-op
                    continue
                else:
                    # should not reach here
                    continue

        if label == "I":
            return
        if label in ("H", "S"):
            _apply_single(label, inv=dagger)
        elif label == "HS":
            # interpret as H then S (code order)
            if not dagger:
                _apply_single("H", inv=False)
                _apply_single("S", inv=False)
            else:
                # (HS)^† = S^† H^†
                _apply_single("S", inv=True)
                _apply_single("H", inv=True)
        elif label == "SH":
            # interpret as S then H
            if not dagger:
                _apply_single("S", inv=False)
                _apply_single("H", inv=False)
            else:
                # (SH)^† = H^† S^†
                _apply_single("H", inv=True)
                _apply_single("S", inv=True)

    def _mixer_edges_ring(self) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        edges: List[Tuple[int, int]] = []
        if Q < 2:
            return edges
        # even layer: (0->1), (2->3), ...
        for i in range(0, Q - 1, 2):
            edges.append((i, i + 1))
        # odd layer with ring closure: (1->2), (3->4), ..., (Q-1->0)
        for i in range(1, Q - 1, 2):
            edges.append((i, i + 1))
        edges.append((Q - 1, 0))
        return edges

    def _mixer_edges_butterfly(self) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        edges: List[Tuple[int, int]] = []
        if Q < 2:
            return edges
        stride = 1
        layer = 0
        while stride < Q:
            # one butterfly layer at stride
            if layer % 2 == 0:
                # forward direction
                i = 0
                while i < Q:
                    for j in range(stride):
                        a = (i + j) % Q
                        b = (a + stride) % Q
                        if a != b:
                            edges.append((a, b))
                    i += 2 * stride
            else:
                # reverse direction
                i = 0
                while i < Q:
                    for j in range(stride):
                        a = (i + j) % Q
                        b = (a + stride) % Q
                        if a != b:
                            edges.append((b, a))
                    i += 2 * stride
            stride *= 2
            layer += 1
        return edges

    def _mixer_edges_ladder(self) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        edges: List[Tuple[int, int]] = []
        if Q < 2:
            return edges
        # prefix-XOR chain 0->1->2->...->Q-1
        for i in range(Q - 1):
            edges.append((i, i + 1))
        return edges

    def _apply_mixer(self, mtype: int, inverse: bool = False) -> None:
        # mtype: 0=ring, 1=butterfly, 2=ladder
        if mtype == 0:
            edges = self._mixer_edges_ring()
        elif mtype == 1:
            edges = self._mixer_edges_butterfly()
        else:
            edges = self._mixer_edges_ladder()
        if inverse:
            edges = list(reversed(edges))
        for c, t in edges:
            qml.CNOT(wires=[c, t])

    # --------------- building blocks ---------------
    def _diffusion_scaffold(self, b: int) -> None:
        Q = self.n_qubits
        # H^{⊗Q}
        for q in range(Q):
            qml.H(wires=q)
        # CZ brick: alternate even/odd pairing with ring closure on odd b
        if Q >= 2:
            if b % 2 == 0:
                # even bricks: (0,1), (2,3), ... no wrap
                for i in range(0, Q - 1, 2):
                    qml.CZ(wires=[i, i + 1])
            else:
                # odd bricks: (1,2), (3,4), ... plus ring closure (Q-1,0)
                for i in range(1, Q - 1, 2):
                    qml.CZ(wires=[i, i + 1])
                qml.CZ(wires=[Q - 1, 0])
        # H^{⊗Q}
        for q in range(Q):
            qml.H(wires=q)

    def _channel1(self, b: int, x: np.ndarray) -> None:
        Q = self.n_qubits
        for q in range(Q):
            idx_y = self._sigma(b, q)
            idx_z = self._tau(b, q)
            qml.RY(phi=self.pi * float(x[idx_y]), wires=q)
            qml.RZ(phi=self.pi * float(x[idx_z]), wires=q)

    def _channel2(self, b: int, x: np.ndarray) -> None:
        Q = self.n_qubits
        for q in range(Q):
            idx_y = self._sigma2(b, q)
            idx_z = self._tau_prime(b, q)
            qml.RY(phi=self.ry2_scale * float(x[idx_y]), wires=q)
            qml.RZ(phi=self.rz2_scale * float(x[idx_z]), wires=q)

    def _micro_rx_pre(self, b: int, x: np.ndarray) -> None:
        if b % 2 == 1:
            # pre-parity RX on odd wires
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    idx = self._sigma3(b, q)
                    qml.RX(phi=self.gamma_rx * float(x[idx]), wires=q)

    def _micro_rx_post(self, b: int, x: np.ndarray) -> None:
        if b % 2 == 0:
            # post-parity RX on even wires
            for q in range(self.n_qubits):
                if q % 2 == 0:
                    idx = self._sigma3(b, q)
                    qml.RX(phi=self.gamma_rx * float(x[idx]), wires=q)

    def _permute_ring_shift(self, b: int) -> None:
        Q = self.n_qubits
        if Q < 2:
            return
        shift = self.perm_shift_cycle[b % len(self.perm_shift_cycle)]
        wires = list(range(Q))
        # rotate left by 'shift'
        perm = wires[shift:] + wires[:shift]
        qml.Permute(permutation=perm, wires=wires)

    def _rz_payload_pairing(self, b: int, x: np.ndarray) -> None:
        Q = self.n_qubits
        delta = self.delta_cycle[b % len(self.delta_cycle)]
        for q in range(Q):
            in_pair = (q % 4) == (b % 4)
            if in_pair:
                # theta^{pair}_{b,q} = s1 * x[i] + s2 * x[j]
                i_idx = self._sigma2(b, q)  # i_{b,q} = (o'_b + q s2_b)
                j_idx = self._mod80(i_idx + delta)  # j_{b,q} = i + Δ_b
                s1, s2 = self.sign_pairs[(b + q) % 4]
                theta = s1 * float(x[i_idx]) + s2 * float(x[j_idx])
                qml.RZ(phi=self.pi * theta, wires=q)
            else:
                # fallback single-feature Z rotation using τ2_b
                idx = self._tau2(b, q)
                qml.RZ(phi=self.pi * float(x[idx]), wires=q)

    # --------------- main feature map ---------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        B = self.n_blocks

        # ensure numeric array access
        x = np.asarray(x).reshape(-1)

        for b in range(B):
            # 1) Diffusion scaffold
            self._diffusion_scaffold(b=b)

            # 2) Channel-1 upload
            self._channel1(b=b, x=x)

            # 3) Alternating RX pre (on odd wires if b odd)
            self._micro_rx_pre(b=b, x=x)

            # 4) Deterministic permutation (ring shift)
            self._permute_ring_shift(b=b)

            # 5) Compute–uncompute parity via CNOT mixer with asymmetric frames
            # mixer type cycles with b mod 3: 0=ring,1=butterfly,2=ladder
            mtype = b % 3
            # left/right frame labels cycle with b mod 5
            cL, cR = self.frame_pairs[b % len(self.frame_pairs)]

            # U_M
            self._apply_mixer(mtype=mtype, inverse=False)
            # C_{b,L}
            self._apply_frame_label(label=cL, dagger=False)
            # RZ payload
            self._rz_payload_pairing(b=b, x=x)
            # C_{b,R}^†
            self._apply_frame_label(label=cR, dagger=True)
            # U_M^†
            self._apply_mixer(mtype=mtype, inverse=True)

            # 6) Channel-2 upload (incommensurate scales)
            self._channel2(b=b, x=x)

            # 7) Alternating RX post (on even wires if b even)
            self._micro_rx_post(b=b, x=x)
