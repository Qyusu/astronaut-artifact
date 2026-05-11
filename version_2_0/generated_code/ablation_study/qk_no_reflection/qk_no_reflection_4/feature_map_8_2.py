import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class CNOTAFRZZ0TPlusFeatureMap(BaseFeatureMap):
    """CNOT-AF-RZZ0-T+: CNOT Parity Mixer with T-enriched Asymmetric Frames and
    Layer-Balanced Zero-Sum RZZ Edge Deposits.

    Args:
        n_qubits (int): number of qubits.
        n_blocks (int, optional): number of blocks. Defaults to 6.
        rzz_epsilon_scale (float, optional): tiny ZZ scale (ε_pair). Defaults to np.pi/64.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 6, rzz_epsilon_scale: float = np.pi / 64.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)
        self.rzz_epsilon_scale: float = float(rzz_epsilon_scale)

        # fixed constants
        self._phi: float = (1.0 + np.sqrt(5.0)) / 2.0  # golden ratio
        self._delta_full: List[int] = [
            1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
            41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79
        ]
        # (C_L, C_R) frame library
        self._frame_pairs: List[Tuple[str, str]] = [
            ("I", "H"), ("H", "S"), ("S", "HS"), ("HS", "SH"), ("SH", "I"),
            ("HT", "TH"), ("TH", "ST"), ("ST", "TS"), ("TS", "HT")
        ]

    # ---------------- helpers ----------------
    @staticmethod
    def _mod80(idx: int) -> int:
        return int(idx % 80)

    @staticmethod
    def _walsh_signs(r: int) -> Tuple[int, int]:
        # four balanced 2-term sign patterns
        patterns = {
            0: (1, 1),
            1: (1, -1),
            2: (-1, 1),
            3: (-1, -1),
        }
        return patterns[r & 3]

    def _apply_frame(self, name: str, dagger: bool, wires: List[int]) -> None:
        # Apply products of single-qubit frames with optional adjoint
        if name == "I":
            return
        ops = list(name)

        def _apply(letter: str, w: int, inv: bool) -> None:
            if letter == "H":
                qml.Hadamard(wires=w)
            elif letter == "S":
                if inv:
                    qml.adjoint(qml.S)(wires=w)
                else:
                    qml.S(wires=w)
            elif letter == "T":
                if inv:
                    qml.adjoint(qml.T)(wires=w)
                else:
                    qml.T(wires=w)
            else:
                return

        if not dagger:
            for w in wires:
                for letter in ops:
                    _apply(letter=letter, w=w, inv=False)
        else:
            for w in wires:
                for letter in reversed(ops):
                    _apply(letter=letter, w=w, inv=True)

    def _cz_brick(self, b: int) -> None:
        # Alternating CZ brickwork; ring closure on odd b
        Q = self.n_qubits
        if Q < 2:
            return
        if b % 2 == 0:
            for i in range(0, Q - 1, 2):
                qml.CZ(wires=[i, i + 1])
        else:
            for i in range(1, Q - 1, 2):
                qml.CZ(wires=[i, i + 1])
            if Q > 2:
                qml.CZ(wires=[Q - 1, 0])

    def _mixer_layers(self, b: int) -> List[List[Tuple[int, int]]]:
        # Build CNOT mixer layers for topology cycling with b mod 3
        Q = self.n_qubits
        layers: List[List[Tuple[int, int]]] = []
        if Q < 2:
            return layers
        topo = ["ring", "butterfly", "ladder"][b % 3]
        if topo == "ring":
            layer0: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, Q - 1, 2)]
            layer1: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, Q - 1, 2)]
            layer1.append((Q - 1, 0))
            layers = [layer0, layer1]
        elif topo == "butterfly":
            d = 1
            while d < Q:
                seen = set()
                layer: List[Tuple[int, int]] = []
                for q in range(Q):
                    t = (q + d) % Q
                    a, c = (q, t) if q < t else (t, q)
                    if a != c and (a, c) not in seen:
                        layer.append((a, c))
                        seen.add((a, c))
                layers.append(layer)
                d *= 2
        else:  # ladder -> split chain into two layers
            layer0 = [(i, i + 1) for i in range(0, Q - 1, 2)]
            layer1 = [(i, i + 1) for i in range(1, Q - 1, 2)]
            layers = [layer0, layer1]
        return layers

    def _apply_cnot_mixer(self, b: int) -> List[List[Tuple[int, int]]]:
        layers = self._mixer_layers(b=b)
        for layer in layers:
            for (u, v) in layer:
                qml.CNOT(wires=[u, v])
        return layers

    # ---------------- feature map ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the CNOT-AF-RZZ0-T+ feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q == 0:
            return
        wires = list(range(Q))

        pi = float(np.pi)
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        inv_sqrt3 = 1.0 / np.sqrt(3.0)
        phi = self._phi

        for b in range(self.n_blocks):
            # stride schedules and offsets
            s1_list = [7, 11, 13, 17, 9]
            s2_list = [9, 13, 17, 7, 11]
            s3_list = [11, 17, 7, 9, 13]
            s1 = s1_list[b % 5]
            s2 = s2_list[b % 5]
            s3 = s3_list[b % 5]
            o = 11 * b
            op = 13 * b
            od = 17 * b

            def sigma(q: int) -> int:
                return self._mod80(o + q * s1)

            def tau(q: int) -> int:
                return self._mod80(o + 23 + q * s1)

            def tau2(q: int) -> int:
                return self._mod80(o + 37 + q * s1)

            def sigma2(q: int) -> int:
                return self._mod80(op + q * s2)

            def tau_p(q: int) -> int:
                return self._mod80(op + 41 + q * s2)

            def sigma3(q: int) -> int:
                return self._mod80(od + q * s3)

            # 1) Diffusion scaffold
            for q in wires:
                qml.Hadamard(wires=q)
            self._cz_brick(b=b)
            for q in wires:
                qml.Hadamard(wires=q)

            # 2) Channel-1 upload
            for q in wires:
                qml.RY(phi=pi * float(x[sigma(q)]), wires=q)
                qml.RZ(phi=pi * float(x[tau(q)]), wires=q)

            # 3) Pre-parity RX on odd blocks, odd wires
            if b % 2 == 1:
                for q in wires:
                    if q % 2 == 1:
                        qml.RX(phi=pi * inv_sqrt3 * float(x[sigma3(q)]), wires=q)

            # 4) Compute–deposit–uncompute with frames and per-layer RZZ zero-sum
            layers = self._apply_cnot_mixer(b=b)  # U_M
            C_L, C_R = self._frame_pairs[b % len(self._frame_pairs)]
            self._apply_frame(name=C_L, dagger=False, wires=wires)

            # a) RZ pair/linear deposits
            delta_b = self._delta_full[b % len(self._delta_full)]
            for q in wires:
                if (q % 4) == (b % 4):
                    i_idx = self._mod80(op + q * s2)
                    j_idx = self._mod80(i_idx + delta_b)
                    s1_w, s2_w = self._walsh_signs((b + q) % 4)
                    theta = s1_w * float(x[i_idx]) + s2_w * float(x[j_idx])
                    qml.RZ(phi=pi * theta, wires=q)
                else:
                    qml.RZ(phi=pi * float(x[tau2(q)]), wires=q)

            # b) Per-layer sparse RZZ with zero-sum per layer
            oR_b = (29 + 13 * b) % 80
            for L_idx, layer in enumerate(layers):
                if not layer:
                    continue
                # select every third edge deterministically
                sel_edges = [layer[k] for k in range(0, len(layer), 3)]
                G4 = len(sel_edges) // 4  # only full quadruples to keep exact zero-sum per layer
                for g in range(G4):
                    a_idx = self._mod80(oR_b + g * s2)
                    b_idx = self._mod80(a_idx + delta_b)
                    c_idx = self._mod80(a_idx + 2 * delta_b)
                    d_idx = self._mod80(a_idx + 3 * delta_b)
                    thetas = [
                        float(x[a_idx]) + float(x[b_idx]),
                        float(x[c_idx]) + float(x[d_idx]),
                        - (float(x[a_idx]) + float(x[d_idx])),
                        - (float(x[c_idx]) + float(x[b_idx]))
                    ]
                    base = 4 * g
                    for k in range(4):
                        (u, v) = sel_edges[base + k]
                        qml.IsingZZ(phi=self.rzz_epsilon_scale * thetas[k], wires=[u, v])

            # right frame adjoint and uncompute mixer
            self._apply_frame(name=C_R, dagger=True, wires=wires)
            self._apply_cnot_mixer(b=b)  # U_M^† (self-inverse)

            # 5) Channel-2 upload
            for q in wires:
                qml.RY(phi=pi * inv_sqrt2 * float(x[sigma2(q)]), wires=q)
                qml.RZ(phi=pi * (1.0 / phi) * float(x[tau_p(q)]), wires=q)

            # 6) Post-parity RX on even blocks, even wires
            if b % 2 == 0:
                for q in wires:
                    if q % 2 == 0:
                        qml.RX(phi=pi * inv_sqrt3 * float(x[sigma3(q)]), wires=q)
