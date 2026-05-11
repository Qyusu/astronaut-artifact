import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class HyMi2C_TRZZ1_ShiftColorFeatureMap(BaseFeatureMap):
    """HyMi-2C-T-RZZ1-ShiftColor feature map.

    - Hybrid CZ/CNOT mixers (ring/butterfly/ladder) with compute-uncompute
    - Alternating two-channel uploads with incommensurate scales
    - Block-shifted two-color T-enriched frames (parity par_b(q)=(q+b) mod 2)
    - First-layer-only local zero-sum RZZ on odd (CNOT) blocks

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of encoding blocks. Default: 3
        epsilon_pair (float, optional): scale for first-layer RZZ couplings. Default: pi/64
    """

    def __init__(self, n_qubits: int, n_blocks: int = 3, epsilon_pair: float = np.pi / 64.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = max(1, int(n_blocks))
        self.epsilon_pair: float = float(epsilon_pair)

        # constants
        self.n_features: int = 80
        self._phi: float = (1.0 + np.sqrt(5.0)) / 2.0
        self._inv_sqrt2: float = 1.0 / np.sqrt(2.0)
        self._inv_sqrt3: float = 1.0 / np.sqrt(3.0)

        # T-enriched frame library: pairs (Left, Right), tokens in {I,H,S,T} concatenations
        self._frames_lib: List[Tuple[str, str]] = [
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

        # difference-family deltas (length 32)
        self._deltas: List[int] = [
            1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
            41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79,
        ]

    # ---------------- schedules and helpers ----------------
    def _schedules(self, b: int) -> Tuple[int, int, int, int, int, int]:
        s1 = [7, 11, 13, 17, 9][b % 5]
        s2 = [9, 13, 17, 7, 11][b % 5]
        s3 = [11, 17, 7, 9, 13][b % 5]
        o = 11 * b
        op = 13 * b
        opp = 17 * b
        return s1, s2, s3, o, op, opp

    def _idx_mod(self, k: int) -> int:
        return int(k % self.n_features)

    # ---------------- diffusion block ----------------
    def _hadamard_all(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    def _cz_brick(self, start_parity: int, ring_closure: bool) -> None:
        Q = self.n_qubits
        for a in range(start_parity, Q - 1, 2):
            qml.CZ(wires=[a, a + 1])
        if ring_closure and Q > 2 and start_parity == 1:
            qml.CZ(wires=[Q - 1, 0])

    # ---------------- channels and micro-RX ----------------
    def _apply_channel(self, x: np.ndarray, b: int, which: int) -> None:
        s1, s2, _s3, o, op, _opp = self._schedules(b)
        if which == 1:
            # Channel-1: RY(pi*x_sigma), RZ(pi*x_tau)
            for q in range(self.n_qubits):
                sigma = self._idx_mod(o + q * s1)
                tau = self._idx_mod(o + 23 + q * s1)
                qml.RY(phi=np.pi * x[sigma], wires=q)
                qml.RZ(phi=np.pi * x[tau], wires=q)
        else:
            # Channel-2: RY((pi/sqrt2)*x_sigma2), RZ((pi/phi)*x_tau')
            for q in range(self.n_qubits):
                sigma2 = self._idx_mod(op + q * s2)
                taup = self._idx_mod(op + 41 + q * s2)
                qml.RY(phi=(np.pi * self._inv_sqrt2) * x[sigma2], wires=q)
                qml.RZ(phi=(np.pi / self._phi) * x[taup], wires=q)

    def _apply_micro_rx(self, x: np.ndarray, b: int, when: str) -> None:
        s1, s2, s3, _o, _op, opp = self._schedules(b)
        scale = np.pi * self._inv_sqrt3
        if when == "pre" and (b % 2 == 1):
            for q in range(1, self.n_qubits, 2):  # odd wires
                idx = self._idx_mod(opp + q * s3)
                qml.RX(phi=scale * x[idx], wires=q)
        if when == "post" and (b % 2 == 0):
            for q in range(0, self.n_qubits, 2):  # even wires
                idx = self._idx_mod(opp + q * s3)
                qml.RX(phi=scale * x[idx], wires=q)

    # ---------------- frames ----------------
    def _apply_token(self, token: str, wire: int, dagger: bool = False) -> None:
        if token == "I":
            return
        ops = list(token)
        if not dagger:
            for t in ops:
                if t == "H":
                    qml.Hadamard(wires=wire)
                elif t == "S":
                    qml.S(wires=wire)
                elif t == "T":
                    qml.T(wires=wire)
        else:
            for t in reversed(ops):
                if t == "H":
                    qml.Hadamard(wires=wire)
                elif t == "S":
                    qml.adjoint(qml.S)(wires=wire)
                elif t == "T":
                    qml.adjoint(qml.T)(wires=wire)

    # ---------------- mixer topology ----------------
    def _mixer_layers(self, b: int) -> Tuple[List[List[Tuple[int, int]]], str, int]:
        Q = self.n_qubits
        layers: List[List[Tuple[int, int]]] = []
        pattern = b % 3  # 0: ring, 1: butterfly, 2: ladder
        if pattern == 0:
            layer0 = [(i, i + 1) for i in range(0, Q - 1, 2)]
            layer1 = [(i, i + 1) for i in range(1, Q - 1, 2)]
            if Q > 2:
                layer1 = layer1 + [(Q - 1, 0)]
            layers = [layer0, layer1]
        elif pattern == 1:
            layer0 = [(i, Q - 1 - i) for i in range(Q // 2)]
            layer1 = [(i, (i + (Q // 2)) % Q) for i in range(Q // 2)]
            layers = [layer0, layer1]
        else:
            layer0 = [(i, i + 1) for i in range(0, Q - 1, 2)]
            layer1 = [(i, i + 1) for i in range(1, Q - 1, 2)]
            layers = [layer0, layer1]
        gate_type = "CZ" if (b % 2 == 0) else "CNOT"
        return layers, gate_type, pattern

    def _apply_mixer(self, layers: List[List[Tuple[int, int]]], gate_type: str, reverse: bool = False) -> None:
        iterable_layers = reversed(layers) if reverse else layers
        for layer in iterable_layers:
            edges = list(reversed(layer)) if reverse else layer
            for (u, v) in edges:
                if gate_type == "CZ":
                    qml.CZ(wires=[u, v])
                else:
                    qml.CNOT(wires=[u, v])

    # ---------------- theta and deltas ----------------
    def _delta_b(self, b: int) -> int:
        return self._deltas[b % len(self._deltas)]

    def _theta_bq(self, x: np.ndarray, b: int, q: int) -> float:
        s1, s2, _s3, o, op, _opp = self._schedules(b)
        tau2 = self._idx_mod(o + 37 + q * s1)
        if (q % 4) == (b % 4):
            i = self._idx_mod(op + q * s2)
            j = self._idx_mod(i + self._delta_b(b))
            r = (b + q) % 4
            sgns = [(+1.0, +1.0), (+1.0, -1.0), (-1.0, +1.0), (-1.0, -1.0)][r]
            return sgns[0] * float(x[i]) + sgns[1] * float(x[j])
        else:
            return float(x[tau2])

    # ---------------- local zero-sum RZZ (first layer only) ----------------
    def _segments_first_layer(self, pattern: int, first_layer_edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        if not first_layer_edges:
            return []
        edges = list(first_layer_edges)
        segments: List[List[Tuple[int, int]]] = []
        if pattern in (0, 2):
            # ring/ladder: contiguous chunks of 4 edges
            for i in range(0, len(edges), 4):
                segments.append(edges[i : i + 4])
        else:
            # butterfly: group by i parity to form local stripes
            even_grp = [e for e in edges if min(e[0], e[1]) % 2 == 0]
            odd_grp = [e for e in edges if min(e[0], e[1]) % 2 == 1]
            if even_grp:
                segments.append(even_grp)
            if odd_grp:
                segments.append(odd_grp)
        return segments

    def _apply_rzz_first_local(self, x: np.ndarray, b: int, first_layer_edges: List[Tuple[int, int]], pattern: int) -> None:
        if (b % 2) == 0:
            return  # only on odd (CNOT) blocks
        segments = self._segments_first_layer(pattern=pattern, first_layer_edges=first_layer_edges)
        if not segments:
            return
        _s1, s2, _s3, _o, op, _opp = self._schedules(b)
        for seg_id, seg in enumerate(segments):
            # within each segment, form disjoint quadruples; ignore leftovers
            groups = [seg[i : i + 4] for i in range(0, len(seg), 4)]
            for g_idx, group in enumerate(groups):
                if len(group) < 4:
                    break
                base = op + 67 * seg_id  # segment-dependent base offset
                a_idx = self._idx_mod(base + (4 * g_idx + 0) * s2)
                b_idx = self._idx_mod(base + (4 * g_idx + 1) * s2)
                c_idx = self._idx_mod(base + (4 * g_idx + 2) * s2)
                d_idx = self._idx_mod(base + (4 * g_idx + 3) * s2)
                angles = [
                    float(x[a_idx] + x[b_idx]),
                    float(x[c_idx] + x[d_idx]),
                    -float(x[a_idx] + x[d_idx]),
                    -float(x[c_idx] + x[b_idx]),
                ]
                for (edge, theta_e) in zip(group, angles):
                    u, v = edge
                    qml.IsingZZ(theta=self.epsilon_pair * theta_e, wires=[u, v])

    # ---------------- main feature map ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the HyMi-2C-T-RZZ1-ShiftColor feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x).reshape(-1)
        if x.shape[0] < self.n_features:
            x = np.pad(x, (0, self.n_features - x.shape[0]), mode="wrap")

        for b in range(self.n_blocks):
            # Diffusion D_b
            self._hadamard_all()
            self._cz_brick(start_parity=(0 if (b % 2 == 0) else 1), ring_closure=(b % 2 == 1))
            self._hadamard_all()

            # Alternating micro RX pre/post
            self._apply_micro_rx(x=x, b=b, when="pre")

            # Alternating channel order
            pre_channel = 1 if (b % 2 == 0) else 2
            post_channel = 2 if (b % 2 == 0) else 1

            # Pre-channel uploads
            self._apply_channel(x=x, b=b, which=pre_channel)

            # Mixer compute
            layers, gate_type, pattern = self._mixer_layers(b)
            self._apply_mixer(layers=layers, gate_type=gate_type, reverse=False)

            # Two-color frames with block-shifted parity par_b(q)=(q+b) mod 2
            # Choose distinct frame pairs for the two colors deterministically
            idx0 = (2 * b) % len(self._frames_lib)
            idx1 = (2 * b + 1) % len(self._frames_lib)
            L0, R0 = self._frames_lib[idx0]
            L1, R1 = self._frames_lib[idx1]

            for q in range(self.n_qubits):
                color = (q + b) % 2
                L, R = (L0, R0) if color == 0 else (L1, R1)
                # C_L
                self._apply_token(token=L, wire=q, dagger=False)
                # Encoded RZ with theta_{b,q}
                theta_bq = self._theta_bq(x=x, b=b, q=q)
                qml.RZ(phi=np.pi * theta_bq, wires=q)
                # (C_R)^†
                self._apply_token(token=R, wire=q, dagger=True)

            # First-layer-only local zero-sum RZZ on odd blocks
            first_edges = layers[0] if len(layers) > 0 else []
            self._apply_rzz_first_local(x=x, b=b, first_layer_edges=first_edges, pattern=pattern)

            # Mixer uncompute
            self._apply_mixer(layers=layers, gate_type=gate_type, reverse=True)

            # Post-channel uploads
            self._apply_channel(x=x, b=b, which=post_channel)

            # Alternating micro RX post
            self._apply_micro_rx(x=x, b=b, when="post")
