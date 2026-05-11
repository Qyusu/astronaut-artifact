import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class ACNPaMDFRZZ0FeatureMap(BaseFeatureMap):
    """ACN-PaM-DF-RZZ0 feature map class.

    CNOT Parity Mixer with Asymmetric Frames and Zero-Sum RZZ Edge Micro-Deposits.
    Linear, non-trainable data upload; qubit-agnostic; scalable to any qubit count.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of encoding blocks (depth control). Defaults to 4.
        global_scale (float, optional): global scaling factor for all angles. Defaults to 1.0.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 4, global_scale: float = 1.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)
        self.global_scale: float = float(global_scale)

        # fixed constants (design-specific)
        self._phi: float = (1.0 + np.sqrt(5.0)) / 2.0  # golden ratio
        self._eps_pair: float = np.pi / 64.0           # RZZ micro-deposit strength
        self._s1_cycle: List[int] = [7, 11, 13, 17, 9]
        self._s2_cycle: List[int] = [9, 13, 17, 7, 11]
        self._s3_cycle: List[int] = [11, 17, 7, 9, 13]
        self._delta_cycle: List[int] = [1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39]
        self._frame_pairs: List[Tuple[str, str]] = [
            ("I", "H"),   # (C_L, C_R)
            ("H", "S"),
            ("S", "HS"),
            ("HS", "SH"),
            ("SH", "I"),
        ]

    # ------------------------------- helper utilities -------------------------------
    def _apply_frame(self, name: str, dagger: bool = False) -> None:
        """Apply global single-qubit frame to all wires.
        Frames: I, H, S, HS, SH. If dagger=True apply inverse.
        """
        for w in range(self.n_qubits):
            if not dagger:
                if name == "I":
                    pass
                elif name == "H":
                    qml.H(wires=w)
                elif name == "S":
                    qml.S(wires=w)
                elif name == "HS":
                    qml.H(wires=w)
                    qml.S(wires=w)
                elif name == "SH":
                    qml.S(wires=w)
                    qml.H(wires=w)
            else:
                if name == "I":
                    pass
                elif name == "H":
                    qml.H(wires=w)  # H is Hermitian
                elif name == "S":
                    qml.adjoint(qml.S)(wires=w)
                elif name == "HS":
                    # (HS)^† = S^† H
                    qml.adjoint(qml.S)(wires=w)
                    qml.H(wires=w)
                elif name == "SH":
                    # (SH)^† = H S^†
                    qml.H(wires=w)
                    qml.adjoint(qml.S)(wires=w)

    def _cz_pair(self, a: int, b: int) -> None:
        if self.n_qubits >= 2:
            qml.CZ(wires=[a % self.n_qubits, b % self.n_qubits])

    def _brick_layer(self, start: int, ring_close: bool) -> None:
        """Nearest-neighbor CZ brickwork layer.
        start=0 -> pairs (0,1),(2,3),...
        start=1 -> pairs (1,2),(3,4),... and ring closure (Q-1,0) if ring_close.
        """
        Q = self.n_qubits
        if Q < 2:
            return
        for a in range(start, Q - 1, 2):
            self._cz_pair(a, a + 1)
        if ring_close and (Q % 2 == 0 or start == 1):
            self._cz_pair(Q - 1, 0)

    # ------------------------------ CNOT mixers and edges ------------------------------
    def _edges_ring(self) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        edges: List[Tuple[int, int]] = []
        if Q < 2:
            return edges
        # layer 1: (0->1),(2->3),...
        for a in range(0, Q - 1, 2):
            edges.append((a, a + 1))
        # layer 2: (1->2),(3->4),... plus ring closure (Q-1->0)
        for a in range(1, Q - 1, 2):
            edges.append((a, a + 1))
        edges.append((Q - 1, 0))
        return edges

    def _edges_ladder(self) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        if Q < 2:
            return []
        return [(a, a + 1) for a in range(0, Q - 1)]

    def _layers_butterfly(self) -> List[List[Tuple[int, int]]]:
        Q = self.n_qubits
        layers: List[List[Tuple[int, int]]] = []
        if Q < 2:
            return layers
        d = 1
        while d < Q:
            seen = set()
            layer: List[Tuple[int, int]] = []
            for a in range(Q):
                b = (a + d) % Q
                if a == b:
                    continue
                u, v = a, b
                key = (min(u, v), max(u, v))
                if key in seen:
                    continue
                seen.add(key)
                layer.append((u, v))  # orientation a -> a+d
            layers.append(layer)
            d <<= 1
        return layers

    def _edges_butterfly(self) -> List[Tuple[int, int]]:
        # flatten layers in order of increasing stride
        layers = self._layers_butterfly()
        edges: List[Tuple[int, int]] = []
        for L in layers:
            edges.extend(L)
        return edges

    def _apply_mixer_cnot(self, edges: List[Tuple[int, int]], reverse: bool = False) -> None:
        if reverse:
            iterable = reversed(edges)
        else:
            iterable = edges
        for u, v in iterable:
            qml.CNOT(wires=[u, v])

    def _mixer_edges(self, mix_type: int) -> Tuple[List[Tuple[int, int]], List[List[Tuple[int, int]]]]:
        """Return (edges_sequence, layers) for the selected mixer.
        layers is used for RZZ selection (for butterfly); for ring/ladder it may be [edges].
        """
        if mix_type == 0:
            edges = self._edges_ring()
            return edges, [edges]
        elif mix_type == 1:
            layers = self._layers_butterfly()
            edges = []
            for L in layers:
                edges.extend(L)
            return edges, layers
        else:
            edges = self._edges_ladder()
            return edges, [edges]

    # ------------------------------ index schedules ------------------------------
    def _schedules(self, b: int) -> Tuple[int, int, int, int, int, int, int, int]:
        s1 = self._s1_cycle[b % 5]
        s2 = self._s2_cycle[b % 5]
        s3 = self._s3_cycle[b % 5]
        ob = 11 * b
        op = 13 * b
        opp = 17 * b
        dlt = self._delta_cycle[b % 16]
        # offset for RZZ base indices
        # Uses modulo F (feature count) when applied
        oR = (29 + 13 * b)
        return s1, s2, s3, ob, op, opp, dlt, oR

    # ------------------------------ encoding channels ------------------------------
    def _channel1(self, b: int, x: np.ndarray) -> None:
        Q = self.n_qubits
        F = int(x.shape[0])
        s1, _, _, ob, _, _, _, _ = self._schedules(b)
        for q in range(Q):
            idx_sigma = (ob + q * s1) % F
            idx_tau = (ob + 23 + q * s1) % F
            qml.RY(phi=self.global_scale * np.pi * x[idx_sigma], wires=q)
            qml.RZ(phi=self.global_scale * np.pi * x[idx_tau], wires=q)

    def _channel2(self, b: int, x: np.ndarray) -> None:
        Q = self.n_qubits
        F = int(x.shape[0])
        _, s2, _, _, op, _, _, _ = self._schedules(b)
        for q in range(Q):
            idx_sigma2 = (op + q * s2) % F
            idx_tau_p = (op + 41 + q * s2) % F
            qml.RY(phi=self.global_scale * (np.pi / np.sqrt(2.0)) * x[idx_sigma2], wires=q)
            qml.RZ(phi=self.global_scale * (np.pi / self._phi) * x[idx_tau_p], wires=q)

    def _rx_micro_pre(self, b: int, x: np.ndarray) -> None:
        if b % 2 == 1:
            Q = self.n_qubits
            F = int(x.shape[0])
            _, _, s3, _, _, opp, _, _ = self._schedules(b)
            for q in range(Q):
                if q % 2 == 1:
                    idx = (opp + q * s3) % F
                    qml.RX(phi=self.global_scale * (np.pi / np.sqrt(3.0)) * x[idx], wires=q)

    def _rx_micro_post(self, b: int, x: np.ndarray) -> None:
        if b % 2 == 0:
            Q = self.n_qubits
            F = int(x.shape[0])
            _, _, s3, _, _, opp, _, _ = self._schedules(b)
            for q in range(Q):
                if q % 2 == 0:
                    idx = (opp + q * s3) % F
                    qml.RX(phi=self.global_scale * (np.pi / np.sqrt(3.0)) * x[idx], wires=q)

    def _pair_theta(self, b: int, q: int, x: np.ndarray) -> float:
        F = int(x.shape[0])
        _, s2, _, _, op, _, dlt, _ = self._schedules(b)
        i_idx = (op + q * s2) % F
        j_idx = (i_idx + dlt) % F
        r = (b + q) % 4
        if r == 0:
            s1s, s2s = 1.0, 1.0
        elif r == 1:
            s1s, s2s = 1.0, -1.0
        elif r == 2:
            s1s, s2s = -1.0, 1.0
        else:
            s1s, s2s = -1.0, -1.0
        return s1s * x[i_idx] + s2s * x[j_idx]

    # ------------------------------ RZZ zero-sum deposits ------------------------------
    def _select_edges_for_rzz(self, b: int, mix_type: int, edges: List[Tuple[int, int]], layers: List[List[Tuple[int, int]]]) -> List[Tuple[int, int]]:
        if mix_type == 1:
            # butterfly: take first and last layers
            if len(layers) == 0:
                return []
            first = layers[0]
            last = layers[-1]
            sel = first + last
            # remove duplicates while preserving order
            seen = set()
            out: List[Tuple[int, int]] = []
            for e in sel:
                if e not in seen:
                    seen.add(e)
                    out.append(e)
            return out
        else:
            # ring/ladder: every third edge, phase-shifted by b mod 3
            mod = b % 3
            return [e for i, e in enumerate(edges) if (i % 3) == mod]

    def _rzz_zero_sum_deposits(self, b: int, x: np.ndarray, selected_edges: List[Tuple[int, int]]) -> None:
        F = int(x.shape[0])
        _, s2, _, _, _, _, dlt, oR = self._schedules(b)
        # group edges in quadruples
        g = 0
        idx = 0
        while idx < len(selected_edges):
            group = selected_edges[idx: idx + 4]
            # base indices from difference-family
            a_idx = (oR + g * s2) % F
            b_idx = (a_idx + dlt) % F
            c_idx = (a_idx + 2 * dlt) % F
            d_idx = (a_idx + 3 * dlt) % F
            vals = [
                x[a_idx] + x[b_idx],
                x[c_idx] + x[d_idx],
                -(x[a_idx] + x[d_idx]),
                -(x[c_idx] + x[b_idx]),
            ]
            for k, (u, v) in enumerate(group):
                theta = vals[k]
                qml.IsingZZ(phi=self.global_scale * self._eps_pair * theta, wires=[u, v])
            idx += 4
            g += 1

    # ------------------------------ parity conjugation block ------------------------------
    def _parity_conjugation(self, b: int, x: np.ndarray) -> None:
        Q = self.n_qubits
        if Q < 1:
            return
        F = int(x.shape[0])
        s1, _, _, ob, _, _, _, _ = self._schedules(b)
        mix_type = b % 3
        fL, fR = self._frame_pairs[b % 5]

        # compute mixer edges and apply U_M
        edges, layers = self._mixer_edges(mix_type=mix_type)
        self._apply_mixer_cnot(edges=edges, reverse=False)

        # apply left frame
        self._apply_frame(name=fL, dagger=False)

        # deposit RZ pair and single terms
        for q in range(Q):
            in_pair = (q % 4) == (b % 4)
            if in_pair:
                theta = self._pair_theta(b=b, q=q, x=x)
                qml.RZ(phi=self.global_scale * np.pi * theta, wires=q)
            else:
                idx_tau2 = (ob + 37 + q * s1) % F
                qml.RZ(phi=self.global_scale * np.pi * x[idx_tau2], wires=q)

        # zero-sum RZZ micro-deposits on selected edges
        sel_edges = self._select_edges_for_rzz(b=b, mix_type=mix_type, edges=edges, layers=layers)
        if len(sel_edges) > 0:
            self._rzz_zero_sum_deposits(b=b, x=x, selected_edges=sel_edges)

        # apply right frame dagger
        self._apply_frame(name=fR, dagger=True)

        # uncompute mixer: apply edges in reverse order
        self._apply_mixer_cnot(edges=edges, reverse=True)

    # ------------------------------ diffusion scaffold ------------------------------
    def _diffusion_scaffold(self, b: int) -> None:
        # H^{\otimes Q}
        for q in range(self.n_qubits):
            qml.H(wires=q)
        # CZ brickwork alternating; ring closure on odd b
        start = 0 if (b % 2 == 0) else 1
        ring_close = (b % 2 == 1)
        self._brick_layer(start=start, ring_close=ring_close)
        # H^{\otimes Q}
        for q in range(self.n_qubits):
            qml.H(wires=q)

    # ------------------------------------ API ------------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the ACN-PaM-DF-RZZ0 quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0,1].
        """
        for b in range(self.n_blocks):
            # Diffusion scaffold
            self._diffusion_scaffold(b=b)
            # Channel-1 upload
            self._channel1(b=b, x=x)
            # Alternating RX pre-parity (odd b on odd wires)
            self._rx_micro_pre(b=b, x=x)
            # Parity mixer with compute–deposit–uncompute
            self._parity_conjugation(b=b, x=x)
            # Channel-2 upload (incommensurate)
            self._channel2(b=b, x=x)
            # Alternating RX post-parity (even b on even wires)
            self._rx_micro_post(b=b, x=x)
