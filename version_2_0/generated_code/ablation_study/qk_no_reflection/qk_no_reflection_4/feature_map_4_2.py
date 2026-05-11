import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class SFPaMSCAltRXFeatureMap(BaseFeatureMap):
    """SF‑PaM‑SC‑AltRX feature map.

    Staggered‑Frame Single‑Mixer with Per‑Qubit Clifford Mask, Stride Cycling, and Latin Pairs.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of blocks (circuit depth). Defaults to 6.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 6) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)

        # fixed constants
        self._pi: float = float(np.pi)
        self._gamma: float = float(np.pi / np.sqrt(3.0))  # RX micro‑upload scale
        self._ry2_scale: float = float(np.pi / np.sqrt(2.0))  # channel‑2 RY scale
        self._rz2_scale: float = float(np.pi / ((1.0 + np.sqrt(5.0)) / 2.0))  # channel‑2 RZ scale

        # stride cycles (coprime with 80)
        self._s1_cycle: List[int] = [7, 11, 13, 17, 9]
        self._s2_cycle: List[int] = [9, 13, 17, 7, 11]
        self._s3_cycle: List[int] = [11, 17, 7, 9, 13]
        self._delta_cycle: List[int] = [31, 43, 53, 59, 61]

    # ========================= helpers: Clifford frames ========================= #
    def _label_from_index(self, idx: int) -> str:
        return ["I", "H", "S", "HS", "SH"][idx % 5]

    def _apply_clifford(self, label: str, wire: int) -> None:
        if label == "I":
            return
        if label == "H":
            qml.Hadamard(wires=wire)
        elif label == "S":
            qml.S(wires=wire)
        elif label == "HS":
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)
        elif label == "SH":
            qml.S(wires=wire)
            qml.Hadamard(wires=wire)

    def _apply_clifford_dagger(self, label: str, wire: int) -> None:
        if label == "I":
            return
        if label == "H":
            qml.Hadamard(wires=wire)  # H is Hermitian
        elif label == "S":
            qml.PhaseShift(phi=-self._pi / 2.0, wires=wire)
        elif label == "HS":
            # (HS)† = S† H
            qml.PhaseShift(phi=-self._pi / 2.0, wires=wire)
            qml.Hadamard(wires=wire)
        elif label == "SH":
            # (SH)† = H S†
            qml.Hadamard(wires=wire)
            qml.PhaseShift(phi=-self._pi / 2.0, wires=wire)

    # ========================= helpers: mixers ========================= #
    def _mixer_edges_ring(self) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        if Q <= 1:
            return []
        return [(i, (i + 1) % Q) for i in range(Q)]

    def _mixer_edges_ladder(self) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        if Q <= 1:
            return []
        edges: List[Tuple[int, int]] = []
        edges += [(i, i + 1) for i in range(0, Q - 1, 2)]
        edges += [(i, i + 1) for i in range(1, Q - 1, 2)]
        return edges

    def _mixer_edges_butterfly(self) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        if Q <= 1:
            return []
        edges: List[Tuple[int, int]] = []
        stride = 1
        max_layers = int(np.ceil(np.log2(Q))) if Q > 1 else 0
        for _ in range(max_layers):
            for i in range(0, Q, 2 * stride):
                c = i % Q
                t = (i + stride) % Q
                if c != t:
                    edges.append((c, t))
            stride *= 2
        return edges

    def _apply_mixer(self, kind: str, adjoint: bool = False) -> None:
        if kind == "ring":
            edges = self._mixer_edges_ring()
        elif kind == "butterfly":
            edges = self._mixer_edges_butterfly()
        else:
            edges = self._mixer_edges_ladder()
        sequence = list(reversed(edges)) if adjoint else edges
        for c, t in sequence:
            qml.CNOT(wires=[c, t])

    # ========================= helpers: diffusion scaffold ========================= #
    def _diffusion_scaffold(self, b: int) -> None:
        Q = self.n_qubits
        for q in range(Q):
            qml.Hadamard(wires=q)
        if Q > 1:
            if b % 2 == 0:
                for i in range(0, Q - 1, 2):
                    qml.CZ(wires=[i, i + 1])
            else:
                for i in range(1, Q - 1, 2):
                    qml.CZ(wires=[i, i + 1])
                qml.CZ(wires=[Q - 1, 0])  # ring closure on odd blocks
        for q in range(Q):
            qml.Hadamard(wires=q)

    # ========================= helpers: schedules ========================= #
    def _schedules(self, b: int, q: int, d: int) -> Tuple[int, int, int, int, int, int, int, int]:
        s1 = self._s1_cycle[b % 5]
        s2 = self._s2_cycle[b % 5]
        s3 = self._s3_cycle[b % 5]
        delta_b = self._delta_cycle[b % 5]
        o = 11 * b
        op = 13 * b
        oo = 17 * b
        oP = (7 + 13 * b) % d
        sigma = (o + q * s1) % d
        tau = (o + 23 + q * s1) % d
        tau2 = (o + 37 + q * s1) % d
        sigma2 = (op + q * s2) % d
        taup = (op + 41 + q * s2) % d
        sigma3 = (oo + q * s3) % d
        i_idx = (oP + q * s2) % d
        j_idx = (i_idx + delta_b) % d
        return sigma, tau, tau2, sigma2, taup, sigma3, i_idx, j_idx

    # ========================= main feature map ========================= #
    def feature_map(self, x: np.ndarray) -> None:
        """Create the SF‑PaM‑SC‑AltRX feature map circuit.

        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        d = int(x.shape[0])

        for b in range(self.n_blocks):
            # 1) Diffusion sandwich
            self._diffusion_scaffold(b=b)

            # 2) Channel‑1 upload (π)
            for q in range(Q):
                sigma, tau, _, _, _, _, _, _ = self._schedules(b=b, q=q, d=d)
                qml.RY(phi=self._pi * float(x[sigma]), wires=q)
                qml.RZ(phi=self._pi * float(x[tau]), wires=q)

            # 3) Alternating RX micro‑upload (pre on odd blocks, odd wires)
            if b % 2 == 1:
                for q in range(1, Q, 2):
                    _, _, _, _, _, sigma3, _, _ = self._schedules(b=b, q=q, d=d)
                    qml.RX(phi=self._gamma * float(x[sigma3]), wires=q)

            # 4) Single compute–uncompute with staggered per‑qubit Clifford mask
            mkind = ["ring", "butterfly", "ladder"][b % 3]
            # compute‑uncompute orientation per formula: U_M† ( ... ) U_M
            self._apply_mixer(kind=mkind, adjoint=True)
            for q in range(Q):
                # per‑qubit Clifford label
                t_idx = (b + 2 * q) % 5
                label = self._label_from_index(t_idx)
                # angles: pair subset vs single
                _, _, tau2, _, _, _, i_idx, j_idx = self._schedules(b=b, q=q, d=d)
                in_pair = (q % 3) == (b % 3)
                if in_pair:
                    r = (2 * b + q) % 4
                    s1 = 1.0 if r in (0, 1) else -1.0
                    s2 = 1.0 if r in (0, 2) else -1.0
                    theta = s1 * float(x[i_idx]) + s2 * float(x[j_idx])
                else:
                    theta = float(x[tau2])
                # masked deposit: C† RZ(π theta) C
                self._apply_clifford_dagger(label=label, wire=q)
                qml.RZ(phi=self._pi * theta, wires=q)
                self._apply_clifford(label=label, wire=q)
            self._apply_mixer(kind=mkind, adjoint=False)

            # 5) Channel‑2 upload (incommensurate)
            for q in range(Q):
                _, _, _, sigma2, taup, _, _, _ = self._schedules(b=b, q=q, d=d)
                qml.RY(phi=self._ry2_scale * float(x[sigma2]), wires=q)
                qml.RZ(phi=self._rz2_scale * float(x[taup]), wires=q)

            # 6) Alternating RX micro‑upload (post on even blocks, even wires)
            if b % 2 == 0:
                for q in range(0, Q, 2):
                    _, _, _, _, _, sigma3, _, _ = self._schedules(b=b, q=q, d=d)
                    qml.RX(phi=self._gamma * float(x[sigma3]), wires=q)
