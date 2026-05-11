import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class PaMMAFAltRXSCFeatureMap(BaseFeatureMap):
    """PaM‑MAF‑AltRX‑SC feature map.

    Mixed‑Axis‑Framed Single‑Mixer Blocks with Alternating RX and Stride Cycling.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of PaM blocks (circuit depth). Defaults to 6.

    Notes:
        - Implements the design described in the idea: diffusion scaffold, two linear upload
          channels, alternating RX micro‑uploads, and a single compute–uncompute mixer per block
          with mixed‑axis framing via C_b∈{I,H,S,HS,SH}.
        - Angles are linear functions of inputs; circuit is non‑trainable and qubit‑agnostic.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 6) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)

        # fixed constants (design choices)
        self._pi: float = float(np.pi)
        self._gamma: float = float(np.pi / np.sqrt(3.0))  # RX micro‑upload scale
        self._ry2_scale: float = float(np.pi / np.sqrt(2.0))  # channel‑2 RY scale
        self._rz2_scale: float = float(np.pi / ((1.0 + np.sqrt(5.0)) / 2.0))  # channel‑2 RZ scale

        # stride cycles (coprime set)
        self._s1_cycle: List[int] = [7, 11, 13, 17, 9]
        self._s2_cycle: List[int] = [9, 13, 17, 7, 11]
        self._s3_cycle: List[int] = [11, 17, 7, 9, 13]

    # ========================= helper utilities ========================= #
    def _frame_label(self, b: int) -> str:
        labels = ["I", "H", "S", "HS", "SH"]
        return labels[b % 5]

    def _apply_frame(self, label: str) -> None:
        # Apply single‑qubit frame C_b to all qubits
        for q in range(self.n_qubits):
            if label == "I":
                continue
            elif label == "H":
                qml.Hadamard(wires=q)
            elif label == "S":
                qml.S(wires=q)
            elif label == "HS":
                qml.Hadamard(wires=q)
                qml.S(wires=q)
            elif label == "SH":
                qml.S(wires=q)
                qml.Hadamard(wires=q)

    def _apply_frame_dagger(self, label: str) -> None:
        # Apply adjoint of frame C_b
        for q in range(self.n_qubits):
            if label == "I":
                continue
            elif label == "H":
                qml.Hadamard(wires=q)  # H is self‑adjoint
            elif label == "S":
                qml.PhaseShift(phi=-np.pi / 2.0, wires=q)
            elif label == "HS":
                # (HS)† = S† H
                qml.PhaseShift(phi=-np.pi / 2.0, wires=q)
                qml.Hadamard(wires=q)
            elif label == "SH":
                # (SH)† = H S†
                qml.Hadamard(wires=q)
                qml.PhaseShift(phi=-np.pi / 2.0, wires=q)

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
        # Modular butterfly across ring
        Q = self.n_qubits
        if Q <= 1:
            return []
        edges: List[Tuple[int, int]] = []
        stride = 1
        # cap the number of layers to avoid overdepth for arbitrary Q
        max_layers = int(np.ceil(np.log2(Q))) if Q > 1 else 0
        for _ in range(max_layers):
            for i in range(0, Q, 2 * stride):
                c = i % Q
                t = (i + stride) % Q
                if c != t:  # avoid self‑loop when stride >= Q
                    edges.append((c, t))
            stride *= 2
        return edges

    def _apply_mixer(self, kind: str, adjoint: bool = False) -> None:
        # Mixer uses CNOTs; adjoint is reversal of order (CNOT is self‑adjoint)
        if kind == "ring":
            edges = self._mixer_edges_ring()
        elif kind == "butterfly":
            edges = self._mixer_edges_butterfly()
        else:  # "ladder"
            edges = self._mixer_edges_ladder()
        order = reversed(edges) if adjoint else edges
        for c, t in order:
            qml.CNOT(wires=[c, t])

    def _diffusion_scaffold(self, b: int) -> None:
        # D_b = H^⊗Q -> CZ brickwork (alt even/odd) -> H^⊗Q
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
                # ring closure on odd blocks
                qml.CZ(wires=[Q - 1, 0])
        for q in range(Q):
            qml.Hadamard(wires=q)

    # ========================= indexing schedules ========================= #
    def _schedules(self, b: int, q: int, d: int) -> Tuple[int, int, int, int, int, int, int, int]:
        # compute indices mod d (d = len(x) = 80)
        s1 = self._s1_cycle[b % 5]
        s2 = self._s2_cycle[b % 5]
        s3 = self._s3_cycle[b % 5]
        o = 11 * b
        op = 13 * b
        oo = 17 * b
        sigma = (o + q * s1) % d
        tau = (o + 23 + q * s1) % d
        tau2 = (o + 37 + q * s1) % d
        sigma2 = (op + q * s2) % d
        taup = (op + 41 + q * s2) % d
        sigma3 = (oo + q * s3) % d
        i_idx = sigma2
        delta = (31 + 12 * b) % d
        j_idx = (i_idx + delta) % d
        return sigma, tau, tau2, sigma2, taup, sigma3, i_idx, j_idx

    # ========================= main feature map ========================= #
    def feature_map(self, x: np.ndarray) -> None:
        """Create the PaM‑MAF‑AltRX‑SC feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        d = int(x.shape[0])  # typically 80

        for b in range(self.n_blocks):
            # 1) Diffusion scaffold
            self._diffusion_scaffold(b=b)

            # 2) Channel‑1 (π) upload
            for q in range(Q):
                sigma, tau, _, _, _, _, _, _ = self._schedules(b=b, q=q, d=d)
                qml.RY(phi=self._pi * float(x[sigma]), wires=q)
                qml.RZ(phi=self._pi * float(x[tau]), wires=q)

            # 3) Alternating RX micro‑upload (pre)
            if b % 2 == 1:  # odd b: apply on odd qubits
                for q in range(1, Q, 2):
                    _, _, _, _, _, sigma3, _, _ = self._schedules(b=b, q=q, d=d)
                    qml.RX(phi=self._gamma * float(x[sigma3]), wires=q)

            # 4) Single compute–uncompute parity injection with mixed‑axis framing
            # mixer kind cycling: 0->ring, 1->butterfly, 2->ladder
            mkind = ["ring", "butterfly", "ladder"][b % 3]
            frame = self._frame_label(b=b)

            # compute
            self._apply_mixer(kind=mkind, adjoint=False)
            self._apply_frame(label=frame)

            # central diagonal deposits (RZ on each wire)
            for q in range(Q):
                _, _, tau2, _, _, _, i_idx, j_idx = self._schedules(b=b, q=q, d=d)
                in_pair = (q % 4) == (b % 4)
                if in_pair:
                    r = (b + q) % 4
                    s1 = 1.0 if r in (0, 1) else -1.0
                    s2 = 1.0 if r in (0, 2) else -1.0
                    theta = s1 * float(x[i_idx]) + s2 * float(x[j_idx])
                    qml.RZ(phi=self._pi * theta, wires=q)
                else:
                    qml.RZ(phi=self._pi * float(x[tau2]), wires=q)

            # uncompute
            self._apply_frame_dagger(label=frame)
            self._apply_mixer(kind=mkind, adjoint=True)

            # 5) Channel‑2 (incommensurate) upload
            for q in range(Q):
                _, _, _, sigma2, taup, _, _, _ = self._schedules(b=b, q=q, d=d)
                qml.RY(phi=self._ry2_scale * float(x[sigma2]), wires=q)
                qml.RZ(phi=self._rz2_scale * float(x[taup]), wires=q)

            # 6) Alternating RX micro‑upload (post)
            if b % 2 == 0:  # even b: apply on even qubits
                for q in range(0, Q, 2):
                    _, _, _, _, _, sigma3, _, _ = self._schedules(b=b, q=q, d=d)
                    qml.RX(phi=self._gamma * float(x[sigma3]), wires=q)
