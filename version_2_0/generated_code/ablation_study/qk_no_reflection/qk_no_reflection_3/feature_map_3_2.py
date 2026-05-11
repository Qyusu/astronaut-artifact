import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple
from math import ceil


class EchoCZPLHFeatureMap(BaseFeatureMap):
    """Echo‑CZ‑PLH: Data‑Echoed CZ with Paley–Latin Multi‑Head feature map.

    - Two‑axis linear uploads (RZ, RX) with Paley–Latin sparse projections
    - Echo layout: [RZ(theta/2) RX(phi/2)] -> CZ layer -> [RX(phi/2) RZ(theta/2)]
    - Commuting CZ schedule with checkerboard ring and distance‑2 variants
    - Multi‑head via ancilla superposition; per‑head uploads are ancilla‑controlled

    Args:
        n_qubits (int): total qubits (data + ancilla)
        n_heads (int, optional): requested number of heads (will be rounded to a power of two
            that fits available ancillas). Default: 4
        m_active (int, optional): nonzero features per slot. Default: 6
        gamma (float, optional): Z‑axis scale. Default: np.pi
        eta (float, optional): X‑axis scale. Default: np.pi/2
    """

    def __init__(
        self,
        n_qubits: int,
        n_heads: int = 4,
        m_active: int = 6,
        gamma: float = float(np.pi),
        eta: float = float(np.pi / 2.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.m_active: int = int(max(1, m_active))
        self._dim: int = 80

        # stride bank: numbers coprime with 80 (odd and not multiples of 5)
        self._stride_bank: List[int] = [a for a in range(1, self._dim, 2) if (a % 5) != 0]

        # setup heads/ancillas
        self._configure_heads(int(max(1, n_heads)))
        self.Q_data: int = max(0, self.n_qubits - self.ancilla_count)

        # layer count ensuring both axes touch features before reuse
        self.L: int = max(1, int(ceil(self._dim / max(1, 2 * self.Q_data))))

    # -------------------------- configuration --------------------------
    def _configure_heads(self, desired_heads: int) -> None:
        # ensure at least one data qubit remains if possible
        max_ancilla = max(0, self.n_qubits - 1)
        if max_ancilla <= 0:
            self.ancilla_count = 0
            self.H = 1
            return
        target_a = int(np.floor(np.log2(max(1, desired_heads))))
        target_a = max(0, min(target_a, max_ancilla))
        self.ancilla_count = target_a
        self.H = 1 << self.ancilla_count
        if self.H < 1:
            self.H = 1

    # -------------------------- utilities --------------------------
    @staticmethod
    def _parity_uint(x: int) -> int:
        p = 0
        while x:
            p ^= 1
            x &= x - 1
        return p

    def _walsh_sign(self, row: int, k: int) -> int:
        # Paley/Walsh sign via bitwise inner product parity
        return 1 if self._parity_uint(row & k) == 0 else -1

    def _get_stride(self, axis_code: int, h: int, q: int, layer: int) -> int:
        # deterministic selection from stride bank
        idx = (7 * (h + 1) + 5 * (q + 3) + 11 * (layer + 2) + 13 * axis_code) % len(
            self._stride_bank
        )
        return self._stride_bank[idx]

    def _get_base(self, axis_code: int, h: int, q: int, layer: int) -> int:
        return (
            (37 * axis_code)
            + (29 * (h + 1))
            + (17 * (q + 1))
            + (13 * (layer + 1) * max(1, self.Q_data))
        ) % self._dim

    def _slot_indices_and_signs(
        self, axis_code: int, h: int, q: int, layer: int, m: int
    ) -> Tuple[List[int], List[int]]:
        stride = self._get_stride(axis_code=axis_code, h=h, q=q, layer=layer)
        base = self._get_base(axis_code=axis_code, h=h, q=q, layer=layer)
        idxs = [int((base + r * stride) % self._dim) for r in range(m)]
        row = (17 * (h + 1) + 19 * (q + 1) + 23 * (layer + 1) + 3 * axis_code) & ((1 << 7) - 1)
        signs = [self._walsh_sign(row=row, k=k) for k in idxs]
        return idxs, signs

    @staticmethod
    def _bits_of_int(x: int, width: int) -> List[bool]:
        return [bool((x >> i) & 1) for i in range(width)]

    @staticmethod
    def _permute_logical(layer: int, q: int, Q: int) -> int:
        # simple cyclic reindexing
        return (q + layer) % Q

    def _edges_for_layer(self, layer: int, Q: int) -> List[Tuple[int, int]]:
        # checkerboard ring halves and distance‑2 halves, disjoint within a layer
        edges: List[Tuple[int, int]] = []
        if Q <= 1:
            return edges
        mode = layer % 4
        if mode == 0:
            # NN: (0,1), (2,3), ...
            for i in range(0, Q - 1, 2):
                edges.append((i, i + 1))
        elif mode == 1:
            # NN shifted: (1,2), (3,4), ...
            for i in range(1, Q - 1, 2):
                edges.append((i, i + 1))
        elif mode == 2:
            # distance‑2, even starts every 4: (0,2), (4,6), ... with wrap on j
            for i in range(0, Q, 4):
                j = (i + 2) % Q
                if i != j:
                    edges.append((min(i, j), max(i, j)))
        else:
            # distance‑2, odd starts every 4: (1,3), (5,7), ...
            for i in range(1, Q, 4):
                j = (i + 2) % Q
                if i != j:
                    edges.append((min(i, j), max(i, j)))
        # deduplicate if any
        edges = list(dict.fromkeys(edges))
        return edges

    # --------------------------- main circuit ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Build the Echo‑CZ‑PLH feature map circuit.

        Args:
            x (np.ndarray): input data of shape (80,), normalized to [0,1].
        """
        x = np.asarray(x).ravel()
        if x.shape[0] < self._dim:
            tmp = np.zeros(self._dim, dtype=float)
            tmp[: x.shape[0]] = x
            x = tmp
        elif x.shape[0] > self._dim:
            x = x[: self._dim]

        Q = self.Q_data
        A = self.ancilla_count
        H = self.H

        data_wires = list(range(Q)) if Q > 0 else []
        anc_wires = list(range(Q, Q + A)) if A > 0 else []

        # ancilla superposition over H heads with fixed x‑independent phases
        if A > 0:
            for w in anc_wires:
                qml.Hadamard(wires=w)
            for idx, w in enumerate(anc_wires):
                phase = 2.0 * np.pi * (idx + 1) / max(2, H)
                qml.RZ(phi=phase, wires=w)

        if Q == 0:
            return

        # precompute entangler edges per layer on logical indices
        edge_sets = [self._edges_for_layer(layer=l, Q=Q) for l in range(self.L)]

        # Helper to apply echoed uploads for a given head and layer
        def apply_echo_block(h: int, l: int) -> None:
            phys = [data_wires[self._permute_logical(layer=l, q=q, Q=Q)] for q in range(Q)]
            # precompute half‑angles per qubit
            thetas: List[float] = []
            phis: List[float] = []
            for q_log in range(Q):
                idxs_z, signs_z = self._slot_indices_and_signs(
                    axis_code=0, h=h, q=q_log, layer=l, m=self.m_active
                )
                theta = self.gamma * float(np.dot(np.array(signs_z, dtype=float), x[idxs_z])) / float(
                    self.m_active
                )
                idxs_x, signs_x = self._slot_indices_and_signs(
                    axis_code=1, h=h, q=q_log, layer=l, m=self.m_active
                )
                phi = self.eta * float(np.dot(np.array(signs_x, dtype=float), x[idxs_x])) / float(
                    self.m_active
                )
                thetas.append(0.5 * theta)
                phis.append(0.5 * phi)

            if H <= 1:
                # no control
                for q_log, w in enumerate(phys):
                    qml.RZ(phi=thetas[q_log], wires=w)
                    qml.RX(phi=phis[q_log], wires=w)
            else:
                ctrl_vals = self._bits_of_int(h, A)
                cRZ = qml.ctrl(qml.RZ, control=anc_wires, control_values=ctrl_vals)
                cRX = qml.ctrl(qml.RX, control=anc_wires, control_values=ctrl_vals)
                for q_log, w in enumerate(phys):
                    cRZ(phi=thetas[q_log], wires=w)
                    cRX(phi=phis[q_log], wires=w)

            # entangler (uncontrolled, common across heads)
            for (i, j) in edge_sets[l]:
                qml.CZ(wires=[phys[i], phys[j]])

            # echo second half
            if H <= 1:
                for q_log, w in enumerate(phys):
                    qml.RX(phi=phis[q_log], wires=w)
                    qml.RZ(phi=thetas[q_log], wires=w)
            else:
                ctrl_vals = self._bits_of_int(h, A)
                cRZ = qml.ctrl(qml.RZ, control=anc_wires, control_values=ctrl_vals)
                cRX = qml.ctrl(qml.RX, control=anc_wires, control_values=ctrl_vals)
                for q_log, w in enumerate(phys):
                    cRX(phi=phis[q_log], wires=w)
                    cRZ(phi=thetas[q_log], wires=w)

        # apply layers
        for l in range(self.L):
            if H <= 1:
                apply_echo_block(h=0, l=l)
            else:
                # heads share the same entangler in the middle of each block due to structure inside apply_echo_block
                for h in range(H):
                    apply_echo_block(h=h, l=l)
