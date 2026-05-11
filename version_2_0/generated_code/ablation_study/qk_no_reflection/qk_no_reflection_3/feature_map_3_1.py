import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Sequence, Tuple
from math import ceil, log2


class PLCMHCZFeatureMap(BaseFeatureMap):
    """PLCMH-CZ: Paley–Latin CZ-only Multi-Head Feature Map.

    - Sparse balanced linear uploads with Paley (Walsh-Hadamard) signs
    - Two-axis angles: RZ (Z-axis) then RX (X-axis)
    - Commuting CZ-only entanglers cycling over 3 sparse graphs
    - Multi-head superposition controlled by an ancilla register (power-of-two heads)

    Args:
        n_qubits (int): total number of qubits (data + ancilla)
        n_heads (int, optional): desired number of heads (will be rounded down to a power of two that fits ancilla). Default: 4
        m_active (int, optional): nonzero entries per slot (sparsity level). Default: 6
        gamma (float, optional): Z-axis encoding scale. Default: np.pi
        eta (float, optional): X-axis encoding scale. Default: np.pi/2

    Notes:
        - Uses ancilla_count = ceil(log2(H)) where H is the effective number of heads that fit given n_qubits.
        - Data qubits Q = n_qubits - ancilla_count. For typical evaluation with n_qubits=10 and n_heads=4, Q=8, A=2.
        - L = ceil(80 / (2*Q)) layers, ensuring moderate depth and feature coverage.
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
        # hyperparameters
        self.n_qubits: int = n_qubits
        # encoding strengths
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        # sparsity per slot
        self.m_active: int = int(max(1, m_active))
        # feature-space size (PCA output)
        self._dim: int = 80
        # effective head configuration
        self._setup_heads(int(max(1, n_heads)))
        # logical data qubits count
        self.Q_data: int = max(0, self.n_qubits - self.ancilla_count)
        # fallbacks to keep circuit valid on very small devices
        if self.Q_data <= 0:
            # degenerate case: no data wires; we will only prepare ancilla
            self.Q_data = 0
        # layer count per idea: cover 80 dims roughly once per axis before reuse
        self.L: int = max(1, int(ceil(self._dim / max(1, 2 * self.Q_data))))
        # stride bank: integers coprime to 80 (not divisible by 2 or 5)
        self._stride_bank: List[int] = [
            a
            for a in range(1, self._dim, 2)
            if (a % 5) != 0
        ]

    # -------------------------- helpers --------------------------
    def _setup_heads(self, desired_heads: int) -> None:
        # limit ancilla so that at least 1 data qubit remains (if possible)
        max_ancilla = max(0, self.n_qubits - 1)
        # choose ancilla_count as large as possible but no more than needed
        # to realize a power-of-two heads not exceeding desired_heads
        # and fitting available qubits
        if max_ancilla <= 0:
            self.ancilla_count = 0
            self.H = 1
            return
        # target A from desired_heads
        target_A = int(np.floor(np.log2(max(1, desired_heads))))
        target_A = max(0, min(target_A, max_ancilla))
        H_from_target = 1 << target_A
        if H_from_target < 1:
            H_from_target = 1
        # if we can enlarge heads while still fitting, do so moderately to next power-of-two
        self.ancilla_count = target_A
        self.H = 1 << self.ancilla_count
        if self.H < 1:
            self.H = 1
        # ensure H is at least 1 and fits n_qubits
        if self.ancilla_count > self.n_qubits:
            self.ancilla_count = 0
            self.H = 1

    @staticmethod
    def _parity(x: int) -> int:
        # parity of number of 1-bits
        p = 0
        while x:
            p ^= 1
            x &= x - 1
        return p

    def _walsh_sign(self, row: int, k: int) -> int:
        # Paley (Walsh) sign using sequency order via bitwise dot parity
        # 7 bits are enough for 80
        r = row & ((1 << 7) - 1)
        return 1 if self._parity(r & k) == 0 else -1

    def _get_stride(self, axis_code: int, h: int, q: int, layer: int) -> int:
        # deterministically choose stride from the coprime bank
        idx = (7 * (h + 1) + 5 * (q + 3) + 11 * (layer + 2) + 13 * axis_code) % len(
            self._stride_bank
        )
        return self._stride_bank[idx]

    def _get_base(self, axis_code: int, h: int, q: int, layer: int) -> int:
        # deterministic Latin-style base; ensures coverage diversity across slots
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
        # Paley signs from a row index depending on slot
        row = (17 * (h + 1) + 19 * (q + 1) + 23 * (layer + 1) + 3 * axis_code) & (
            (1 << 7) - 1
        )
        signs = [self._walsh_sign(row=row, k=k) for k in idxs]
        return idxs, signs

    @staticmethod
    def _bits_of_int(x: int, width: int) -> List[bool]:
        return [bool((x >> i) & 1) for i in range(width)]

    def _permute_logical(self, layer: int, q: int, Q: int) -> int:
        # simple cyclic shift as logical reindexing (no physical Permute op)
        return (q + layer) % Q

    def _edges_for_layer(self, layer: int, Q: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if Q <= 1:
            return edges
        pat = layer % 3
        if pat == 0:
            # ring nearest neighbors
            for i in range(Q):
                j = (i + 1) % Q
                if i < j:
                    edges.append((i, j))
        elif pat == 1:
            # distance-2 ring
            for i in range(Q):
                j = (i + 2) % Q
                if i < j and i != j:
                    edges.append((i, j))
        else:
            # sparse expander-like: distance-3 and wrap-mid
            k1 = 3 % Q
            k2 = (Q // 2) % Q if Q > 2 else 1
            seen = set()
            for i in range(Q):
                for k in (k1, k2):
                    j = (i + k) % Q
                    a, b = (i, j) if i < j else (j, i)
                    if a != b and (a, b) not in seen:
                        seen.add((a, b))
                        edges.append((a, b))
        return edges

    # ------------------------ main circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create PLCMH-CZ feature map circuit for a single sample x in R^80.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0,1].
        """
        # guard shape; tolerate extra dims by slicing
        x = np.asarray(x).ravel()
        if x.shape[0] < self._dim:
            # zero-pad if needed
            xp = np.zeros(self._dim, dtype=float)
            xp[: x.shape[0]] = x
            x = xp
        elif x.shape[0] > self._dim:
            x = x[: self._dim]

        Q = self.Q_data
        A = self.ancilla_count
        H = self.H

        data_wires = list(range(Q)) if Q > 0 else []
        anc_wires = list(range(Q, Q + A)) if A > 0 else []

        # prepare ancilla superposition over H=2^A heads with fixed phases
        if A > 0:
            for w in anc_wires:
                qml.Hadamard(wires=w)
            # simple fixed per-qubit phases to differentiate heads (x-independent)
            for idx, w in enumerate(anc_wires):
                phase = 2.0 * np.pi / max(2, H) * (idx + 1)
                qml.RZ(phi=phase, wires=w)

        # if no data wires, return after ancilla prep
        if Q == 0:
            return

        # compute entangler edge sets per layer on logical indices
        edge_sets = [self._edges_for_layer(layer=l, Q=Q) for l in range(self.L)]

        # for each head, apply head-specific uploads controlled by ancilla bits
        if H <= 1:
            # single head, no control needed
            for l in range(self.L):
                # logical reindexing by cyclic shift
                phys_wires = [data_wires[self._permute_logical(layer=l, q=q, Q=Q)] for q in range(Q)]
                # per-qubit uploads: RZ then RX
                for q_log, w in enumerate(phys_wires):
                    # Z-axis slot
                    idxs, signs = self._slot_indices_and_signs(
                        axis_code=0, h=0, q=q_log, layer=l, m=self.m_active
                    )
                    theta = self.gamma * float(np.dot(np.array(signs, dtype=float), x[idxs])) / float(
                        self.m_active
                    )
                    qml.RZ(phi=theta, wires=w)
                    # X-axis slot
                    idxs, signs = self._slot_indices_and_signs(
                        axis_code=1, h=0, q=q_log, layer=l, m=self.m_active
                    )
                    phi = self.eta * float(np.dot(np.array(signs, dtype=float), x[idxs])) / float(
                        self.m_active
                    )
                    qml.RX(phi=phi, wires=w)
                # commuting CZ entanglers for this layer (uncontrolled, common across heads)
                for (i, j) in edge_sets[l]:
                    qml.CZ(wires=[phys_wires[i], phys_wires[j]])
        else:
            # multi-head: control uploads on ancilla equals head bitstring
            for h in range(H):
                ctrl_vals = self._bits_of_int(h, A)
                for l in range(self.L):
                    phys_wires = [
                        data_wires[self._permute_logical(layer=l, q=q, Q=Q)] for q in range(Q)
                    ]
                    for q_log, w in enumerate(phys_wires):
                        # Z-axis controlled upload
                        idxs, signs = self._slot_indices_and_signs(
                            axis_code=0, h=h, q=q_log, layer=l, m=self.m_active
                        )
                        theta = self.gamma * float(
                            np.dot(np.array(signs, dtype=float), x[idxs])
                        ) / float(self.m_active)
                        cRZ = qml.ctrl(qml.RZ, control=anc_wires, control_values=ctrl_vals)
                        cRZ(phi=theta, wires=w)
                        # X-axis controlled upload
                        idxs, signs = self._slot_indices_and_signs(
                            axis_code=1, h=h, q=q_log, layer=l, m=self.m_active
                        )
                        phi = self.eta * float(
                            np.dot(np.array(signs, dtype=float), x[idxs])
                        ) / float(self.m_active)
                        cRX = qml.ctrl(qml.RX, control=anc_wires, control_values=ctrl_vals)
                        cRX(phi=phi, wires=w)
                # entanglers are applied unconditionally between head blocks to remain common
            for l in range(self.L):
                phys_wires = [data_wires[self._permute_logical(layer=l, q=q, Q=Q)] for q in range(Q)]
                for (i, j) in edge_sets[l]:
                    qml.CZ(wires=[phys_wires[i], phys_wires[j]])
