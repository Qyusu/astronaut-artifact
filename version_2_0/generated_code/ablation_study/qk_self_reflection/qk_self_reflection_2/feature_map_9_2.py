import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional
import math


class CHMXrotAltEncZZFeatureMap(BaseFeatureMap):
    """CHM-Xrot-AltEncZZ feature map.

    Head-conditioned two-sided encoders with alternating placement of a degree-1
    IsingZZ layer, plus a head-conditioned mixer assembled via selector controls.

    - All angles are linear functionals of x using deterministic row banks.
    - Works for any number of qubits. For total n_qubits, uses:
        W (work): Q = n_qubits - 2*m_heads
        A (head): m_heads
        B (selector): m_heads
    - No trainable parameters; suitable for kernel construction.

    Args:
        n_qubits (int): total number of device wires.
        depth (int, optional): encoder depth (number of RX/RZ/RY blocks). Defaults to 4.
        m_heads (Optional[int], optional): number of head/selector qubits. If None, chosen heuristically.
        beta0 (float, optional): base in-encoder ZZ strength. Defaults to np.pi/40.
        delta_x (float, optional): X-tap strength in mixer. Defaults to np.pi/72.
        delta_aa (float, optional): ancilla ring ZZ in mixer. Defaults to np.pi/18.
    """

    # Fixed helper constants
    _ROW_SPARSITY: int = 8  # nonzeros per bank row, L1 normalized
    _MIN_BANK_SIZE: int = 160
    _CYCLE: Tuple[float, float, float, float] = (
        1.0,
        math.sqrt(2) / 2.0,
        math.sqrt(3) / 2.0,
        math.sqrt(5) / 3.0,
    )
    _COIN_Z_SCALE: float = math.pi / 20.0  # ancilla coin RZ in mixer
    _AW_ZZ_SCALE: float = math.pi / 28.0   # ancilla-work ZZ in mixer

    _BANK_SALTS: dict = {
        "t": 11,   # RX bank
        "s": 13,   # RZ bank
        "u": 17,   # RY bank
        "r": 19,   # in-encoder ZZ bank
        "pZ": 23,  # mixer ancilla-work ZZ bank
        "pX": 29,  # mixer X-tap ZZ bank
        "w": 31,   # mixer coin bank
        "v": 37,   # mixer ancilla ring bank
    }

    def __init__(
        self,
        n_qubits: int,
        depth: int = 4,
        m_heads: Optional[int] = None,
        beta0: float = float(np.pi / 40.0),
        delta_x: float = float(np.pi / 72.0),
        delta_aa: float = float(np.pi / 18.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.depth: int = int(depth)
        self.beta0: float = float(beta0)
        self.delta_x: float = float(delta_x)
        self.delta_aa: float = float(delta_aa)

        # choose number of heads m
        if m_heads is None:
            m_guess = 2 if n_qubits >= 8 else 1
        else:
            m_guess = int(m_heads)
        # keep at least one work qubit when possible
        m = min(m_guess, max(1, (n_qubits - 2) // 2)) if n_qubits >= 4 else 1
        if 2 * m >= n_qubits:
            m = max(1, (n_qubits - 1) // 2)
        self.m_heads: int = max(1, m)
        self.Q: int = max(1, n_qubits - 2 * self.m_heads)

        # deterministic row bank independent of Q
        self._R_total: int = max(self._MIN_BANK_SIZE, 8 * self.depth * max(self.Q, 1))
        self._rows: List[np.ndarray] = self._generate_base_rows(self._R_total)

        # head masks and shifts (Walsh mask via Gray indexing; coprime cyclic shifts)
        num_heads = 2 ** self.m_heads
        self._head_masks: List[np.ndarray] = [self._walsh_gray_mask(k) for k in range(num_heads)]
        self._head_shifts: List[int] = [((2 * k + 1) * 7) % 80 for k in range(num_heads)]

    # -------------------- bank generation and transforms --------------------
    def _generate_base_rows(self, R: int) -> List[np.ndarray]:
        rows: List[np.ndarray] = []
        for r in range(R):
            v = np.zeros(80, dtype=float)
            nnz = self._ROW_SPARSITY
            start = (23 * r + 17) % 80
            step = (7 * (r + 1)) % 80
            if math.gcd(step, 80) != 1:
                step = (step + 2) % 80
                if step == 0:
                    step = 1
                if math.gcd(step, 80) != 1:
                    step = 3
            for t in range(nnz):
                idx = (start + t * step) % 80
                sgn = 1.0 if ((t + (r & 1)) % 2 == 0) else -1.0
                v[idx] = sgn / float(nnz)  # L1=1
            rows.append(v)
        return rows

    def _walsh_gray_mask(self, k: int) -> np.ndarray:
        g = k ^ (k >> 1)
        mask = np.empty(80, dtype=float)
        for j in range(80):
            parity = bin(g & j).count("1") & 1
            mask[j] = -1.0 if parity == 1 else 1.0
        return mask

    def _apply_head_hos(self, base_row: np.ndarray, head: int) -> np.ndarray:
        shift = self._head_shifts[head]
        row = np.roll(base_row, shift) if shift != 0 else base_row
        return row * self._head_masks[head]

    def _assign_index(self, bank_key: str, q: int, layer: int, head: int, extra: int = 0) -> int:
        salt = self._BANK_SALTS[bank_key]
        idx = (salt * 97 + q * 193 + layer * 313 + head * 457 + extra * 739) % self._R_total
        return idx

    def _row_dot(self, bank_key: str, q: int, layer: int, head: int, x: np.ndarray, extra: int = 0) -> float:
        i = self._assign_index(bank_key=bank_key, q=q, layer=layer, head=head, extra=extra)
        row = self._apply_head_hos(self._rows[i], head=head)
        return float(np.dot(row, x))

    # -------------------- scales and encoder/mixer wiring --------------------
    def _layer_scales(self, l: int) -> Tuple[float, float, float, float]:
        c = self._CYCLE
        aX = (math.pi / 2.0) * c[(l) % 4]
        aZ = math.pi * c[(l + 1) % 4]
        aY = (math.pi / math.sqrt(2.0)) * c[(l + 2) % 4]
        b = self.beta0 * c[(l + 3) % 4]
        return aX, aZ, aY, b

    def _matching_edges(self, Q: int, l: int, head: int) -> List[Tuple[int, int]]:
        if Q <= 1:
            return []
        # degree-1 matching with alternating offset; use nearest-neighbour pairs
        start = (l + head) % 2
        edges: List[Tuple[int, int]] = []
        for i in range(start, Q - 1, 2):
            edges.append((i, (i + 1) % Q))
        # if Q even, above covers all; if odd, one qubit left unmatched -> degree<=1 preserved
        return edges

    def _entangler_schedule(self, work_wires: List[int], l: int) -> None:
        Q = len(work_wires)
        if Q <= 1:
            return
        # CZ ring (i, i+1)
        for i in range(Q):
            qml.CZ(wires=[work_wires[i], work_wires[(i + 1) % Q]])
        # distance-2 with permutation P1: shift by s1
        if Q > 3:
            s1 = (l + 1) % Q
            for i in range(Q):
                a = (i + s1) % Q
                b = (i + 2 + s1) % Q
                if a < b:
                    qml.CZ(wires=[work_wires[a], work_wires[b]])
        # sparse expander edges via permutation P2: connect i to i+3
        if Q > 4:
            s2 = (2 * l + 1) % Q
            for i in range(Q):
                a = (i + s2) % Q
                b = (i + 3 + s2) % Q
                if a < b:
                    qml.CZ(wires=[work_wires[a], work_wires[b]])

    def _mixer_aw_targets(self, Q: int, anc_idx: int) -> List[int]:
        if Q == 1:
            return [0]
        q1 = (anc_idx) % Q
        q2 = (q1 + (Q // 2 if Q > 2 else 1)) % Q
        if q2 == q1 and Q > 1:
            q2 = (q1 + 1) % Q
        return list(dict.fromkeys([q1, q2]))

    def _x_tap_segment(self, Q: int, head: int) -> List[int]:
        if Q == 0:
            return []
        seg = min(4, max(2, Q))
        num_segs = (Q + seg - 1) // seg
        sidx = head % num_segs
        start = sidx * seg
        end = min(start + seg, Q)
        return list(range(start, end))

    # ------------------------------- main map -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != 80:
            raise ValueError("Input x must have shape (80,)")

        Q = self.Q
        m = self.m_heads
        work_wires = list(range(0, Q))
        A_wires = list(range(Q, Q + m))
        B_wires = list(range(Q + m, Q + 2 * m))

        # Prepare A in |+>^m
        for a in A_wires:
            qml.Hadamard(wires=a)

        num_heads = 2 ** m

        # First controlled encoders: sum_k |k><k|_A ⊗ U_k(x)
        for l in range(self.depth):
            aX, aZ, aY, bZZ = self._layer_scales(l)
            for k in range(num_heads):
                ctrl_vals = tuple(((k >> i) & 1) for i in range(m))
                # RX layer
                for q in range(Q):
                    thetaX = aX * self._row_dot("t", q=q, layer=l, head=k, x=x)
                    qml.ctrl(qml.RX, control=A_wires, control_values=ctrl_vals)(
                        phi=thetaX, wires=work_wires[q]
                    )
                # alternating placement of degree-1 RZZ and RZ
                if (l % 2) == 0:
                    # RZZ matching first
                    edges = self._matching_edges(Q=Q, l=l, head=k)
                    for e_idx, (p, q) in enumerate(edges):
                        zeta = bZZ * self._row_dot("r", q=min(p, q), layer=l, head=k, x=x, extra=e_idx)
                        qml.ctrl(qml.IsingZZ, control=A_wires, control_values=ctrl_vals)(
                            phi=zeta, wires=[work_wires[p], work_wires[q]]
                        )
                    # RZ after
                    for q in range(Q):
                        thetaZ = aZ * self._row_dot("s", q=q, layer=l, head=k, x=x)
                        qml.ctrl(qml.RZ, control=A_wires, control_values=ctrl_vals)(
                            phi=thetaZ, wires=work_wires[q]
                        )
                else:
                    # RZ first
                    for q in range(Q):
                        thetaZ = aZ * self._row_dot("s", q=q, layer=l, head=k, x=x)
                        qml.ctrl(qml.RZ, control=A_wires, control_values=ctrl_vals)(
                            phi=thetaZ, wires=work_wires[q]
                        )
                    # RZZ matching after
                    edges = self._matching_edges(Q=Q, l=l, head=k)
                    for e_idx, (p, q) in enumerate(edges):
                        zeta = bZZ * self._row_dot("r", q=min(p, q), layer=l, head=k, x=x, extra=e_idx)
                        qml.ctrl(qml.IsingZZ, control=A_wires, control_values=ctrl_vals)(
                            phi=zeta, wires=[work_wires[p], work_wires[q]]
                        )
                # RY layer
                for q in range(Q):
                    thetaY = aY * self._row_dot("u", q=q, layer=l, head=k, x=x)
                    qml.ctrl(qml.RY, control=A_wires, control_values=ctrl_vals)(
                        phi=thetaY, wires=work_wires[q]
                    )
            # head-independent entangler schedule
            self._entangler_schedule(work_wires=work_wires, l=l)

        # Copy A -> B selector
        for i in range(m):
            qml.CNOT(wires=[A_wires[i], B_wires[i]])

        # Controlled mixer per head using selector B as control
        for k in range(num_heads):
            b_ctrl = tuple(((k >> i) & 1) for i in range(m))

            # Z split-step: H on A, ancilla-work ZZ, coins, then H on A
            for a in A_wires:
                qml.ctrl(qml.Hadamard, control=B_wires, control_values=b_ctrl)(wires=a)
            # ancilla-work ZZ edges (sparse)
            for ai, a in enumerate(A_wires):
                targets = self._mixer_aw_targets(Q, ai)
                for t_idx, q in enumerate(targets):
                    phi_aw = self._AW_ZZ_SCALE * self._row_dot("pZ", q=q, layer=ai, head=k, x=x, extra=t_idx)
                    qml.ctrl(qml.IsingZZ, control=B_wires, control_values=b_ctrl)(
                        phi=phi_aw, wires=[a, work_wires[q]]
                    )
            # ancilla Z coins
            for ai, a in enumerate(A_wires):
                coin = self._COIN_Z_SCALE * self._row_dot("w", q=ai, layer=0, head=k, x=x)
                qml.ctrl(qml.RZ, control=B_wires, control_values=b_ctrl)(phi=coin, wires=a)
            for a in A_wires:
                qml.ctrl(qml.Hadamard, control=B_wires, control_values=b_ctrl)(wires=a)

            # X-basis tap: select a segment of work qubits for this head
            subset = self._x_tap_segment(Q, head=k)
            a0 = A_wires[(k + 1) % m]
            for q in subset:
                qml.ctrl(qml.Hadamard, control=B_wires, control_values=b_ctrl)(wires=work_wires[q])
                phi_x = self.delta_x * self._row_dot("pX", q=q, layer=0, head=k, x=x)
                qml.ctrl(qml.IsingZZ, control=B_wires, control_values=b_ctrl)(
                    phi=phi_x, wires=[a0, work_wires[q]]
                )
                qml.ctrl(qml.Hadamard, control=B_wires, control_values=b_ctrl)(wires=work_wires[q])

            # ancilla-ancilla ZZ ring
            if m >= 2:
                for i in range(m):
                    a = A_wires[i]
                    b = A_wires[(i + 1) % m]
                    phi_aa = self.delta_aa * self._row_dot("v", q=i, layer=0, head=k, x=x)
                    qml.ctrl(qml.IsingZZ, control=B_wires, control_values=b_ctrl)(
                        phi=phi_aa, wires=[a, b]
                    )

        # Uncompute selector B
        for i in range(m):
            qml.CNOT(wires=[A_wires[i], B_wires[i]])

        # Second controlled encoders (symmetric)
        for l in range(self.depth):
            aX, aZ, aY, bZZ = self._layer_scales(l)
            for k in range(num_heads):
                ctrl_vals = tuple(((k >> i) & 1) for i in range(m))
                # RX
                for q in range(Q):
                    thetaX = aX * self._row_dot("t", q=q, layer=l, head=k, x=x, extra=1)
                    qml.ctrl(qml.RX, control=A_wires, control_values=ctrl_vals)(
                        phi=thetaX, wires=work_wires[q]
                    )
                # alternating RZZ placement mirrored
                if (l % 2) == 0:
                    edges = self._matching_edges(Q=Q, l=l, head=k)
                    for e_idx, (p, q) in enumerate(edges):
                        zeta = bZZ * self._row_dot("r", q=min(p, q), layer=l, head=k, x=x, extra=e_idx + 100)
                        qml.ctrl(qml.IsingZZ, control=A_wires, control_values=ctrl_vals)(
                            phi=zeta, wires=[work_wires[p], work_wires[q]]
                        )
                    for q in range(Q):
                        thetaZ = aZ * self._row_dot("s", q=q, layer=l, head=k, x=x, extra=1)
                        qml.ctrl(qml.RZ, control=A_wires, control_values=ctrl_vals)(
                            phi=thetaZ, wires=work_wires[q]
                        )
                else:
                    for q in range(Q):
                        thetaZ = aZ * self._row_dot("s", q=q, layer=l, head=k, x=x, extra=1)
                        qml.ctrl(qml.RZ, control=A_wires, control_values=ctrl_vals)(
                            phi=thetaZ, wires=work_wires[q]
                        )
                    edges = self._matching_edges(Q=Q, l=l, head=k)
                    for e_idx, (p, q) in enumerate(edges):
                        zeta = bZZ * self._row_dot("r", q=min(p, q), layer=l, head=k, x=x, extra=e_idx + 100)
                        qml.ctrl(qml.IsingZZ, control=A_wires, control_values=ctrl_vals)(
                            phi=zeta, wires=[work_wires[p], work_wires[q]]
                        )
                # RY
                for q in range(Q):
                    thetaY = aY * self._row_dot("u", q=q, layer=l, head=k, x=x, extra=1)
                    qml.ctrl(qml.RY, control=A_wires, control_values=ctrl_vals)(
                        phi=thetaY, wires=work_wires[q]
                    )
            self._entangler_schedule(work_wires=work_wires, l=l)
