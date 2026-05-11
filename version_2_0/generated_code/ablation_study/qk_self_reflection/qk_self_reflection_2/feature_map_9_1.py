import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional
import math


class CHMXrotEncZZHOSFeatureMap(BaseFeatureMap):
    """CHM-Xrot-EncZZ-HOS feature map.

    Implements a data-linear, non-trainable quantum feature map with:
    - Head-conditioned encoders U_k(x) with RX-RZ-(sparse IsingZZ)-RY pattern
    - Deterministic entanglers (CZ rings)
    - Head-conditioned mixer with Z-coins, ancilla-work ZZ, mild X-tap, ancilla ring
    - Deterministic LCG banks and Walsh head-orthogonal signs (HOS)

    Design is independent of number of qubits. For n_qubits total, it uses:
    - Work register W of size Q = n_qubits - 2*m_heads
    - Head ancillas A of size m_heads
    - Selector ancillas B of size m_heads

    All rotation angles are linear inner products with deterministic sparse ±1/0 rows.

    Args:
        n_qubits (int): total number of qubits available
        depth (int, optional): encoder depth (number of RX-RZ-IZZ-RY blocks). Defaults to 3.
        m_heads (Optional[int], optional): number of head (and selector) qubits per register. If None,
            a heuristic based on n_qubits is used (2 for >=8 qubits else 1). Defaults to None.
        beta0 (float, optional): base strength for in-encoder ZZ angles. Defaults to np.pi/32.
        delta_x (float, optional): X-tap strength used in mixer (H-IZZ-H). Defaults to np.pi/70.
        delta_aa (float, optional): ancilla-ancilla ring ZZ strength in mixer. Defaults to np.pi/16.
    """

    # Non-essential helper constants (fixed):
    _ROW_SPARSITY: int = 8  # nonzero entries per bank row
    _MIN_BANK_SIZE: int = 160
    _CYCLE: Tuple[float, float, float, float] = (
        1.0,
        math.sqrt(2) / 2.0,
        math.sqrt(3) / 2.0,
        math.sqrt(5) / 3.0,
    )
    # Mixer fixed strengths (kept modest to avoid overmixing)
    _COIN_Z_SCALE: float = math.pi / 20.0  # ancilla Z coin in mixer
    _AW_ZZ_SCALE: float = math.pi / 28.0   # ancilla-work ZZ strength inside M_Z

    # Distinct salts for different banks (t, s, u, r, pZ, pX, w, v)
    _BANK_SALTS: dict = {
        "t": 11,
        "s": 13,
        "u": 17,
        "r": 19,
        "pZ": 23,
        "pX": 29,
        "w": 31,
        "v": 37,
    }

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        m_heads: Optional[int] = None,
        beta0: float = float(np.pi / 32.0),
        delta_x: float = float(np.pi / 70.0),
        delta_aa: float = float(np.pi / 16.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.beta0: float = float(beta0)
        self.delta_x: float = float(delta_x)
        self.delta_aa: float = float(delta_aa)

        # determine head count m and work size Q
        if m_heads is None:
            m_guess = 2 if n_qubits >= 8 else 1
        else:
            m_guess = int(m_heads)
        # ensure Q = n_qubits - 2*m >= 2 if possible
        m = min(m_guess, max(1, (n_qubits - 2) // 2)) if n_qubits >= 4 else 1
        if 2 * m >= n_qubits:
            m = max(1, (n_qubits - 1) // 2)
        self.m_heads: int = max(1, m)
        self.Q: int = max(1, n_qubits - 2 * self.m_heads)

        # precompute base row bank (independent of Q)
        self._R_total: int = max(self._MIN_BANK_SIZE, 8 * self.depth * max(self.Q, 1))
        self._rows: List[np.ndarray] = self._generate_base_rows(self._R_total)

        # precompute per-head Walsh masks and shifts
        self._head_masks: List[np.ndarray] = [self._walsh_gray_mask(k) for k in range(2 ** self.m_heads)]
        self._head_shifts: List[int] = [((k + 1) * 13) % 80 for k in range(2 ** self.m_heads)]

    # ----------------------- helper: bank generation and transforms -----------------------
    def _generate_base_rows(self, R: int) -> List[np.ndarray]:
        rows: List[np.ndarray] = []
        for r in range(R):
            vec = np.zeros(80, dtype=float)
            nnz = self._ROW_SPARSITY
            start = (17 * r + 23) % 80
            step = (7 * (r + 1)) % 80
            # ensure step is coprime to 80 (odd and not multiple of 5)
            if math.gcd(step, 80) != 1:
                step = (step + 2) % 80
                if step % 2 == 0 or step % 5 == 0:
                    step = (step + 2) % 80
                if step == 0:
                    step = 1
            for t in range(nnz):
                idx = (start + t * step) % 80
                sgn = 1.0 if ((t + (r & 1)) % 2 == 0) else -1.0
                vec[idx] = sgn / float(nnz)  # L1-normalized ±1/nnz
            rows.append(vec)
        return rows

    def _walsh_gray_mask(self, k: int) -> np.ndarray:
        # Gray code
        g = k ^ (k >> 1)
        mask = np.empty(80, dtype=float)
        for j in range(80):
            # parity of bitwise inner product <g, j>
            parity = bin(g & j).count("1") & 1
            mask[j] = -1.0 if parity == 1 else 1.0
        return mask

    def _apply_head_hos(self, base_row: np.ndarray, head: int) -> np.ndarray:
        # cyclic shift then Walsh mask; base_row L1=1, preserve L1
        shift = self._head_shifts[head]
        if shift != 0:
            row = np.roll(base_row, shift)
        else:
            row = base_row
        return row * self._head_masks[head]

    def _assign_index(self, bank_key: str, q: int, layer: int, head: int, extra: int = 0) -> int:
        salt = self._BANK_SALTS[bank_key]
        # prime multipliers ensure good mixing across indices
        idx = (salt * 97 + q * 193 + layer * 313 + head * 457 + extra * 739) % self._R_total
        return idx

    def _row_dot(self, bank_key: str, q: int, layer: int, head: int, x: np.ndarray, extra: int = 0) -> float:
        i = self._assign_index(bank_key=bank_key, q=q, layer=layer, head=head, extra=extra)
        row = self._apply_head_hos(self._rows[i], head=head)
        return float(np.dot(row, x))  # x in [0,1], row L1=1 -> value in [-1,1]

    # ----------------------- helper: scales and graph patterns -----------------------
    def _layer_scales(self, l: int) -> Tuple[float, float, float, float]:
        c = self._CYCLE
        aX = (math.pi / 2.0) * c[(l) % 4]
        aZ = math.pi * c[(l + 1) % 4]
        aY = (math.pi / math.sqrt(2.0)) * c[(l + 2) % 4]
        b = self.beta0 * c[(l + 3) % 4]
        return aX, aZ, aY, b

    def _encoder_edges(self, Q: int, l: int) -> List[Tuple[int, int]]:
        # sparse ring edges (degree <=2)
        if Q <= 1:
            return []
        edges: List[Tuple[int, int]] = []
        offset = l % 2
        for q in range(0, Q):
            p = (q + 1 + offset) % Q
            if q < p:
                edges.append((q, p))
        return edges

    def _entangler_layer(self, work_wires: List[int], l: int) -> None:
        Q = len(work_wires)
        if Q <= 1:
            return
        # CZ ring
        for q in range(Q):
            p = (q + 1) % Q
            qml.CZ(wires=[work_wires[q], work_wires[p]])
        # distance-2 CZ (derangement-like variety)
        if Q > 3:
            for q in range(Q):
                p = (q + 2 + (l % 2)) % Q
                if q < p:
                    qml.CZ(wires=[work_wires[q], work_wires[p]])

    # Mixer support
    def _mixer_aw_edges(self, Q: int, a: int) -> List[int]:
        if Q == 1:
            return [0]
        # connect ancilla a to two well-spread work qubits
        q1 = a % Q
        q2 = (a + (Q // 2 if Q > 2 else 1)) % Q
        if q1 == q2 and Q > 1:
            q2 = (q1 + 1) % Q
        return list(dict.fromkeys([q1, q2]))

    def _x_tap_subset(self, Q: int, head: int) -> List[int]:
        # rotate coverage across heads: even/odd pattern shifted by head
        return [q for q in range(Q) if ((q + head) % 2) == 0]

    # ----------------------- main feature map -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is one sample (80-dimensional, values in [0,1]).

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # validate and cast
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != 80:
            raise ValueError("Input x must have shape (80,)")

        Q = self.Q
        m = self.m_heads
        # wire layout: W (0..Q-1), A (Q..Q+m-1), B (Q+m..Q+2m-1)
        work_wires = list(range(0, Q))
        A_wires = list(range(Q, Q + m))
        B_wires = list(range(Q + m, Q + 2 * m))

        # prepare head register A in |+>^m
        for a in A_wires:
            qml.Hadamard(wires=a)

        # First controlled encoders: sum_k |k>_A <k| ⊗ U_k(x)
        num_heads = 2 ** m
        for l in range(self.depth):
            aX, aZ, aY, bZZ = self._layer_scales(l)
            # per-head controlled primitive rotations
            for k in range(num_heads):
                ctrl_vals = tuple((k >> i) & 1 for i in range(m))  # little-endian over A_wires order
                for q in range(Q):
                    # RX
                    thetaX = aX * self._row_dot("t", q=q, layer=l, head=k, x=x)
                    qml.ctrl(qml.RX, control=A_wires, control_values=ctrl_vals)(
                        phi=thetaX, wires=work_wires[q]
                    )
                for q in range(Q):
                    # RZ
                    thetaZ = aZ * self._row_dot("s", q=q, layer=l, head=k, x=x)
                    qml.ctrl(qml.RZ, control=A_wires, control_values=ctrl_vals)(
                        phi=thetaZ, wires=work_wires[q]
                    )
                # sparse in-encoder IsingZZ
                enc_edges = self._encoder_edges(Q, l)
                for e_idx, (p, q) in enumerate(enc_edges):
                    zeta = bZZ * self._row_dot("r", q=min(p, q), layer=l, head=k, x=x, extra=e_idx)
                    qml.ctrl(qml.IsingZZ, control=A_wires, control_values=ctrl_vals)(
                        phi=zeta, wires=[work_wires[p], work_wires[q]]
                    )
                for q in range(Q):
                    # RY
                    thetaY = aY * self._row_dot("u", q=q, layer=l, head=k, x=x)
                    qml.ctrl(qml.RY, control=A_wires, control_values=ctrl_vals)(
                        phi=thetaY, wires=work_wires[q]
                    )
            # deterministic head-independent entangler
            self._entangler_layer(work_wires=work_wires, l=l)

        # Copy head label A -> B (bitwise)
        for i in range(m):
            qml.CNOT(wires=[A_wires[i], B_wires[i]])

        # Controlled mixer: sum_k |k>_B <k| ⊗ M^(k)(x)
        for k in range(num_heads):
            b_ctrl = tuple((k >> i) & 1 for i in range(m))

            # M_Z^{(k)}: H on ancilla, then ancilla-work ZZ and ancilla Z coins, then H
            for a in A_wires:
                qml.ctrl(qml.Hadamard, control=B_wires, control_values=b_ctrl)(wires=a)
            # ancilla-work ZZ (sparse)
            for ai, a in enumerate(A_wires):
                targets = self._mixer_aw_edges(Q, ai)
                for t_idx, q in enumerate(targets):
                    phi_aw = self._AW_ZZ_SCALE * self._row_dot(
                        "pZ", q=q, layer=ai, head=k, x=x, extra=t_idx
                    )
                    qml.ctrl(qml.IsingZZ, control=B_wires, control_values=b_ctrl)(
                        phi=phi_aw, wires=[a, work_wires[q]]
                    )
            # ancilla Z coins
            for ai, a in enumerate(A_wires):
                coin_phi = self._COIN_Z_SCALE * self._row_dot("w", q=ai, layer=0, head=k, x=x)
                qml.ctrl(qml.RZ, control=B_wires, control_values=b_ctrl)(phi=coin_phi, wires=a)
            for a in A_wires:
                qml.ctrl(qml.Hadamard, control=B_wires, control_values=b_ctrl)(wires=a)

            # M_X^{(k)}: mild X-tap via H-IZZ-H on selected work qubits
            x_subset = self._x_tap_subset(Q, head=k)
            # choose one anchoring ancilla (rotate by head for coverage)
            a0 = A_wires[k % m]
            for q in x_subset:
                qml.ctrl(qml.Hadamard, control=B_wires, control_values=b_ctrl)(wires=work_wires[q])
                phi_x = self.delta_x * self._row_dot("pX", q=q, layer=0, head=k, x=x)
                qml.ctrl(qml.IsingZZ, control=B_wires, control_values=b_ctrl)(
                    phi=phi_x, wires=[a0, work_wires[q]]
                )
                qml.ctrl(qml.Hadamard, control=B_wires, control_values=b_ctrl)(wires=work_wires[q])

            # M_aa^{(k)}: ancilla ring ZZ
            if m >= 2:
                for i in range(m):
                    a = A_wires[i]
                    b = A_wires[(i + 1) % m]
                    phi_aa = self.delta_aa * self._row_dot("v", q=i, layer=0, head=k, x=x)
                    qml.ctrl(qml.IsingZZ, control=B_wires, control_values=b_ctrl)(
                        phi=phi_aa, wires=[a, b]
                    )

        # Uncompute selector: copy back A -> B to reset B
        for i in range(m):
            qml.CNOT(wires=[A_wires[i], B_wires[i]])

        # Second controlled encoders (symmetric sandwich)
        for l in range(self.depth):
            aX, aZ, aY, bZZ = self._layer_scales(l)
            for k in range(num_heads):
                ctrl_vals = tuple((k >> i) & 1 for i in range(m))
                for q in range(Q):
                    thetaX = aX * self._row_dot("t", q=q, layer=l, head=k, x=x, extra=1)
                    qml.ctrl(qml.RX, control=A_wires, control_values=ctrl_vals)(
                        phi=thetaX, wires=work_wires[q]
                    )
                for q in range(Q):
                    thetaZ = aZ * self._row_dot("s", q=q, layer=l, head=k, x=x, extra=1)
                    qml.ctrl(qml.RZ, control=A_wires, control_values=ctrl_vals)(
                        phi=thetaZ, wires=work_wires[q]
                    )
                enc_edges = self._encoder_edges(Q, l)
                for e_idx, (p, q) in enumerate(enc_edges):
                    zeta = bZZ * self._row_dot("r", q=min(p, q), layer=l, head=k, x=x, extra=e_idx + 100)
                    qml.ctrl(qml.IsingZZ, control=A_wires, control_values=ctrl_vals)(
                        phi=zeta, wires=[work_wires[p], work_wires[q]]
                    )
                for q in range(Q):
                    thetaY = aY * self._row_dot("u", q=q, layer=l, head=k, x=x, extra=1)
                    qml.ctrl(qml.RY, control=A_wires, control_values=ctrl_vals)(
                        phi=thetaY, wires=work_wires[q]
                    )
            self._entangler_layer(work_wires=work_wires, l=l)
