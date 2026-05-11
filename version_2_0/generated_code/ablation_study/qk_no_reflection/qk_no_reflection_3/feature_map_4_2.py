import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List
import math


class AIE2LPLHFeatureMap(BaseFeatureMap):
    """AIE-2L-PLH: Axis-Interleaved Echo with 2-Lift and Paley–Latin Heads.

    - Linear-in-x sparse uploads with Paley/Walsh signs
    - Axis interleaving: even logical qubits use RX, odd use RY; all use RZ
    - Complementary-half echo around commuting 2-lift CZ matchings
    - Qubit-agnostic; uses all 80 PCA features

    Args:
        n_qubits (int): number of qubits
        heads (int, optional): number of x-independent heads applied sequentially (default: 2)
        m (int, optional): sparsity per weight vector (default: 6)
        repeats (int, optional): repetition multiplier for base layer count (default: 1)
        gamma (float, optional): Z-axis encoding scale (default: np.pi)
        eta (float, optional): secondary-axis encoding scale (default: np.pi/2)
    """

    # fixed feature dimension
    F: int = 80
    _DELTA_CYCLE: List[int] = [2, 3]

    def __init__(
        self,
        n_qubits: int,
        heads: int = 2,
        m: int = 6,
        repeats: int = 1,
        gamma: float = np.pi,
        eta: float = np.pi / 2.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.heads: int = int(max(1, heads))
        self.m: int = int(max(1, min(m, self.F)))
        self.repeats: int = int(max(1, repeats))
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)

        # coprime strides with 80 for Latin-like scheduling
        self._stride_pool: List[int] = [s for s in range(1, self.F) if math.gcd(s, self.F) == 1]
        if not self._stride_pool:
            self._stride_pool = [1]

    # ------------------------- helpers -------------------------
    @staticmethod
    def _gray_code(n: int) -> int:
        return int(n) ^ (int(n) >> 1)

    @staticmethod
    def _popcount(x: int) -> int:
        return int(x).bit_count()

    def _walsh_sign(self, row: int, index: int) -> int:
        # Paley (sequency) order via Gray code
        r = int(row) & 127
        g = self._gray_code(int(index) & 127)
        parity = self._popcount(r & g) & 1
        return 1 if parity == 0 else -1

    def _permute_wires(self, wires: List[int], layer: int, head: int) -> List[int]:
        # logical reindexing π_ℓ: cyclic shift + occasional reversal + interleave
        Q = len(wires)
        if Q <= 1:
            return wires.copy()
        shift = (layer * (layer + 1) // 2 + 3 * head) % Q
        perm = wires[shift:] + wires[:shift]
        if ((layer + head) % 2) == 1:
            perm = list(reversed(perm))
        if ((layer + 2 * head) % 3) == 2 and Q > 2:
            even = [perm[i] for i in range(0, Q, 2)]
            odd = [perm[i] for i in range(1, Q, 2)]
            perm = even + odd
        return perm

    def _stride_for(self, seed: int) -> int:
        idx = abs(int(seed)) % len(self._stride_pool)
        return self._stride_pool[idx]

    def _indices_sparse(self, base: int, stride: int, count: int) -> List[int]:
        return [int((base + t * stride) % self.F) for t in range(count)]

    def _lin_angle(self, x: np.ndarray, indices: List[int], row: int, scale: float) -> float:
        s = 0.0
        for idx in indices:
            s += self._walsh_sign(row=row, index=idx) * float(x[int(idx)])
        return float(scale) * (s / float(len(indices)))

    def _apply_axis(self, phi: float, wire: int, use_ry: bool) -> None:
        if use_ry:
            qml.RY(phi=phi, wires=wire)
        else:
            qml.RX(phi=phi, wires=wire)

    # ------------------------- main circuit -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # pad/crop to F=80 deterministically
        if x.shape[0] != self.F:
            if x.shape[0] < self.F:
                pad = np.zeros(self.F, dtype=float)
                pad[: x.shape[0]] = x
                x = pad
            else:
                x = x[: self.F]

        Q = self.n_qubits
        if Q == 0:
            return
        wires = list(range(Q))

        # coverage-driven base layers; halves double per-layer unique coverage
        base_layers = int(np.ceil(self.F / (2 * max(1, Q))))
        total_layers = int(self.repeats * max(1, base_layers))

        # heads applied sequentially (ancilla-free superposition surrogate)
        for h in range(self.heads):
            for l in range(total_layers):
                perm = self._permute_wires(wires=wires, layer=l, head=h)

                # Half A: axis (RX/RY) then RZ
                for q_local, w in enumerate(perm):
                    use_ry = (q_local % 2) == 1  # axis interleaving mask χ(q)
                    seed = h * 257 + l * 149 + q_local * 67

                    # axis-angle (A)
                    stride_ax_a = self._stride_for(seed=seed + 11)
                    base_ax_a = (l * (2 * Q) + q_local + 5 * h + 3) % self.F
                    idx_ax_a = self._indices_sparse(base=base_ax_a, stride=stride_ax_a, count=self.m)
                    row_ax_a = (h * 101 + l * 37 + q_local * 13 + 7) % 128
                    phi_a = self._lin_angle(x=x, indices=idx_ax_a, row=row_ax_a, scale=self.eta / 2.0)

                    # Z-angle (A)
                    stride_z_a = self._stride_for(seed=seed + 19)
                    base_z_a = (l * (2 * Q) + q_local + 7 * h + 9) % self.F
                    idx_z_a = self._indices_sparse(base=base_z_a, stride=stride_z_a, count=self.m)
                    row_z_a = (h * 109 + l * 41 + q_local * 17 + 11) % 128
                    theta_a = self._lin_angle(x=x, indices=idx_z_a, row=row_z_a, scale=self.gamma / 2.0)

                    self._apply_axis(phi=phi_a, wire=w, use_ry=use_ry)
                    qml.RZ(phi=theta_a, wires=w)

                # 2-lift commuting CZ schedule
                Delta = self._DELTA_CYCLE[(l + h) % len(self._DELTA_CYCLE)]
                # Matching A: (pi(2k), pi(2k+1))
                for k in range(Q // 2):
                    i = perm[2 * k]
                    j = perm[2 * k + 1]
                    qml.CZ(wires=[i, j])
                # Matching B: (pi(2k), pi(2k+1+Delta))
                for k in range(Q // 2):
                    i = perm[2 * k]
                    j = perm[(2 * k + 1 + Delta) % Q]
                    if i != j:
                        qml.CZ(wires=[i, j])

                # Half B (complementary, disjoint indices): axis then RZ
                for q_local, w in enumerate(perm):
                    use_ry = (q_local % 2) == 1
                    seed = h * 263 + l * 157 + q_local * 71

                    # axis-angle (B) with shifted base to ensure disjointness
                    stride_ax_b = self._stride_for(seed=seed + 23)
                    base_ax_b = (l * (2 * Q) + q_local + 5 * h + 3 + (self.F // 2)) % self.F
                    idx_ax_b = self._indices_sparse(base=base_ax_b, stride=stride_ax_b, count=self.m)
                    row_ax_b = (h * 113 + l * 43 + q_local * 19 + 5) % 128
                    phi_b = self._lin_angle(x=x, indices=idx_ax_b, row=row_ax_b, scale=self.eta / 2.0)

                    # Z-angle (B)
                    stride_z_b = self._stride_for(seed=seed + 31)
                    base_z_b = (l * (2 * Q) + q_local + 7 * h + 9 + (self.F // 2)) % self.F
                    idx_z_b = self._indices_sparse(base=base_z_b, stride=stride_z_b, count=self.m)
                    row_z_b = (h * 127 + l * 47 + q_local * 23 + 13) % 128
                    theta_b = self._lin_angle(x=x, indices=idx_z_b, row=row_z_b, scale=self.gamma / 2.0)

                    self._apply_axis(phi=phi_b, wire=w, use_ry=use_ry)
                    qml.RZ(phi=theta_b, wires=w)
