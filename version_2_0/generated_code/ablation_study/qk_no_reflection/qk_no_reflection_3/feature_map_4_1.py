import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List


class E2LCRPaleyFeatureMap(BaseFeatureMap):
    """E2L-CR Paley: Echo 2-Lift with Complementary-Half Reupload feature map.

    Qubit-agnostic, linear-in-x encoding with sparse Paley/Walsh signs,
    complementary-half reupload, and deterministic commuting 2-lift CZ schedule.
    All parameters are fixed (non-trainable) by design.

    Args:
        n_qubits (int): number of qubits
        heads (int, optional): number of Paley heads; applied sequentially (default: 1)
        m (int, optional): sparsity (nonzero count per weight vector) (default: 6)
        repeats (int, optional): repetition multiplier for the base layer count (default: 1)
        gamma (float, optional): Z-axis encoding scale (default: np.pi)
        eta (float, optional): X-axis encoding scale (default: np.pi/2)
    """

    # constants for feature dimension and delta cycle for 2-lift
    F: int = 80
    _DELTA_CYCLE: List[int] = [2, 3]

    def __init__(
        self,
        n_qubits: int,
        heads: int = 1,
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

        # stride candidates: odd numbers not divisible by 5 and within [3, 79]
        self._stride_pool: List[int] = [s for s in range(3, 80, 2) if (s % 5) != 0]
        if not self._stride_pool:
            # fallback (should not happen for F=80)
            self._stride_pool = [3]

    # ------------------------- helper functions -------------------------
    @staticmethod
    def _gray_code(n: int) -> int:
        return n ^ (n >> 1)

    @staticmethod
    def _popcount(x: int) -> int:
        # Python 3.8+ has int.bit_count()
        return int(x).bit_count()

    def _walsh_sign(self, row: int, index: int) -> int:
        """Walsh sign in Paley (sequency) order using Gray code.
        Returns +1 or -1.
        """
        r = int(row) & 127  # rows in [0,127]
        g = self._gray_code(int(index) & 127)
        parity = self._popcount(r & g) & 1
        return 1 if parity == 0 else -1

    def _permute_wires(self, wires: List[int], layer: int) -> List[int]:
        """Logical reindexing π_ℓ: cyclic shift + occasional bit-reversal + perfect-shuffle-like split."""
        Q = len(wires)
        if Q <= 1:
            return wires.copy()
        # cyclic shift by a triangular progression
        shift = (layer * (layer + 1) // 2) % Q
        perm = wires[shift:] + wires[:shift]
        # bit-reversal on odd layers
        if (layer % 2) == 1:
            perm = list(reversed(perm))
        # perfect-shuffle-style interleave on layers where layer % 3 == 2
        if (layer % 3) == 2 and Q > 2:
            even = [perm[i] for i in range(0, Q, 2)]
            odd = [perm[i] for i in range(1, Q, 2)]
            perm = even + odd
        return perm

    def _stride_for(self, seed: int) -> int:
        """Pick a coprime stride deterministically from the pool using a seed."""
        idx = abs(int(seed)) % len(self._stride_pool)
        return self._stride_pool[idx]

    def _indices_sparse(self, base: int, stride: int, count: int) -> List[int]:
        return [int((base + t * stride) % self.F) for t in range(count)]

    def _lin_angle(self, x: np.ndarray, indices: List[int], row: int, scale: float) -> float:
        # balanced ±1 signs from Walsh row
        s = 0.0
        for idx in indices:
            s += self._walsh_sign(row=row, index=idx) * float(x[idx])
        return float(scale) * (s / float(len(indices)))

    # ------------------------- main circuit -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # guard dimensions
        if x.shape[0] != self.F:
            # safe fallback: pad/crop to 80 deterministically
            if x.shape[0] < self.F:
                pad = np.zeros(self.F, dtype=float)
                pad[: x.shape[0]] = x
                x = pad
            else:
                x = x[: self.F]

        Q = self.n_qubits  # all qubits used as data wires
        wires = list(range(Q))
        if Q == 0:
            return

        # base layer count to cover features before reuse; complementary halves double per-layer slots
        base_layers = int(np.ceil(self.F / (2 * max(1, Q))))
        total_layers = int(self.repeats * max(1, base_layers))

        # heads applied sequentially (ancilla-free) to keep hardware-agnostic wiring
        for h in range(self.heads):
            for l in range(total_layers):
                perm = self._permute_wires(wires=wires, layer=l)
                # First half (A): RZ then RX on permuted logical wires
                for q_local, w in enumerate(perm):
                    # seeds and bases for axis-specific sparse projections
                    base_seed = h * 131 + l * 197 + q_local * 73
                    # Z-axis A
                    stride_z_a = self._stride_for(seed=base_seed + 11)
                    base_z_a = (l * (2 * Q) + q_local + h * 13 + 7) % self.F
                    idx_z_a = self._indices_sparse(base=base_z_a, stride=stride_z_a, count=self.m)
                    row_z_a = (h * 101 + l * 37 + q_local * 13 + 2) % 128
                    theta_a = self._lin_angle(x=x, indices=idx_z_a, row=row_z_a, scale=self.gamma / 2.0)
                    # X-axis A
                    stride_x_a = self._stride_for(seed=base_seed + 19)
                    base_x_a = (l * (2 * Q) + q_local + h * 17 + 3) % self.F
                    idx_x_a = self._indices_sparse(base=base_x_a, stride=stride_x_a, count=self.m)
                    row_x_a = (h * 109 + l * 41 + q_local * 17 + 5) % 128
                    phi_a = self._lin_angle(x=x, indices=idx_x_a, row=row_x_a, scale=self.eta / 2.0)

                    qml.RZ(phi=theta_a, wires=w)
                    qml.RX(phi=phi_a, wires=w)

                # 2-lift commuting CZ schedule: Matching A then B
                # Matching A: pairs (pi(2k), pi(2k+1))
                for k in range(Q // 2):
                    i = perm[2 * k]
                    j = perm[2 * k + 1]
                    qml.CZ(wires=[i, j])
                # Matching B: pairs (pi(2k), pi(2k+1+Delta))
                Delta = self._DELTA_CYCLE[l % len(self._DELTA_CYCLE)]
                for k in range(Q // 2):
                    i = perm[2 * k]
                    j = perm[(2 * k + 1 + Delta) % Q]
                    if i != j:
                        qml.CZ(wires=[i, j])

                # Second complementary half (B): RX then RZ
                for q_local, w in enumerate(perm):
                    base_seed = h * 139 + l * 199 + q_local * 79
                    # X-axis B
                    stride_x_b = self._stride_for(seed=base_seed + 23)
                    base_x_b = (l * (2 * Q) + q_local + h * 19 + 3 + (self.F // 2)) % self.F
                    idx_x_b = self._indices_sparse(base=base_x_b, stride=stride_x_b, count=self.m)
                    row_x_b = (h * 113 + l * 43 + q_local * 19 + 7) % 128
                    phi_b = self._lin_angle(x=x, indices=idx_x_b, row=row_x_b, scale=self.eta / 2.0)
                    # Z-axis B
                    stride_z_b = self._stride_for(seed=base_seed + 31)
                    base_z_b = (l * (2 * Q) + q_local + h * 23 + 7 + (self.F // 2)) % self.F
                    idx_z_b = self._indices_sparse(base=base_z_b, stride=stride_z_b, count=self.m)
                    row_z_b = (h * 127 + l * 47 + q_local * 23 + 11) % 128
                    theta_b = self._lin_angle(x=x, indices=idx_z_b, row=row_z_b, scale=self.gamma / 2.0)

                    qml.RX(phi=phi_b, wires=w)
                    qml.RZ(phi=theta_b, wires=w)
