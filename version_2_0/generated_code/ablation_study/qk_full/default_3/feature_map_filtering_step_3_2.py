import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple


class PaCCRZFeatureMap(BaseFeatureMap):
    """PaC-CRZ: Pairwise-Activated Controlled-Phase Feature Map.

    Encodes explicit pairwise interactions via CRZ gates with angles linear in input features.
    Each block applies a brickwork perfect matching, local data injections, and concludes with
    a global Hadamard diffusion. The construction is qubit-count agnostic and uses deterministic
    schedules to distribute features across control/target roles and blocks.

    Args:
        n_qubits (int): Number of qubits.
        coverage (float, optional): Coverage multiplier C controlling number of blocks via
            B = ceil(C * 80 / (2Q)). Defaults to 2.0 (for Q=10, B=8 to cover 80 features once).
        gamma (float, optional): Global coefficient for CRZ angles. Defaults to pi.
        include_ry (bool, optional): If True, include an additional RY on control qubits using
            the target's feature to add axis diversity. Defaults to True.
        ry_alpha (float, optional): Coefficient for the optional RY angles. Defaults to pi.
        seed (int, optional): Seed for deterministic feature schedules. Defaults to 1337.

    Notes:
        - Input x is expected to be shape (80,) with values in [0, 1].
        - No trainable parameters; all data angles are strictly linear in x.
        - Entanglement uses CRZ along brickwork pairings with global H diffusion.
    """

    def __init__(
        self,
        n_qubits: int,
        coverage: float = 2.0,
        gamma: float = float(np.pi),
        include_ry: bool = True,
        ry_alpha: float = float(np.pi),
        seed: int = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.coverage: float = float(coverage)
        self.gamma: float = float(gamma)
        self.include_ry: bool = bool(include_ry)
        self.ry_alpha: float = float(ry_alpha)
        self.seed: int = int(seed)

        # fixed dataset dimensionality (post-PCA)
        self._n_features: int = 80

        # number of blocks per the design: B = ceil(C * 80 / (2Q))
        Q = max(1, self.n_qubits)
        self._n_blocks: int = int(math.ceil(self.coverage * self._n_features / (2 * Q)))
        if self._n_blocks < 1:
            self._n_blocks = 1

        # precompute deterministic feature schedules a_b (for controls) and c_b (for targets)
        self._a_schedule, self._c_schedule = self._build_feature_schedules()

    def _brickwork_pairs(self, block_index: int) -> List[Tuple[int, int]]:
        """Return list of disjoint pairs (u, v) for brickwork matching at given block.
        Uses ring closure for even Q to keep a perfect matching across all qubits.
        For odd Q, returns floor(Q/2) pairs (one qubit idle per block).
        """
        Q = self.n_qubits
        if Q <= 1:
            return []
        start = block_index % 2
        pairs: List[Tuple[int, int]] = []
        i = start
        while i + 1 < Q:
            pairs.append((i, i + 1))
            i += 2
        # close the ring on odd-parity layers for even Q to achieve a perfect matching
        if (Q % 2 == 0) and (start == 1):
            pairs.append((Q - 1, 0))
        return pairs

    def _build_feature_schedules(self) -> Tuple[np.ndarray, np.ndarray]:
        """Construct schedules a_b and c_b of shape (B, Q) using deterministic permutations
        and coprime strides to spread coverage across blocks and wires.
        """
        F = self._n_features
        Q = self.n_qubits if self.n_qubits > 0 else 1
        B = self._n_blocks

        rng = np.random.RandomState(self.seed)
        base_a = np.arange(F)
        base_c = np.arange(F)
        rng.shuffle(base_a)
        rng.shuffle(base_c)

        # coprime strides/offsets with F=80
        hop_a = 7
        hop_c = 11
        off_step_a = 13
        off_step_c = 17

        a_sched = np.empty((B, Q), dtype=int)
        c_sched = np.empty((B, Q), dtype=int)
        for b in range(B):
            off_a = (b * off_step_a) % F
            off_c = (b * off_step_c) % F
            for q in range(Q):
                a_sched[b, q] = int(base_a[(off_a + q * hop_a) % F])
                c_sched[b, q] = int(base_c[(off_c + q * hop_c) % F])
        return a_sched, c_sched

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the PaC-CRZ feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        B = self._n_blocks

        # iterate over blocks
        for b in range(B):
            # initial diffusion: H on all qubits
            for q in range(Q):
                qml.Hadamard(wires=q)

            pairs = self._brickwork_pairs(block_index=b)

            if Q == 1:
                # fallback for single-qubit case: local data embedding + scrambler
                idx_a = int(self._a_schedule[b, 0])
                idx_c = int(self._c_schedule[b, 0])
                qml.RZ(phi=np.pi * float(x[idx_a]), wires=0)
                if self.include_ry:
                    qml.RY(phi=self.ry_alpha * float(x[idx_c]), wires=0)
                qml.RX(phi=np.pi / 2.0, wires=0)
            else:
                # process each pair according to PaC-CRZ design
                for (u, v) in pairs:
                    idx_a = int(self._a_schedule[b, u])  # control-linked feature
                    idx_c = int(self._c_schedule[b, v])  # target-linked feature

                    # local preparations per pair
                    qml.RZ(phi=np.pi * float(x[idx_a]), wires=u)
                    if self.include_ry:
                        qml.RY(phi=self.ry_alpha * float(x[idx_c]), wires=u)
                    qml.RX(phi=np.pi / 2.0, wires=v)

                    # pairwise controlled-Z rotations with linear angles
                    qml.CRZ(phi=self.gamma * float(x[idx_a]), wires=[u, v])
                    qml.CRZ(phi=self.gamma * float(x[idx_c]), wires=[u, v])

            # concluding diffusion: H on all qubits
            for q in range(Q):
                qml.Hadamard(wires=q)
