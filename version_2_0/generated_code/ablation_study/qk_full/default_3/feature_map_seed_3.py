import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional


class HISMapFeatureMap(BaseFeatureMap):
    """Hierarchical Hadamard-Interference Scattering Map (HIS-Map).

    Implements blockwise re-uploading with linear-angle encodings, global Hadamard diffusion,
    and alternating brickwork CZ entanglers. Angles are linear in the input and fixed.

    Args:
        n_qubits (int): number of qubits
        coverage (float, optional): how many times the 80 features are covered across all blocks
            (counting both RY and RZ placements). The number of blocks is set to
            ceil(coverage * 80 / (2 * n_qubits)). Defaults to 2.0 for strong expressivity on 10 qubits.
        alpha (float, optional): scale for RY angles. Defaults to np.pi.
        beta (float, optional): scale for RZ angles. Defaults to np.pi.
        seed (int, optional): PRNG seed for deterministic per-block feature permutations. Defaults to 2025.

    Example:
        >>> fm = HISMapFeatureMap(n_qubits=10)
        >>> # use fm.feature_map(x) inside a PennyLane QNode
    """

    def __init__(
        self,
        n_qubits: int,
        coverage: float = 2.0,
        alpha: float = np.pi,
        beta: float = np.pi,
        seed: int = 2025,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.coverage: float = float(max(1.0, coverage))
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.seed: int = int(seed)

        # determine number of blocks to cover features across (RY and RZ per qubit per block)
        denom = max(1, 2 * self.n_qubits)
        self.n_blocks: int = int(np.ceil(self.coverage * self.n_features / denom))
        self.n_blocks = max(1, self.n_blocks)

        # deterministic schedule of feature indices (sigma_b and tau_b implicit via offset)
        rng = np.random.default_rng(self.seed)
        base_perm = rng.permutation(self.n_features)
        needed = self.n_blocks * 2 * self.n_qubits
        reps = int(np.ceil(needed / self.n_features))
        self._schedule: np.ndarray = np.tile(base_perm, reps)[:needed]

    def _apply_hadamards(self) -> None:
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

    def _brickwork_cz(self, start: int) -> None:
        # start=0 -> pairs (0,1),(2,3),...; start=1 -> (1,2),(3,4),...
        for i in range(start, self.n_qubits - 1, 2):
            qml.CZ(wires=[i, i + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x).reshape(-1)

        for b in range(self.n_blocks):
            # per-qubit linear encodings with deterministic permutations
            base = b * 2 * self.n_qubits
            for q in range(self.n_qubits):
                idx_sigma = int(self._schedule[base + q])
                idx_tau = int(self._schedule[base + self.n_qubits + q])
                # RY then RZ (both linear in x)
                qml.RY(phi=self.alpha * float(x[idx_sigma]), wires=q)
                qml.RZ(phi=self.beta * float(x[idx_tau]), wires=q)

            # H ⊗ Q, brickwork CZ (alternating orientation), H ⊗ Q
            self._apply_hadamards()
            start = 0 if (b % 2 == 0) else 1
            self._brickwork_cz(start=start)
            self._apply_hadamards()
