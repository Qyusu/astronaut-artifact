import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml


class CSERKFeatureMap(BaseFeatureMap):
    """CountSketch-Entangle Reupload Kernel (CS-ERK).

    Compresses 80 features onto any number of qubits via CountSketch-style hashing with signed
    aggregation, followed by alternating brickwork CZ entanglement and a cyclic SWAP network.
    Per layer, each qubit receives linear-angle rotations equal to the signed sums of the features
    hashed to it (RY) and to an independent hash (RZ). All angles are fixed linear functions of x.

    Args:
        n_qubits (int): number of qubits
        coverage_mult (float, optional): multiplicative redundancy controlling the number of layers,
            L = ceil(coverage_mult * ceil(80 / n_qubits)). Defaults to 2.5 (≈20 layers for Q=10).
        alpha (float, optional): global angle scale for both RY and RZ encodings. Defaults to np.pi.
        seed (int, optional): PRNG seed for deterministic hashing/signs across layers. Defaults to 7.

    Example:
        >>> fm = CSERKFeatureMap(n_qubits=10)
        >>> # use fm.feature_map(x) inside a PennyLane QNode
    """

    def __init__(
        self,
        n_qubits: int,
        coverage_mult: float = 2.5,
        alpha: float = np.pi,
        seed: int = 7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.coverage_mult: float = float(max(1.0, coverage_mult))
        self.alpha: float = float(alpha)
        self.seed: int = int(seed)

        # compute number of layers; ensure at least 1
        base_need = int(np.ceil(self.n_features / max(1, self.n_qubits)))
        self.n_layers: int = int(np.ceil(self.coverage_mult * base_need))
        self.n_layers = max(1, self.n_layers)

        # build pairwise-independent-ish random hashes and signs using a fixed RNG
        rng = np.random.default_rng(self.seed)
        # h, g: map each feature to a target qubit per layer (uniform in [0, Q-1])
        self.h: np.ndarray = rng.integers(low=0, high=self.n_qubits, size=(self.n_layers, self.n_features), dtype=int)
        self.g: np.ndarray = rng.integers(low=0, high=self.n_qubits, size=(self.n_layers, self.n_features), dtype=int)
        # s, t: random signs in {+1, -1}
        self.s: np.ndarray = rng.choice([-1.0, 1.0], size=(self.n_layers, self.n_features))
        self.t: np.ndarray = rng.choice([-1.0, 1.0], size=(self.n_layers, self.n_features))

    def _brickwork_cz(self, start: int) -> None:
        # start=0 -> pairs (0,1),(2,3),...; start=1 -> (1,2),(3,4),...
        for i in range(start, self.n_qubits - 1, 2):
            qml.CZ(wires=[i, i + 1])

    def _cyclic_swap(self, direction: int) -> None:
        # direction=+1: rotate right by 1 using adjacent SWAPs
        # direction=-1: rotate left by 1 using adjacent SWAPs
        if self.n_qubits < 2:
            return
        if direction > 0:
            for i in range(self.n_qubits - 2, -1, -1):
                qml.SWAP(wires=[i, i + 1])
        else:
            for i in range(0, self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x).reshape(-1)

        # iterate layers
        for l in range(self.n_layers):
            # aggregate signed sums per qubit for RY and RZ using the layer's hashes
            y_sums = np.zeros(self.n_qubits, dtype=float)
            z_sums = np.zeros(self.n_qubits, dtype=float)

            h_l = self.h[l]
            g_l = self.g[l]
            s_l = self.s[l]
            t_l = self.t[l]

            # accumulate contributions (CountSketch)
            for j in range(self.n_features):
                qy = int(h_l[j])
                qz = int(g_l[j])
                val = float(x[j])
                y_sums[qy] += float(s_l[j]) * val
                z_sums[qz] += float(t_l[j]) * val

            # apply encoded single-qubit rotations
            for q in range(self.n_qubits):
                if self.n_qubits > 0:
                    qml.RZ(phi=self.alpha * float(z_sums[q]), wires=q)
                    qml.RY(phi=self.alpha * float(y_sums[q]), wires=q)

            # alternating brickwork CZ entanglement
            start = 0 if (l % 2 == 0) else 1
            self._brickwork_cz(start=start)

            # cyclic SWAP network with alternating direction to diversify collisions
            direction = 1 if (l % 2 == 0) else -1
            self._cyclic_swap(direction=direction)
