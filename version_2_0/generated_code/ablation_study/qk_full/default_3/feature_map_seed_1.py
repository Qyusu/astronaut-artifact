import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml


class CLReuploadingFeatureMap(BaseFeatureMap):
    """Commutator-Lifted Reuploading Feature Map (CL-RFM).

    Alternates linear-angle encodings with non-commuting RX(pi/2) and brickwork CZ entanglers.
    Uses a deterministic permutation schedule to re-upload 80 PCA features across layers.

    Args:
        n_qubits (int): number of qubits
        coverage (int, optional): how many times the 80 features are covered in total across
            both RZ placements combined. L is set to ceil(coverage * 80 / (2 * n_qubits)).
            Defaults to 1 (minimal depth that still covers all features once together).
        encode_scale_z (float, optional): scaling factor for RZ feature angles. Defaults to np.pi.
        rx_angle (float, optional): RX angle placed between two RZ encodings. Defaults to np.pi/2.
        seed (int, optional): RNG seed for deterministic permutation schedule. Defaults to 1337.

    Example:
        >>> fm = CLReuploadingFeatureMap(n_qubits=10)
        >>> # use fm.feature_map(x) inside a PennyLane QNode
    """

    def __init__(
        self,
        n_qubits: int,
        coverage: int = 1,
        encode_scale_z: float = np.pi,
        rx_angle: float = np.pi / 2,
        seed: int = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80  # fixed by dataset (PCA-compressed MNIST)
        self.coverage: int = int(max(1, coverage))
        self.encode_scale_z: float = float(encode_scale_z)
        self.rx_angle: float = float(rx_angle)
        self.seed: int = int(seed)

        # compute number of layers: minimal depth that covers all features across both encodings
        # per layer uses 2 * n_qubits features total (RZ before and after RX on each qubit)
        denom = max(1, 2 * self.n_qubits)
        self.n_layers: int = int(np.ceil(self.coverage * self.n_features / denom))
        self.n_layers = max(1, self.n_layers)

        # build a deterministic base permutation over features
        rng = np.random.default_rng(self.seed)
        base_perm = rng.permutation(self.n_features)

        # build a feature schedule long enough for all layers (both RZ placements)
        needed = self.n_layers * 2 * self.n_qubits
        reps = int(np.ceil(needed / self.n_features))
        self._schedule: np.ndarray = np.tile(base_perm, reps)[:needed]

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure 1D view
        x = np.asarray(x).reshape(-1)

        # layers
        for l in range(self.n_layers):
            # per-qubit local encodings: RZ(phi1) RX(pi/2) RZ(phi2)
            base = l * 2 * self.n_qubits
            for q in range(self.n_qubits):
                idx_sigma = int(self._schedule[base + q])
                idx_tau = int(self._schedule[base + self.n_qubits + q])

                phi1 = self.encode_scale_z * float(x[idx_sigma])
                phi2 = self.rx_angle
                phi3 = self.encode_scale_z * float(x[idx_tau])

                qml.RZ(phi=phi1, wires=q)
                qml.RX(phi=phi2, wires=q)
                qml.RZ(phi=phi3, wires=q)

            # brickwork CZ entanglement alternating by layer parity (0-based l)
            start = 0 if (l % 2 == 0) else 1
            for i in range(start, self.n_qubits - 1, 2):
                qml.CZ(wires=[i, i + 1])
