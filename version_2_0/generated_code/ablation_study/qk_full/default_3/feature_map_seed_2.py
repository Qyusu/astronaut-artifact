import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Sequence


class QMRRFFeatureMap(BaseFeatureMap):
    """Quantum Multi-Resolution Random Fourier Features Map (Q-MR-RFF).

    Encodes multiple random Fourier features per qubit using only linear-angle gates.
    For each projection on each qubit, applies sequential RY(w_j * x_j) over all 80 features
    (which composes to RY(sum_j w_j x_j)) followed by a fixed phase RZ(b). Multi-resolution
    sampling is achieved by drawing w from a Gaussian mixture. Shallow ring CZ entanglers are
    inserted to create interference among ancillas.

    Args:
        n_qubits (int): number of qubits (all used as ancillas)
        projections_per_qubit (int, optional): number of independent random projections encoded
            sequentially on each qubit (temporal re-uploading). Defaults to 2.
        gammas (Optional[Sequence[float]], optional): variances of Gaussian components for the
            multi-resolution mixture. If None, uses [0.25, 0.5, 1.0, 2.0]. Defaults to None.
        angle_scale (Optional[float], optional): global scale for feature angles to control
            magnitude. If None, uses sqrt(2 / n_features). Defaults to None.
        entangle_layers (int, optional): number of ring-CZ entangling repetitions. Defaults to 2.
        seed (int, optional): PRNG seed for deterministic parameters. Defaults to 1234.

    Example:
        >>> fm = QMRRFFeatureMap(n_qubits=10)
        >>> # use fm.feature_map(x) inside a PennyLane QNode
    """

    def __init__(
        self,
        n_qubits: int,
        projections_per_qubit: int = 2,
        gammas: Optional[Sequence[float]] = None,
        angle_scale: Optional[float] = None,
        entangle_layers: int = 2,
        seed: int = 1234,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80  # PCA-compressed feature count
        self.projections_per_qubit: int = max(1, int(projections_per_qubit))
        self.gammas: Sequence[float] = (
            [0.25, 0.5, 1.0, 2.0] if gammas is None else list(gammas)
        )
        # scale so that typical aggregate RY angle per projection is O(1)
        self.angle_scale: float = float(np.sqrt(2.0 / self.n_features) if angle_scale is None else angle_scale)
        self.entangle_layers: int = max(0, int(entangle_layers))
        self.seed: int = int(seed)

        # Precompute random weights and offsets for all projections and qubits
        rng = np.random.default_rng(self.seed)
        # W shape: (P, Q, F); B shape: (P, Q)
        self.W: np.ndarray = np.zeros(
            (self.projections_per_qubit, self.n_qubits, self.n_features), dtype=float
        )
        self.B: np.ndarray = np.zeros((self.projections_per_qubit, self.n_qubits), dtype=float)

        for p in range(self.projections_per_qubit):
            for q in range(self.n_qubits):
                gamma = float(rng.choice(self.gammas))
                std = np.sqrt(gamma)
                # draw weights and apply global scaling
                w = rng.normal(loc=0.0, scale=std, size=self.n_features) * self.angle_scale
                self.W[p, q, :] = w
                # random phase offset
                self.B[p, q] = rng.uniform(low=0.0, high=2.0 * np.pi)

    def _ring_entangle(self) -> None:
        """Apply a CZ ring over all qubits (wrap-around)."""
        if self.n_qubits < 2:
            return
        for i in range(self.n_qubits):
            j = (i + 1) % self.n_qubits
            # avoid duplicating the wrap pair when n_qubits == 2 and iterating both edges
            if self.n_qubits == 2 and i == 1:
                continue
            qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x).reshape(-1)
        # Encode P random projections sequentially on each qubit
        for p in range(self.projections_per_qubit):
            # local encodings per qubit
            for q in range(self.n_qubits):
                w_q = self.W[p, q]
                # sequential RY(w_j * x_j) over all features
                for j in range(self.n_features):
                    angle = float(w_q[j]) * float(x[j])
                    qml.RY(phi=angle, wires=q)
                # random phase offset
                qml.RZ(phi=float(self.B[p, q]), wires=q)

            # shallow ring entanglement to mix ancillas
            for _ in range(self.entangle_layers):
                self._ring_entangle()
