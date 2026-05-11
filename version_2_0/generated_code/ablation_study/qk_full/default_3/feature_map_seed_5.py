import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional


class HLEMFeatureMap(BaseFeatureMap):
    """Harmonic Ladder Entangling Map (HLEM).

    Encodes each sample across a geometric ladder of frequencies with deterministic
    permutations per layer. Each layer applies RZ and RY with angles linear in x,
    followed by an alternating brickwork of CZ gates. Works with any number of qubits.

    Args:
        n_qubits (int): number of qubits
        coverage_mult (float, optional): redundancy factor determining the number of layers
            via L = ceil(coverage_mult * ceil(80 / (2 * n_qubits))). Defaults to 2.0
            (e.g., L=8 for n_qubits=10).
        f0 (float, optional): base frequency f_1 of the harmonic ladder. Defaults to 0.25.
        ratio (float, optional): geometric ratio r for frequencies. Defaults to np.sqrt(2.0).
        seed (int, optional): PRNG seed for deterministic permutations. Defaults to 123.

    Example:
        >>> fm = HLEMFeatureMap(n_qubits=10)
        >>> # use fm.feature_map(x) inside a PennyLane QNode
    """

    def __init__(
        self,
        n_qubits: int,
        coverage_mult: float = 2.0,
        f0: float = 0.25,
        ratio: float = np.sqrt(2.0),
        seed: int = 123,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.coverage_mult: float = float(max(1.0, coverage_mult))
        self.f0: float = float(f0)
        self.ratio: float = float(ratio)
        self.seed: int = int(seed)

        # number of layers from coverage (each layer uses 2 * n_qubits feature slots)
        base_need = int(np.ceil(self.n_features / max(1, 2 * self.n_qubits)))
        self.n_layers: int = int(np.ceil(self.coverage_mult * base_need))
        self.n_layers = max(1, self.n_layers)

        # precompute harmonic frequencies F = {f_ell}
        self.freqs: np.ndarray = self.f0 * (self.ratio ** np.arange(self.n_layers))

        # deterministic per-layer permutations, mapped to qubits with cyclic offsets
        rng = np.random.default_rng(self.seed)
        self._sigma_idx = np.zeros((self.n_layers, self.n_qubits), dtype=int)
        self._tau_idx = np.zeros((self.n_layers, self.n_qubits), dtype=int)
        for l in range(self.n_layers):
            perm_sigma = rng.permutation(self.n_features)
            perm_tau = rng.permutation(self.n_features)
            # cyclicly select indices for each qubit; offsets differ to decorrelate
            for q in range(self.n_qubits):
                self._sigma_idx[l, q] = int(perm_sigma[(q + 3 * l) % self.n_features])
                self._tau_idx[l, q] = int(perm_tau[(q + 5 * l) % self.n_features])

    def _brickwork_cz(self, start: int) -> None:
        # start=0 -> (0,1),(2,3),...  start=1 -> (1,2),(3,4),...
        for i in range(start, self.n_qubits - 1, 2):
            qml.CZ(wires=[i, i + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x).reshape(-1)

        for l in range(self.n_layers):
            f_l = float(self.freqs[l])
            scale = 2.0 * np.pi * f_l

            # local linear encodings per qubit
            for q in range(self.n_qubits):
                idx_tau = int(self._tau_idx[l, q])
                idx_sigma = int(self._sigma_idx[l, q])
                qml.RZ(phi=scale * float(x[idx_tau]), wires=q)
                qml.RY(phi=scale * float(x[idx_sigma]), wires=q)

            # alternating brickwork entanglement
            self._brickwork_cz(start=0 if (l % 2 == 0) else 1)
