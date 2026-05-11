import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, ceil
from typing import List, Tuple


class PaMHISFeatureMap(BaseFeatureMap):
    """PaM-HIS: Parity-Mixed Hadamard Interference Scattering Map.

    A depth-scalable, data-reuploading feature map with fixed linear encodings,
    deterministic parity mixing via an invertible CNOT network, and an H-CZ-H
    diffusion sandwich per block.

    Args:
        n_qubits (int): number of qubits
        coverage (float, optional): coverage multiplier C controlling number of blocks B = ceil(C * F / (2Q)). Defaults to 2.0.
        alpha (float, optional): linear scale for RY encodings. Defaults to np.pi.
        beta (float, optional): linear scale for RZ encodings. Defaults to np.pi.
    """

    # Deterministic schedules (fixed, data-independent)
    _BASE_STRIDE_DEFAULT: int = 7
    _D_OFFSETS: Tuple[int, ...] = (13, 17, 19, 23)
    _D2_OFFSETS: Tuple[int, ...] = (29, 31, 37, 39)

    def __init__(self, n_qubits: int, coverage: float = 2.0, alpha: float = np.pi, beta: float = np.pi) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.coverage: float = float(coverage)
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)

    # ------------- Internal utilities -------------
    def _coprime_stride(self, F: int, base: int) -> int:
        """Return a stride coprime with F, starting from base and incrementing by 2 if needed."""
        s = max(1, int(base))
        if s % 2 == 0:
            s += 1
        # ensure coprime to F to promote uniform exposure
        while gcd(s, F) != 1:
            s += 2
        return s

    def _apply_parity_mixer(self) -> None:
        """Apply U_M: two-layer, invertible CNOT network (even pairs then odd pairs with ring closure if Q even)."""
        Q = self.n_qubits
        # Layer A: even i -> i+1
        for i in range(0, Q - 1, 2):
            qml.CNOT(wires=[i, i + 1])
        # Layer B: odd i -> i+1, plus ring closure if Q even
        for i in range(1, Q - 1, 2):
            qml.CNOT(wires=[i, i + 1])
        if Q % 2 == 0 and Q >= 2:
            qml.CNOT(wires=[Q - 1, 0])

    def _apply_parity_mixer_dagger(self) -> None:
        """Apply U_M†: reverse of U_M (CNOTs are self-inverse; reverse layer order)."""
        Q = self.n_qubits
        # Inverse of Layer B
        if Q % 2 == 0 and Q >= 2:
            qml.CNOT(wires=[Q - 1, 0])
        for i in range(Q - 2, 0, -2):
            qml.CNOT(wires=[i, i + 1])
        # Inverse of Layer A
        for i in range(Q - 3 if (Q - 1) % 2 == 0 else Q - 2, -1, -2):
            # compute starting point for reverse even indices
            # simpler explicit: iterate even i decreasing
            pass
        # The above loop is cumbersome; use explicit even indices list
        evens: List[int] = list(range(0, Q - 1, 2))
        for i in reversed(evens):
            qml.CNOT(wires=[i, i + 1])

    def _brickwork_cz(self, block_index: int) -> None:
        """Apply brickwork CZ with alternating orientation and ring closure on odd blocks when Q even."""
        Q = self.n_qubits
        if Q < 2:
            return
        if block_index % 2 == 0:
            # even blocks: (0,1), (2,3), ...
            pairs = [(i, i + 1) for i in range(0, Q - 1, 2)]
        else:
            # odd blocks: (1,2), (3,4), ... plus ring closure if Q even
            pairs = [(i, i + 1) for i in range(1, Q - 1, 2)]
            if Q % 2 == 0:
                pairs.append((Q - 1, 0))
        for i, j in pairs:
            qml.CZ(wires=[i, j])

    # ------------- Main feature map -------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the PaM-HIS feature map.

        Args:
            x (np.ndarray): input data, shape (F,), typically F=80, values in [0,1].
        """
        Q = self.n_qubits
        F = int(x.shape[0])
        # Compute number of blocks for requested coverage
        B = max(1, int(ceil(self.coverage * F / (2 * max(1, Q)))))

        # Stride and offset schedules
        s = self._coprime_stride(F=F, base=self._BASE_STRIDE_DEFAULT)
        D = self._D_OFFSETS
        D2 = self._D2_OFFSETS

        # Pre-apply nothing; circuit starts in |0>^Q
        for b in range(B):
            ob = (11 * b) % F
            db = D[b % len(D)] % F
            db2 = D2[b % len(D2)] % F

            # 1) Linear uploads per qubit
            for q in range(Q):
                sigma = (ob + s * q) % F
                tau = (sigma + db) % F
                qml.RY(phi=self.alpha * float(x[sigma]), wires=q)
                qml.RZ(phi=self.beta * float(x[tau]), wires=q)

            # 2) Parity mixing around extra Z upload
            self._apply_parity_mixer()
            for q in range(Q):
                sigma = (ob + s * q) % F
                tau2 = (sigma + db2) % F
                qml.RZ(phi=self.beta * float(x[tau2]), wires=q)
            self._apply_parity_mixer_dagger()

            # 3) Diffusion sandwich H - CZ brickwork - H
            for q in range(Q):
                qml.Hadamard(wires=q)
            self._brickwork_cz(block_index=b)
            for q in range(Q):
                qml.Hadamard(wires=q)
