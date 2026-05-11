import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, ceil
from typing import List, Tuple


class CSCRAMFeatureMap(BaseFeatureMap):
    """C-SCRAM: Clifford-Scrambled Reuploading Diffuser feature map.

    Design: linear RY/RZ uploads with deterministic reuploading, followed by a
    block-dependent Clifford scrambler around a brickwork CZ entangler: C_b E_b C_b†.

    Args:
        n_qubits (int): number of qubits
        coverage (float, optional): coverage multiplier C; number of blocks B = ceil(C * F / (2Q)). Defaults to 2.0.
        alpha (float, optional): scale for RY angles. Defaults to np.pi.
        beta (float, optional): scale for RZ angles. Defaults to np.pi.
    """

    # Fixed, data-independent scheduling constants
    _BASE_STRIDE_DEFAULT: int = 7
    _D_OFFSETS: Tuple[int, ...] = (13, 17, 19, 23)

    def __init__(self, n_qubits: int, coverage: float = 2.0, alpha: float = np.pi, beta: float = np.pi) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.coverage: float = float(coverage)
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)

    # ------------- Internal utilities -------------
    def _coprime_stride(self, F: int, base: int) -> int:
        """Choose a stride coprime to feature dimension F, starting from base."""
        s = max(1, int(base))
        if s % 2 == 0:
            s += 1
        while gcd(s, F) != 1:
            s += 2
        return s

    def _apply_scrambler(self, block_index: int) -> None:
        """Apply C_b according to b mod 4 schedule.
        C0 = H^⊗Q
        C1 = (S H)^⊗Q (H then S on all wires)
        C2 = P_even · (SH on odd wires, H on even wires)
        C3 = P_odd  · (S†H on even wires, H on odd wires)
        """
        Q = self.n_qubits
        mode = block_index % 4

        if mode == 0:
            for q in range(Q):
                qml.Hadamard(wires=q)

        elif mode == 1:
            for q in range(Q):
                qml.Hadamard(wires=q)
                qml.S(wires=q)

        elif mode == 2:
            # Local layer
            for q in range(Q):
                qml.Hadamard(wires=q)
                if q % 2 == 1:  # odd wires get S after H
                    qml.S(wires=q)
            # P_even = SWAP(0,1) SWAP(2,3) ...
            for i in range(0, Q - 1, 2):
                qml.SWAP(wires=[i, i + 1])

        else:  # mode == 3
            # Local layer
            for q in range(Q):
                qml.Hadamard(wires=q)
                if q % 2 == 0:  # even wires get S† after H
                    qml.adjoint(qml.S)(wires=q)
            # P_odd = SWAP(1,2) SWAP(3,4) ... plus ring closure if Q even
            for i in range(1, Q - 1, 2):
                qml.SWAP(wires=[i, i + 1])
            if Q % 2 == 0 and Q >= 2:
                qml.SWAP(wires=[Q - 1, 0])

    def _brickwork_cz(self, block_index: int) -> None:
        """Apply brickwork CZ entangler with alternating orientation and ring closure when Q is even on odd blocks."""
        Q = self.n_qubits
        if Q < 2:
            return
        if block_index % 2 == 0:
            pairs = [(i, i + 1) for i in range(0, Q - 1, 2)]
        else:
            pairs = [(i, i + 1) for i in range(1, Q - 1, 2)]
            if Q % 2 == 0:
                pairs.append((Q - 1, 0))
        for i, j in pairs:
            qml.CZ(wires=[i, j])

    # ------------- Main feature map -------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the C-SCRAM feature map.

        Args:
            x (np.ndarray): input data, shape (F,), typically F=80, values in [0,1].
        """
        Q = self.n_qubits
        F = int(x.shape[0])
        B = max(1, int(ceil(self.coverage * F / (2 * max(1, Q)))))

        s = self._coprime_stride(F=F, base=self._BASE_STRIDE_DEFAULT)
        D = self._D_OFFSETS

        for b in range(B):
            ob = (11 * b) % F
            db = D[b % len(D)] % F

            # Linear uploads: RY then RZ per qubit
            for q in range(Q):
                sigma = (ob + s * q) % F
                tau = (sigma + db) % F
                qml.RY(phi=self.alpha * float(x[sigma]), wires=q)
                qml.RZ(phi=self.beta * float(x[tau]), wires=q)

            # Clifford-scrambled diffuser: C_b E_b C_b†
            self._apply_scrambler(block_index=b)
            self._brickwork_cz(block_index=b)
            qml.adjoint(self._apply_scrambler)(block_index=b)
