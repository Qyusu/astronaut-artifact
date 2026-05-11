import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional
import math


class CSCRAMFeatureMap(BaseFeatureMap):
    """C-SCRAM (operational): Clifford-Scrambled Reuploading Diffuser with combinatorial coverage.

    Circuit per block b:
      U_b = C_b E_b C_b^\dagger [ prod_q RZ(beta * x_{tau_b(q)}) RY(alpha * x_{sigma_b(q)}) ]

    Defaults tuned for Q=10, F=80:
      - alpha = beta = pi
      - stride s = 7 (adjusted to be coprime to F)
      - coverage_target C = 2 -> B_min = ceil(C*F/(2Q)) blocks
      - d_b cycling in {13,17,19,23}

    Args:
        n_qubits (int): number of qubits Q
        coverage_target (int, optional): target coverage multiplier C. Defaults to 2.
        user_blocks (Optional[int], optional): force number of blocks B >= B_min. Defaults to None.
        alpha (Optional[float], optional): scale for RY uploads. Defaults to np.pi.
        beta (Optional[float], optional): scale for RZ uploads. Defaults to np.pi.
        s_stride (Optional[int], optional): stride s for sigma mapping; made coprime to F. Defaults to 7.
        ring_closure (bool, optional): enable ring-closure in odd brickwork layers. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        coverage_target: int = 2,
        user_blocks: Optional[int] = None,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        s_stride: Optional[int] = None,
        ring_closure: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.coverage_target: int = max(1, int(coverage_target))
        self.user_blocks: Optional[int] = int(user_blocks) if user_blocks is not None else None
        self.alpha: float = float(alpha) if alpha is not None else float(np.pi)
        self.beta: float = float(beta) if beta is not None else float(np.pi)
        self.s_stride: int = int(s_stride) if s_stride is not None else 7
        self.ring_closure: bool = bool(ring_closure)

    # ========================= helpers ========================= #
    @staticmethod
    def _coprime_stride(s: int, F: int) -> int:
        s = int(s) % F if F > 0 else int(s)
        if F <= 1:
            return 1
        if s == 0:
            s = 1
        if math.gcd(s, F) == 1:
            return s
        for t in range(2, 2 * F + 5):
            cand = (s + t) % F
            if cand == 0:
                cand = 1
            if math.gcd(cand, F) == 1:
                return cand
        return 1

    def _cz_brickwork(self, b: int) -> None:
        Q = self.n_qubits
        if Q < 2:
            return
        start = b % 2
        if start == 0:
            # (0,1), (2,3), ...
            last = Q - 1 if (Q % 2 == 1) else Q
            for i in range(0, last, 2):
                j = (i + 1) % Q
                if i != j:
                    qml.CZ(wires=[i, j])
        else:
            # (1,2), (3,4), ... plus optional ring closure
            last = Q - 1 if (Q % 2 == 0) else Q
            for i in range(1, last, 2):
                j = (i + 1) % Q
                if i != j:
                    qml.CZ(wires=[i, j])
            if self.ring_closure and Q > 2:
                qml.CZ(wires=[Q - 1, 0])

    def _apply_scrambler(self, b: int) -> None:
        # C_{b mod 4} family using PhaseShift for S/S^\dagger
        Q = self.n_qubits
        p = b % 4
        if p == 0:
            for w in range(Q):
                qml.Hadamard(wires=w)
        elif p == 1:
            for w in range(Q):
                qml.PhaseShift(phi=np.pi / 2.0, wires=w)
                qml.Hadamard(wires=w)
        elif p == 2:
            # P_even SWAPs: (0,1), (2,3), ...
            for i in range(0, Q - 1, 2):
                qml.SWAP(wires=[i, i + 1])
            # (SH)_odd, H_even
            for w in range(Q):
                if (w % 2) == 0:
                    qml.Hadamard(wires=w)
                else:
                    qml.PhaseShift(phi=np.pi / 2.0, wires=w)
                    qml.Hadamard(wires=w)
        else:
            # P_odd SWAPs: (1,2), (3,4), ...
            for i in range(1, Q - 1, 2):
                qml.SWAP(wires=[i, i + 1])
            # (S^\dagger H)_even, H_odd
            for w in range(Q):
                if (w % 2) == 0:
                    qml.PhaseShift(phi=-np.pi / 2.0, wires=w)
                    qml.Hadamard(wires=w)
                else:
                    qml.Hadamard(wires=w)

    # ========================= feature map ========================= #
    def feature_map(self, x: np.ndarray) -> None:
        """Create the C-SCRAM feature map circuit.

        Args:
            x (np.ndarray): input data shape (F,), typically F=80 after PCA, values in [0,1].
        """
        x = np.asarray(x, dtype=float).ravel()
        F = x.size
        Q = self.n_qubits
        if F == 0 or Q <= 0:
            return

        # deterministic schedules
        s = self._coprime_stride(self.s_stride, F)
        d_choices = [13, 17, 19, 23]

        # blocks from coverage target: per block encodes 2Q features (RY,RZ)
        B_min = int(math.ceil(self.coverage_target * F / (2.0 * Q)))
        B = max(B_min, self.user_blocks) if self.user_blocks is not None else B_min
        B = max(1, B)

        # main loop over blocks
        for b in range(B):
            o_b = (11 * b) % F
            d_b = d_choices[b % len(d_choices)] % F

            # uploads: for each wire q, apply RZ then RY with scheduled features
            for q in range(Q):
                idx_sigma = (o_b + s * q) % F
                idx_tau = (idx_sigma + d_b) % F
                # RZ(beta * x_tau) then RY(alpha * x_sigma)
                qml.RZ(phi=self.beta * float(x[idx_tau]), wires=q)
                qml.RY(phi=self.alpha * float(x[idx_sigma]), wires=q)

            # Clifford scrambler C_b
            def _Cb() -> None:
                self._apply_scrambler(b)

            _Cb()

            # brickwork entangler
            self._cz_brickwork(b=b)

            # C_b^\dagger (uncompute)
            qml.adjoint(_Cb)()
