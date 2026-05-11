import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class LPCLPFeatureMap(BaseFeatureMap):
    """Lite-PaM-Cycle+LatinPairs (LPC-LP) feature map.

    Per-block sequence:
        1) Diffusion sandwich D_b = H^{⊗Q} -> CZ_brick^{(b)} -> H^{⊗Q}
        2) Channel-1 upload (pi)
        3) RX micro-upload (pre-parity)
        4) Single parity injection via compute–uncompute with cyclic mixer (ring/butterfly/ladder)
        5) Channel-2 upload (incommensurate)

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of blocks (circuit depth). Defaults to 6.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 6) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks) if int(n_blocks) > 0 else 1

        # fixed design constants
        self._input_dim: int = 80
        self._pi: float = math.pi
        self._phi: float = (1.0 + math.sqrt(5.0)) / 2.0  # golden ratio
        self._gamma_rx: float = math.pi / math.sqrt(3.0)

        # strides for channels
        self._s1: int = 7   # channel-1
        self._s2: int = 9   # channel-2
        self._s3: int = 11  # RX micro-upload

        # Latin-pair strides
        self._sL1: int = 9
        self._sL2: int = 13

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q: int = self.n_qubits
        if Q <= 0:
            return
        dim: int = self._input_dim

        for b in range(self.n_blocks):
            # 1) Diffusion sandwich D_b
            for q in range(Q):
                qml.Hadamard(wires=q)
            self._cz_brickwork(block=b)
            for q in range(Q):
                qml.Hadamard(wires=q)

            # 2) Channel-1 (pi) upload: RY(pi*x[sigma]) then RZ(pi*x[tau])
            o_b = 11 * b
            for q in range(Q):
                sigma = (o_b + q * self._s1) % dim
                tau = (o_b + 23 + q * self._s1) % dim
                qml.RY(phi=self._pi * float(x[sigma]), wires=q)
                qml.RZ(phi=self._pi * float(x[tau]), wires=q)

            # 3) RX micro-upload (pre-parity), alternating placement
            # Q_rx^pre(b): q even if b odd; q odd if b even
            oo_b = 17 * b
            pre_parity = 1 if (b % 2 == 0) else 0
            for q in range(Q):
                if (q % 2) == pre_parity:
                    sigma3 = (oo_b + q * self._s3) % dim
                    qml.RX(phi=self._gamma_rx * float(x[sigma3]), wires=q)

            # 4) Single parity injection via compute–uncompute with cyclic mixer
            # Compute: U_M^{(b)}
            self._apply_mixer(block=b, inverse=False)

            # Middle Z rotations in the rotated frame
            # Latin-style pair indices and signs
            oL1_b = 13 * b + 5
            oL2_b = 19 * b + 7
            for q in range(Q):
                in_pair = (q % 3) == (b % 3)
                if in_pair:
                    i_idx = (oL1_b + q * self._sL1) % dim
                    j_idx = (oL2_b + q * self._sL2) % dim
                    r = (2 * b + q) % 4
                    if r == 0:
                        s1_sign, s2_sign = 1.0, 1.0
                    elif r == 1:
                        s1_sign, s2_sign = 1.0, -1.0
                    elif r == 2:
                        s1_sign, s2_sign = -1.0, 1.0
                    else:
                        s1_sign, s2_sign = -1.0, -1.0
                    theta = s1_sign * float(x[i_idx]) + s2_sign * float(x[j_idx])
                    qml.RZ(phi=self._pi * theta, wires=q)
                else:
                    tau2 = (o_b + 37 + q * self._s1) % dim
                    qml.RZ(phi=self._pi * float(x[tau2]), wires=q)

            # Uncompute: U_M^{(b)†}
            self._apply_mixer(block=b, inverse=True)

            # 5) Channel-2 (incommensurate) upload
            op_b = 13 * b
            for q in range(Q):
                sigma2 = (op_b + q * self._s2) % dim
                tau_p = (op_b + 41 + q * self._s2) % dim
                qml.RY(phi=(self._pi / math.sqrt(2.0)) * float(x[sigma2]), wires=q)
                qml.RZ(phi=(self._pi / self._phi) * float(x[tau_p]), wires=q)

    # -------------------- helpers --------------------
    def _cz_brickwork(self, block: int) -> None:
        """Apply CZ brickwork; alternate even/odd start; ring closure on odd blocks."""
        Q = self.n_qubits
        if Q <= 1:
            return
        start = 0 if (block % 2 == 0) else 1
        for i in range(start, Q - 1, 2):
            qml.CZ(wires=[i, i + 1])
        if (block % 2 == 1) and Q >= 2:
            qml.CZ(wires=[Q - 1, 0])

    def _apply_mixer(self, block: int, inverse: bool = False) -> None:
        """Apply cyclic mixer (ring -> butterfly -> ladder). Inverse uses reversed order."""
        pairs = self._mixer_pairs(block)
        if inverse:
            pairs = list(reversed(pairs))
        for ctrl, targ in pairs:
            if ctrl == targ:
                continue
            qml.CNOT(wires=[ctrl, targ])

    def _mixer_pairs(self, block: int) -> List[Tuple[int, int]]:
        """Return ordered list of (control, target) pairs for the mixer of a given block.
        kind cycles with block % 3: 0->ring, 1->butterfly, 2->ladder.
        """
        Q = self.n_qubits
        if Q <= 1:
            return []
        kind = block % 3
        pairs: List[Tuple[int, int]] = []

        if kind == 0:
            # Ring: disjoint nearest-neighbor CNOTs, parity alternates with block
            start = block % 2
            for i in range(start, Q - 1, 2):
                pairs.append((i, i + 1))

        elif kind == 1:
            # Butterfly: log-depth layers with stride 1,2,4,... and alternating control direction
            L = int(math.ceil(math.log2(Q)))
            for ell in range(L):
                stride = 1 << ell
                low_controls = ((block + ell) % 2 == 0)
                for i in range(0, Q - stride, 2 * stride):
                    for k in range(stride):
                        a = i + k
                        b = i + k + stride
                        if b < Q:
                            if low_controls:
                                pairs.append((a, b))
                            else:
                                pairs.append((b, a))
        else:
            # Ladder: sequential chain
            for i in range(Q - 1):
                pairs.append((i, i + 1))

        return pairs
