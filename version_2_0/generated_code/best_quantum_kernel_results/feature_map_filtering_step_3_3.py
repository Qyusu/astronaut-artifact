import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, sqrt, gcd
from typing import List


class ECRKFeatureMap(BaseFeatureMap):
    """ECRK: Echoed Cross-Resonance Kernel Map.

    Tri-axis linear-angle encoding followed by a two-round echoed CRX brickwork mixer
    per layer, a global Hadamard, and an optional coprime cyclic permutation between layers.
    Works with any number of qubits and any feature length.

    Args:
        n_qubits (int): number of qubits.
        passes (int, optional): repetition factor for the minimal number of upload layers. Default: 1.
        use_permutation (bool, optional): apply a co-prime cyclic permutation between layers. Default: True.
        permute_subset (bool, optional): if True and F < Q, permute only first F data wires. Default: True.
    """

    def __init__(
        self,
        n_qubits: int,
        passes: int = 1,
        use_permutation: bool = True,
        permute_subset: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.passes: int = max(1, int(passes))
        self.use_permutation: bool = bool(use_permutation)
        self.permute_subset: bool = bool(permute_subset)

        # Fixed encoding scales and echoed-CR parameters (chosen for strong expressivity)
        self._alpha: float = np.pi
        self._beta: float = np.pi / sqrt(2.0)
        self._delta: float = np.pi / sqrt(3.0)
        self._theta: float = np.pi / 4.0  # CRX angle
        self._phi: float = np.pi / 4.0    # target RZ in echo

    def _apply_echoed_crx_rounds(self) -> None:
        """Two-round echoed CRX brickwork with wrap-around on the second round."""
        Q = self.n_qubits
        if Q < 2:
            return
        # Round A: pairs (0,1), (2,3), ... (no wrap)
        for u in range(0, Q - 1, 2):
            v = u + 1
            qml.CRX(phi=self._theta, wires=[u, v])
            qml.RZ(phi=self._phi, wires=v)
            qml.CRX(phi=-self._theta, wires=[u, v])
        # Round B: pairs (1,2), (3,4), ... with wrap (Q-1,0)
        for u in range(1, Q, 2):
            v = (u + 1) % Q
            qml.CRX(phi=self._theta, wires=[u, v])
            qml.RZ(phi=self._phi, wires=v)
            qml.CRX(phi=-self._theta, wires=[u, v])

    def _apply_global_H(self) -> None:
        for j in range(self.n_qubits):
            qml.H(wires=j)

    def _apply_permutation(self, layer_idx_1b: int, F: int) -> None:
        if not self.use_permutation:
            return
        # Decide which wires to permute
        if self.permute_subset and F < self.n_qubits:
            W = F
            wires = list(range(F))
        else:
            W = self.n_qubits
            wires = list(range(self.n_qubits))
        if W < 2:
            return
        # choose a co-prime cyclic shift step
        step = layer_idx_1b % W
        if step == 0:
            step = 1
        tries = 0
        while gcd(step, W) != 1 and tries < W:
            step = (step + 1) % W
            if step == 0:
                step = 1
            tries += 1
        if gcd(step, W) != 1:
            return
        permutation = wires[-step:] + wires[:-step]
        qml.Permute(permutation=permutation, wires=wires)

    def feature_map(self, x: np.ndarray) -> None:
        """Create ECRK feature map circuit.

        The input x is a 1D array of length F (typically 80), with values scaled to [0, 1].

        Args:
            x (np.ndarray): input data shape is (F,).
        """
        x = np.asarray(x).ravel()
        F: int = int(x.shape[0])
        Q: int = self.n_qubits
        if Q <= 0:
            return

        L0: int = int(ceil(F / Q)) if F > 0 else 1
        L: int = self.passes * L0

        for l in range(1, L + 1):  # 1-based layer index
            # Determine which slice of features is uploaded in this layer
            l_in_pass = ((l - 1) % L0) + 1
            base = (l_in_pass - 1) * Q

            # Tri-axis data upload: Rz -> Rx -> Ry (angles linear in x)
            for j in range(Q):
                f_idx = base + j
                if 0 <= f_idx < F:
                    val = float(x[f_idx])
                    qml.RZ(phi=self._alpha * val, wires=j)
                    qml.RX(phi=self._beta * val, wires=j)
                    qml.RY(phi=self._delta * val, wires=j)

            # Echoed CRX brickwork mixer (two rounds)
            self._apply_echoed_crx_rounds()

            # Global Hadamards
            self._apply_global_H()

            # Between-layer permutation
            if l < L:
                self._apply_permutation(layer_idx_1b=l, F=F)
