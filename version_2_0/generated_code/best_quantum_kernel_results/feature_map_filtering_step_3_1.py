import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, gcd, sqrt
from typing import List


class QSuperFusionFeatureMap(BaseFeatureMap):
    """Q-SUPER Fusion (QSF): Alternating Expanders with Tri-Axis Re-upload and Clifford-T Scrambling.

    This feature map implements a two-pass, axis-diverse data re-upload scheme with alternating
    entanglers (circulant-expander CZ and Ising-XY brickwork), interleaved with data-independent
    Clifford/T scramblers and global Hadamards. It is designed to be device/topology agnostic and
    scalable with any number of qubits.

    Args:
        n_qubits (int): number of qubits
        expander_degree (int, optional): degree of the circulant expander (odd layers). Typical values 3 or 4. Default: 3.
        xy_phi (float, optional): phase parameter for IsingXY entangler on even layers. Default: -np.pi (iSWAP family).
        two_pass (bool, optional): if True, encodes each feature twice with different axes/scales. Default: True.
        use_permutation (bool, optional): if True, applies co-prime cyclic qml.Permute between layers. Default: True.
        permute_subset (bool, optional): if True and len(x) < n_qubits, permute only the first len(x) wires. Default: True.

    Example:
        fm = QSuperFusionFeatureMap(n_qubits=10)
    """

    def __init__(
        self,
        n_qubits: int,
        expander_degree: int = 3,
        xy_phi: float = -np.pi,
        two_pass: bool = True,
        use_permutation: bool = True,
        permute_subset: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.expander_degree: int = int(expander_degree) if expander_degree in (3, 4) else 3
        self.xy_phi: float = float(xy_phi)
        self.two_pass: bool = bool(two_pass)
        self.use_permutation: bool = bool(use_permutation)
        self.permute_subset: bool = bool(permute_subset)

        # fixed encoding scales (as per idea)
        self._alpha_A: float = np.pi / 2.0
        self._beta_A: float = np.pi
        self._alpha_B: float = np.pi / sqrt(2.0)
        self._beta_B: float = np.pi / sqrt(3.0)

    def _circulant_steps(self, q: int, degree: int) -> List[int]:
        """Compute step sizes for a degree-d circulant expander on q nodes.
        We pick the smallest positive steps co-prime with q and not equal to q/2.
        """
        steps: List[int] = []
        s = 1
        while len(steps) < min(degree, max(1, q - 1)):
            if s < q and gcd(s, q) == 1 and (q % 2 == 1 or s != q // 2):
                steps.append(s)
            s += 1
            if s >= q:
                # wrap search if necessary
                s = 1
                # if q==1, break
                if q <= 1:
                    break
            # Avoid infinite loop in pathological cases
            if len(steps) >= q - 1:
                break
        return steps

    def _apply_expander_cz(self) -> None:
        """Odd-layer entangler: circulant expander of CZ gates, then Hadamards applied later by caller."""
        q = self.n_qubits
        if q < 2:
            return
        steps = self._circulant_steps(q=q, degree=self.expander_degree)
        for i in range(q):
            for s in steps:
                j = (i + s) % q
                if j == i:
                    continue
                qml.CZ(wires=[i, j])

    def _apply_xy_brickwork(self) -> None:
        """Even-layer entangler: two disjoint matchings of IsingXY with phase self.xy_phi."""
        q = self.n_qubits
        if q < 2:
            return
        # Matching A: (0,1), (2,3), ...
        for u in range(0, q - 1, 2):
            qml.IsingXY(phi=self.xy_phi, wires=[u, u + 1])
        # Matching B: (1,2), (3,4), ... (no wrap-around to keep matchings disjoint)
        for u in range(1, q - 1, 2):
            qml.IsingXY(phi=self.xy_phi, wires=[u, u + 1])

    def _apply_scramblers(self, layer_idx_1b: int) -> None:
        """Fixed Clifford/T scramblers after upload, before entanglers."""
        for j in range(self.n_qubits):
            if (j + layer_idx_1b) % 3 == 0:
                qml.S(wires=j)
            elif (j + 2 * layer_idx_1b) % 5 == 0:
                qml.T(wires=j)
            # else: identity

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
        # co-prime cyclic shift step per layer
        step = layer_idx_1b % W
        if step == 0:
            step = 1
        # ensure gcd(step, W) == 1
        tries = 0
        while gcd(step, W) != 1 and tries < W:
            step = (step + 1) % W
            if step == 0:
                step = 1
            tries += 1
        if step % W == 0:
            return
        # right rotation by 'step'
        permutation = wires[-step:] + wires[:-step]
        qml.Permute(permutation=permutation, wires=wires)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the QSF feature map.

        The input data x is assumed to be shape (F,), with F typically 80 (PCA-compressed MNIST).
        This circuit supports any number of qubits and feature length.

        Args:
            x (np.ndarray): input data, normalized to [0, 1].
        """
        # Safety: ensure 1D array
        x = np.asarray(x).ravel()
        F: int = int(x.shape[0])
        Q: int = self.n_qubits
        if Q <= 0:
            return

        L0: int = int(ceil(F / Q)) if F > 0 else 1
        L: int = 2 * L0 if self.two_pass else L0

        for l in range(1, L + 1):  # 1-based layer index
            # Upload layer E_l(x)
            if l <= L0:  # Pass A
                base = (l - 1) * Q
                for j in range(Q):
                    idx = base + j
                    if 0 <= idx < F:
                        val = float(x[idx])
                        qml.RX(phi=self._alpha_A * val, wires=j)
                        qml.RZ(phi=self._beta_A * val, wires=j)
            else:  # Pass B
                lB = l - L0
                base = (lB - 1) * Q
                for j in range(Q):
                    idx = base + j
                    if 0 <= idx < F:
                        val = float(x[idx])
                        qml.RY(phi=self._alpha_B * val, wires=j)
                        qml.RZ(phi=self._beta_B * val, wires=j)

            # Scramblers D_l
            self._apply_scramblers(layer_idx_1b=l)

            # Entangler M_l
            if l % 2 == 1:
                self._apply_expander_cz()
            else:
                self._apply_xy_brickwork()

            # Global H
            self._apply_global_H()

            # Between-layer permutation (except after the final layer)
            if l < L:
                self._apply_permutation(layer_idx_1b=l, F=F)
