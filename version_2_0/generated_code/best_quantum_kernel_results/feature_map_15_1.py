import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class ABInterleaveEC3PrePostStrict(BaseFeatureMap):
    """AB-Interleave-EC3-PrePost-Strict feature map.

    Implements an EC3-style, strictly linear data upload with AB interleaving of
    data-dependent entanglers and data-independent expanders, designed to be
    independent of the number of qubits and to scale dynamically.

    Key design:
    - Strict linearity in angles: theta_single(f) = kappa_f * c_axis * x_f;
      theta_pair(u,v) = gamma * (kappa_u x_u ± kappa_v x_v).
    - EC3 colors per layer: ZZ, ZX, XZ using H-sandwiched RZZ for ZX/XZ.
    - AB alternation: A-layers apply the mixer M before J(x); B-layers apply J(x) before M.
    - Data-independent mixer M uses CZ + ISWAP along deterministic expander pairs.
    - L = 2 * ceil(F / Q) layers, where F = len(x) and Q = n_qubits.

    Args:
        n_qubits (int): Number of qubits.
        gamma (float, optional): Pairwise encoding strength multiplier.
            Controls theta_pair magnitude. Defaults to 1.1.
        c_axis (float, optional): Single-qubit upload axis coefficient for RX.
            Controls theta_single magnitude. Defaults to np.pi.
        add_iswap (bool, optional): If True, include ISWAP gates in the mixer M. Defaults to True.
        add_cz (bool, optional): If True, include CZ gates in the mixer M. Defaults to True.
    """

    # Non-essential constants (fixed by design; not __init__ args)
    _KAPPA_MIN: float = 0.5
    _KAPPA_MAX: float = 3.0
    _GOLDEN: float = 0.6180339887498949
    _POST_SHIFT: float = 0.295

    def __init__(
        self,
        n_qubits: int,
        gamma: float = 1.1,
        c_axis: float = np.pi,
        add_iswap: bool = True,
        add_cz: bool = True,
    ) -> None:
        super().__init__(platform=PENNYLANE_PLATFORM, n_qubits=n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.gamma: float = float(gamma)
        self.c_axis: float = float(c_axis)
        self.add_iswap: bool = bool(add_iswap)
        self.add_cz: bool = bool(add_cz)

    # ---------------------------
    # Internal utilities
    # ---------------------------
    def _feature_index(self, layer: int, q: int, F: int) -> int:
        """Deterministic mapping from (layer, qubit) -> feature index.
        Ensures near-uniform coverage with exactly L = 2*ceil(F/Q) layers.
        """
        return (layer * self.n_qubits + q) % F

    def _kappa_vector(self, x: np.ndarray) -> np.ndarray:
        """Deterministic per-feature scaling. With normalized PCA inputs in [0,1],
        use unity scales clipped to fixed design bounds to enforce strict linearity.
        """
        F = int(x.shape[0])
        kappa = np.ones(F, dtype=float)
        return np.clip(kappa, a_min=self._KAPPA_MIN, a_max=self._KAPPA_MAX)

    def _expander_pairs(self, step: int) -> List[Tuple[int, int]]:
        """Build a set of undirected pairs with a circulant step for expander/mixer layers.
        Produces ~Q edges with linear gate count.
        """
        Q = self.n_qubits
        if Q <= 1:
            return []
        seen = set()
        pairs: List[Tuple[int, int]] = []
        for u in range(Q):
            v = (u + step) % Q
            edge = (min(u, v), max(u, v))
            if edge in seen:
                continue
            seen.add(edge)
            pairs.append((u, v))
        return pairs

    def _apply_mixer_layer(self, step: int) -> None:
        """Data-independent mixer M: CZ + ISWAP on expander pairs.
        The combination CZ + XY(pi/2) (ISWAP) is the baseline mixer.
        """
        pairs = self._expander_pairs(step=step)
        for (u, v) in pairs:
            if self.add_cz:
                qml.CZ(wires=[u, v])
            if self.add_iswap:
                qml.ISWAP(wires=[u, v])

    def _apply_ec3_layer(
        self,
        layer: int,
        x: np.ndarray,
        kappa: np.ndarray,
        color: int,
    ) -> None:
        """Apply one EC3 entangling layer J(x) with tri-color pairwise gates.

        color 0 -> ZZ edges (RZZ)
        color 1 -> ZX edges (H on v sandwich)
        color 2 -> XZ edges (H on u sandwich)
        """
        Q = self.n_qubits
        if Q <= 1:
            return

        # Alternate circulant steps for broader partner diversity
        step = 1 if (layer % 2 == 0 or Q < 4) else 3 % Q
        if step == 0:
            step = 1

        pairs = self._expander_pairs(step=step)
        F = int(x.shape[0])
        g = float(self.gamma)

        for idx, (u, v) in enumerate(pairs):
            fu = self._feature_index(layer=layer, q=u, F=F)
            fv = self._feature_index(layer=layer, q=v, F=F)
            s1 = float(kappa[fu]) * float(x[fu])
            s2 = float(kappa[fv]) * float(x[fv])
            sign = -1.0 if ((layer + idx) % 2 == 1) else 1.0
            phi = g * (s1 + sign * s2)

            if color == 0:
                # ZZ color
                qml.IsingZZ(phi=phi, wires=[u, v])
            elif color == 1:
                # ZX color via H-sandwiched ZZ on target v
                qml.Hadamard(wires=v)
                qml.IsingZZ(phi=phi, wires=[u, v])
                qml.Hadamard(wires=v)
            else:
                # XZ color via H-sandwiched ZZ on control u
                qml.Hadamard(wires=u)
                qml.IsingZZ(phi=phi, wires=[u, v])
                qml.Hadamard(wires=u)

    # ---------------------------
    # Public API
    # ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,). Values are normalized to [0, 1].
        """
        Q = self.n_qubits
        F = int(x.shape[0])
        if Q <= 0:
            return

        # Per-feature scales (deterministic, fixed for normalized inputs)
        kappa = self._kappa_vector(x=x)

        # Number of EC3 layers as specified: L = 2 * ceil(F / Q)
        L = 2 * int(np.ceil(F / float(Q)))

        # Pre: data-independent Z plates to break symmetry
        for q in range(Q):
            angle = 2.0 * np.pi * (((q + 1) * self._GOLDEN) % 1.0)
            qml.RZ(phi=float(angle), wires=q)

        # Pre: single-qubit linear data upload on RX
        for q in range(Q):
            f = self._feature_index(layer=0, q=q, F=F)
            theta = float(kappa[f]) * float(self.c_axis) * float(x[f])
            qml.RX(phi=theta, wires=q)

        # Interleaved EC3 + Mixer layers with tri-color cycling
        for l in range(L):
            color = l % 3  # 0: ZZ, 1: ZX, 2: XZ
            if (l % 2) == 0:
                # A: M then J
                step_m = 1 if (l % 4 < 2 or Q < 4) else 2
                self._apply_mixer_layer(step=step_m)
                self._apply_ec3_layer(layer=l, x=x, kappa=kappa, color=color)
            else:
                # B: J then M
                self._apply_ec3_layer(layer=l, x=x, kappa=kappa, color=color)
                step_m = 1 if (l % 4 < 2 or Q < 4) else 2
                self._apply_mixer_layer(step=step_m)

        # Post: light re-upload and Z plates
        for q in range(Q):
            f = self._feature_index(layer=L, q=q, F=F)
            theta = 0.5 * float(kappa[f]) * float(self.c_axis) * float(x[f])
            qml.RX(phi=theta, wires=q)

        for q in range(Q):
            angle = 2.0 * np.pi * ((((q + 1) * self._GOLDEN) + self._POST_SHIFT) % 1.0)
            qml.RZ(phi=float(angle), wires=q)

        # No measurements here; feature maps prepare the state only.
        return None
