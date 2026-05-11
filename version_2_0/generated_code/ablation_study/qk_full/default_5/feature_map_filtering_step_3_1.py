import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class MSGDIMFeatureMap(BaseFeatureMap):
    """Multi-Scale Graph-Difference Interference Map (MS-GDIM).

    A qubit-count-agnostic, multi-layer, multi-scale feature map leveraging
    raw RY uploads, axis-twirled phase uploads from graph differences (D_s),
    Laplacians (L_s), and smoothed gradients, coupled with overlapping local
    and dilated entanglers and per-layer permutations.

    Args:
        n_qubits (int): Number of qubits.
        n_layers (int, optional): Number of encoding layers L. Defaults to 4.
        alpha_y (float, optional): Global scale for RY uploads. Defaults to np.pi.
        beta_base (float, optional): Base scale for phase uploads; per-scale
            factors are derived from this. Defaults to 0.6 * np.pi.
        layer_scale (float, optional): Gentle multiplicative layer scaling (>1).
            The l-th layer is scaled by (1 + 0.25*l) for diversity; this value
            controls the step size (0.25 derived from this). Defaults to 1.25.
        local_range (int, optional): Maximum local window radius for CZ
            entanglers (>=1). local_range=3 yields up to third-neighbor links,
            i.e., window size ~4. Defaults to 3.
        use_dilated (bool, optional): Whether to include dilated CZ chords per
            layer with steps cycling over {ceil(n/2), ceil(n/3)}. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        alpha_y: float = float(np.pi),
        beta_base: float = float(0.6 * np.pi),
        layer_scale: float = 1.25,
        local_range: int = 3,
        use_dilated: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.alpha_y: float = float(alpha_y)
        self.beta_base: float = float(beta_base)
        self.layer_scale: float = float(layer_scale)
        self.local_range: int = max(1, int(local_range))
        self.use_dilated: bool = bool(use_dilated)

        # fixed configuration
        self._input_dim: int = 80  # PCA-compressed input dimension
        self._scales: Tuple[int, int, int] = (1, 2, 4)

    # ----------------------------- helper utilities -----------------------------
    def _circ(self, i: int, mod: int) -> int:
        return int(i % mod)

    def _layer_multiplier(self, l: int) -> float:
        # gentle layer scaling: 1, 1.25, 1.5, ...
        # controlled by layer_scale (step parameter)
        # derive step as (layer_scale - 1.0)
        step = max(0.0, self.layer_scale - 1.0)
        return 1.0 + step * float(l)

    def _beta_for_scale(self, s: int) -> float:
        # emphasize larger stride a bit more; clipped to remain stable
        factor = 1.0 + 0.2 * float(s)
        return float(self.beta_base * factor)

    def _base_index(self, q: int, l: int) -> int:
        # spread wire coverage across 80 PCA features; layer-dependent offset
        d = self._input_dim
        n = self.n_qubits
        stride = max(1, d // max(1, n))
        offset = (5 * l) % d
        return self._circ(q * stride + offset, d)

    def _raw_row_value(self, q: int, l: int, x: np.ndarray) -> float:
        # L1-normalized row for raw RY: local triad or occasional DC row
        d = self._input_dim
        idx0 = self._base_index(q, l)
        i_m1 = self._circ(idx0 - 1, d)
        i_p1 = self._circ(idx0 + 1, d)

        # Use a simple scheduler: every k-th wire in layer uses a DC row
        # to preserve coarse structure coverage
        k = max(3, self.n_qubits // 3)
        if k > 0 and ((q + 2 * l) % k == 0):
            # DC row: uniform weights (L1-normalized already)
            return float(np.mean(x))

        # Local triad with L1-normalized weights
        w0, w1, w_1 = 0.45, 0.35, 0.20  # sum = 1.0
        return float(w0 * x[idx0] + w1 * x[i_p1] + w_1 * x[i_m1])

    def _diff_D(self, idx: int, s: int, x: np.ndarray) -> float:
        # forward difference with L1-normalized coefficients: (+1, -1) / 2
        d = self._input_dim
        a = x[self._circ(idx + s, d)]
        b = x[self._circ(idx, d)]
        return 0.5 * float(a - b)

    def _laplacian_L(self, idx: int, s: int, x: np.ndarray) -> float:
        # laplacian with L1-normalized coefficients: (1, -2, 1) / 4
        d = self._input_dim
        xm = x[self._circ(idx - s, d)]
        x0 = x[self._circ(idx, d)]
        xp = x[self._circ(idx + s, d)]
        return 0.25 * float(xm - 2.0 * x0 + xp)

    def _smooth_grad(self, idx: int, s: int, x: np.ndarray) -> float:
        # smoothed gradient: average of D_s at idx-1, idx, idx+1
        # unnormalized sum has 6 terms with abs coeff 1, normalize by 6
        d = self._input_dim
        acc = 0.0
        for k in (-1, 0, 1):
            a = x[self._circ(idx + k + s, d)]
            b = x[self._circ(idx + k, d)]
            acc += float(a - b)
        return acc / 6.0

    def _A_row_value(self, s: int, q: int, l: int, x: np.ndarray) -> float:
        # cycle per wire among D, L, and smoothed gradient rows
        idx = self._base_index(q, l)
        t = (q + l) % 3
        if t == 0:
            return self._diff_D(idx=idx, s=s, x=x)
        if t == 1:
            return self._laplacian_L(idx=idx, s=s, x=x)
        return self._smooth_grad(idx=idx, s=s, x=x)

    def _twirl_variant(self, s: int, q: int) -> str:
        # choose axis twirl so that Z-rotations become X or Y rotations
        # s=1: all H; s=2: all HS; s=4: alternating
        if s == 1:
            return "H"
        if s == 2:
            return "HS"
        # s == 4
        return "HS" if (q % 2 == 0) else "H"

    def _apply_axis_twirled_phase(self, phi: float, wire: int, variant: str) -> None:
        # Realize B^\dagger RZ(phi) B via explicit basis twirl
        if variant == "H":
            qml.Hadamard(wires=wire)
            qml.RZ(phi=phi, wires=wire)
            qml.Hadamard(wires=wire)
        elif variant == "HS":
            # B = H S (apply S then H), B^\dagger = S^\dagger H
            qml.S(wires=wire)
            qml.Hadamard(wires=wire)
            qml.RZ(phi=phi, wires=wire)
            qml.Hadamard(wires=wire)
            qml.adjoint(qml.S)(wires=wire)
        else:
            # fallback (should not occur)
            qml.RZ(phi=phi, wires=wire)

    def _entangle_local(self, l: int) -> None:
        n = self.n_qubits
        if n < 2:
            return
        # nearest and next-nearest neighbors
        for delta in (1, 2):
            for i in range(n):
                j = (i + delta) % n
                if i < j:
                    qml.CZ(wires=[i, j])
            if delta == 1:
                # close the ring edge once
                qml.CZ(wires=[n - 1, 0])
        # extend to third neighbor for overlapping windows (parity-thinned)
        if self.local_range >= 3 and n >= 4:
            delta = 3
            for i in range(n):
                if (i % 2) == (l % 2):
                    j = (i + delta) % n
                    if i < j:
                        qml.CZ(wires=[i, j])

    def _entangle_dilated(self, l: int) -> None:
        if not self.use_dilated:
            return
        n = self.n_qubits
        if n < 2:
            return
        step_choices = [math.ceil(n / 2), math.ceil(n / 3)]
        step = step_choices[l % len(step_choices)] % n
        if step == 0:
            return
        for i in range(n):
            j = (i + step) % n
            if i < j:
                qml.CZ(wires=[i, j])

    def _perm_for_layer(self, l: int) -> List[int]:
        n = self.n_qubits
        if n <= 1:
            return list(range(n))
        shift = (l + 1) % n
        rotated = [self._circ(i + shift, n) for i in range(n)]
        if (l % 2) == 0:
            return rotated
        return list(reversed(rotated))

    # ------------------------------- main circuit -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure 1D float array
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self._input_dim, "Input must have shape (80,)"

        n = self.n_qubits
        if n == 0:
            return

        for l in range(self.n_layers):
            layer_mult = self._layer_multiplier(l)

            # Raw RY uploads
            for q in range(n):
                val_raw = self._raw_row_value(q=q, l=l, x=x)
                phi_y = float(self.alpha_y * layer_mult * val_raw)
                qml.RY(phi=phi_y, wires=q)

            # Multi-scale, axis-twirled RZ uploads
            for s in self._scales:
                beta_s = self._beta_for_scale(s)
                for q in range(n):
                    val_s = self._A_row_value(s=s, q=q, l=l, x=x)
                    phi = float(beta_s * layer_mult * val_s)
                    variant = self._twirl_variant(s=s, q=q)
                    self._apply_axis_twirled_phase(phi=phi, wire=q, variant=variant)

            # Entanglers: overlapping local windows + dilated chords
            self._entangle_local(l=l)
            self._entangle_dilated(l=l)

            # Per-layer permutation to change receptive fields
            perm = self._perm_for_layer(l=l)
            if n >= 2:
                qml.Permute(permutation=perm, wires=list(range(n)))
