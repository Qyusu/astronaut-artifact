import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional
from math import pi


class CWHIPFeatureMap(BaseFeatureMap):
    """C-WHIP: Chirp‑Modulated Walsh–Hadamard Interference Phases feature map.

    Deterministic, non-trainable, qubit-count agnostic feature map implementing:
    - Walsh-like linear projections across 80 PCA features with balanced layer-wise chirps
    - Fixed multi-scale per-layer amplitude schedule
    - Optional two-axis (RZ/RY) encoding per qubit for isotropy
    - Light ZZ ring entangler with optional skip leg

    Args:
        n_qubits (int): Number of qubits (Q).
        use_second_axis (bool, optional): If True, apply a second linear projection via RY per qubit.
            Defaults to True.
        base_scale (float, optional): Base scale c controlling overall encoding strength. Defaults to 0.1.
        scale_cycle (Optional[List[float]], optional): Deterministic cycle of multiplicative factors for per-layer
            scales (c_l = base_scale * scale_cycle[l % len(scale_cycle)]). If None, uses [1.0, 1/sqrt(2), 0.5].
            Defaults to None.
        include_skip (bool, optional): If True, include a ZZ skip entangler with skip = floor(Q/2). Defaults to True.
        extra_layers (int, optional): Optional extra layers on top of coverage layers L = ceil(80/Q).
            Defaults to 0.

    Notes:
        - Input x must be a 1D array of length 80 with values in [0.0, 1.0].
        - Circuit has no trainable parameters and is deterministic given n_qubits and defaults.
    """

    # constants for the data dimension and fixed entangling phases
    _DIM: int = 80
    _ZETA_RING: float = pi / 4   # target e^{i zeta ZZ}
    _ZETA_SKIP: float = pi / 8   # half strength of ring

    def __init__(
        self,
        n_qubits: int,
        use_second_axis: bool = True,
        base_scale: float = 0.1,
        scale_cycle: Optional[List[float]] = None,
        include_skip: bool = True,
        extra_layers: int = 0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.use_second_axis: bool = bool(use_second_axis)
        self.base_scale: float = float(base_scale)
        self.scale_cycle: List[float] = (
            [1.0, 1.0 / np.sqrt(2.0), 0.5] if scale_cycle is None else list(scale_cycle)
        )
        self.include_skip: bool = bool(include_skip)
        self.extra_layers: int = int(extra_layers)

        # derived settings
        self._dim: int = self._DIM
        # coverage layers: ensure L * Q >= 80
        self.L: int = int(np.ceil(self._dim / max(1, self.n_qubits))) + max(0, self.extra_layers)

        # Precompute a deterministic Walsh-like ±1 matrix of shape (80, 80), normalized by sqrt(80)
        self._W: np.ndarray = self._build_walsh_like_matrix(self._dim)
        # Precompute balanced chirp sign patterns D^{(l)} for each layer (length 80)
        self._D_list: List[np.ndarray] = [self._balanced_chirp(l) for l in range(self.L)]
        # Precompute per-layer scales c_l according to a deterministic cycle
        self._c_list: List[float] = [self.base_scale * self.scale_cycle[l % len(self.scale_cycle)] for l in range(self.L)]

        # Precompute ZZ entangler angles for PennyLane's IsingZZ (exp(-i phi/2 Z⊗Z))
        # To approximate e^{i zeta ZZ}, set phi = -2*zeta
        self._phi_ring: float = -2.0 * self._ZETA_RING
        self._phi_skip: float = -2.0 * self._ZETA_SKIP

    # ----------------------- Internal helpers -----------------------
    def _hadamard_power_of_two(self, m: int) -> np.ndarray:
        """Build a Sylvester-type Hadamard matrix of order m=2^k with entries in {+1, -1}."""
        H = np.array([[1]], dtype=int)
        while H.shape[0] < m:
            H = np.block([[H, H], [H, -H]])
        return H

    def _build_walsh_like_matrix(self, dim: int) -> np.ndarray:
        """Construct a deterministic ±1 matrix of shape (dim, dim) using the top-left block
        of a larger Sylvester-Hadamard matrix of order >= dim, then normalize by sqrt(dim).
        """
        # nearest power-of-two >= dim
        m = 1
        while m < dim:
            m <<= 1
        H = self._hadamard_power_of_two(m)  # shape (m, m)
        W = H[:dim, :dim].astype(float)
        W /= np.sqrt(dim)
        return W  # shape (dim, dim)

    def _balanced_chirp(self, layer: int) -> np.ndarray:
        """Deterministic balanced ±1 chirp sequence of length 80 for a given layer index.
        Constructed from a quadratic phase with incommensurate coefficients, then balanced.
        """
        j = np.arange(self._dim, dtype=float)
        # Incommensurate coefficients; layer-dependent phase offset to reduce cross-layer coherence
        alpha = np.sqrt(2.0) - 1.0
        beta = np.sqrt(3.0) - 1.0
        gamma = (np.sqrt(5.0) - 1.0) / 2.0  # golden ratio fractional part
        phase = 2.0 * np.pi * (alpha * j + beta * (j * j) / (2.0 * self._dim) + gamma * (layer + 1))
        d = np.sign(np.cos(phase))
        # ensure no zeros (extremely unlikely); replace zeros with +1
        d[d == 0] = 1.0

        # balance to have equal +1 and -1 counts (dim is even)
        n_plus = int(np.sum(d > 0))
        target = self._dim // 2
        if n_plus != target:
            # flip signs of entries with smallest |cos(phase)| to achieve balance deterministically
            # compute flip count from +1 to -1 or vice versa
            delta = n_plus - target
            # indices sorted by ascending |cos| to minimally perturb structure
            order = np.argsort(np.abs(np.cos(phase)))
            if delta > 0:
                # too many +1: flip the first delta indices among those currently +1
                sel = [idx for idx in order if d[idx] > 0][:delta]
                d[sel] = -1.0
            else:
                # too many -1: flip the first |delta| indices among those currently -1
                sel = [idx for idx in order if d[idx] < 0][: (-delta)]
                d[sel] = 1.0
        return d.astype(float)

    def _row_index(self, layer: int, q: int) -> int:
        """Deterministic assignment of Walsh row index to (layer, qubit)."""
        return (layer * self.n_qubits + q) % self._dim

    def _row_index_perm(self, layer: int, q: int, base_idx: int) -> int:
        """Second-axis permutation: deterministic circular shift across rows to diversify projections."""
        shift = (layer + q + 1) % self._dim
        return (base_idx + shift) % self._dim

    # ----------------------- Circuit builder -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the C-WHIP feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        dim = self._dim

        # center data to zero mean in [−0.5, 0.5]
        x = np.asarray(x, dtype=float)
        x_c = x - 0.5

        # build L layers
        for l in range(self.L):
            # layer prelude: Hadamard on all qubits
            for q in range(Q):
                qml.Hadamard(wires=q)

            # layer-specific chirp and scale
            d_l = self._D_list[l]
            c_l = self._c_list[l]

            # single-qubit encodings (RZ and optional RY)
            for q in range(Q):
                r = self._row_index(l, q)
                w_row = self._W[r]  # shape (dim,)
                # base axis (RZ): theta = 2π c_l < w_row ⊙ d_l, x_c >
                theta_z = 2.0 * np.pi * c_l * float(np.dot(w_row * d_l, x_c))
                qml.RZ(phi=theta_z, wires=q)

                if self.use_second_axis:
                    r2 = self._row_index_perm(l, q, r)
                    w_row2 = self._W[r2]
                    theta_y = 2.0 * np.pi * c_l * float(np.dot(w_row2 * d_l, x_c))
                    qml.RY(phi=theta_y, wires=q)

            # entanglers: ZZ ring and optional skip leg
            for q in range(Q):
                q_next = (q + 1) % Q
                qml.IsingZZ(phi=self._phi_ring, wires=[q, q_next])
            if self.include_skip and Q > 2:
                skip = Q // 2
                for q in range(Q):
                    q_skip = (q + skip) % Q
                    qml.IsingZZ(phi=self._phi_skip, wires=[q, q_skip])

            # layer postlude: RX(pi/2) on all qubits
            for q in range(Q):
                qml.RX(phi=pi / 2.0, wires=q)
