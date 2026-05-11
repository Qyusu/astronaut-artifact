import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Optional, Sequence, List, Tuple


class TWIRLFeatureMap(BaseFeatureMap):
    """TWiRL: Twirled Orthogonal-Transform WHIP (Ancilla-Free Symmetry Averaging)

    Layerwise twirling via K orthogonal transforms in feature space with forward+echo
    blocks. Each layer injects dual-axis linear encodings (RZ, RY) using Walsh rows,
    followed by a fixed entangler E (ring + sparse chords). All constructions are
    deterministic and scale with any number of qubits.

    Args:
        n_qubits (int): number of qubits
        layers (Optional[int], optional): encoding-entangler layers per block. If None,
            set to ceil(80 / (2 * n_qubits)). Defaults to None.
        blocks (int, optional): number of twirl blocks K. Each block is followed by an echo
            of reversed layers with sign-flipped encodings using the transpose transform.
            Defaults to 2.
        center_input (bool, optional): center inputs by 0.5 to reduce DC bias. Defaults to True.
        scale_cycle_s (Optional[Sequence[float]], optional): cycle for Z-axis scales s_l (in 2π s_l).
            Defaults to (1.0, 0.5, 2.0).
        scale_cycle_t (Optional[Sequence[float]], optional): cycle for Y-axis scales t_l (in π t_l).
            Defaults to (1.0, 2.0, 0.5).
        givens_alpha0 (float, optional): base angle (radians) of paired Givens rotations used in
            the orthogonal transforms. Effective angle in block k is (k+1)*givens_alpha0.
            Defaults to 0.18.
        chord_distances (Optional[Sequence[int]], optional): distances used in the entangler graph.
            Defaults to (1, 2, 3) meaning ring + chords at distances 2 and 3.
        zeta_d1 (float, optional): base ZZ strength for distance 1 edges (ring). Defaults to π/6.
        zeta_d2 (float, optional): ZZ strength for distance 2 edges. Defaults to π/9.
        zeta_d3 (float, optional): ZZ strength for distance 3 edges. Defaults to π/12.
    """

    _INPUT_DIM: int = 80

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        blocks: int = 2,
        center_input: bool = True,
        scale_cycle_s: Optional[Sequence[float]] = None,
        scale_cycle_t: Optional[Sequence[float]] = None,
        givens_alpha0: float = 0.18,
        chord_distances: Optional[Sequence[int]] = None,
        zeta_d1: float = float(np.pi / 6.0),
        zeta_d2: float = float(np.pi / 9.0),
        zeta_d3: float = float(np.pi / 12.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.input_dim: int = TWIRLFeatureMap._INPUT_DIM

        if layers is None:
            self.layers: int = int(math.ceil(self.input_dim / (2 * max(1, n_qubits))))
        else:
            self.layers: int = int(layers)

        self.blocks: int = int(blocks)
        self.center_input: bool = bool(center_input)

        self.scale_cycle_s: Sequence[float] = (
            (1.0, 0.5, 2.0) if scale_cycle_s is None else tuple(scale_cycle_s)
        )
        self.scale_cycle_t: Sequence[float] = (
            (1.0, 2.0, 0.5) if scale_cycle_t is None else tuple(scale_cycle_t)
        )

        self.givens_alpha0: float = float(givens_alpha0)

        self.chord_distances: Sequence[int] = (
            (1, 2, 3) if chord_distances is None else tuple(int(d) for d in chord_distances)
        )
        # map provided zetas to ordered distances; fill with last value if more distances are supplied
        zetas_default = [float(zeta_d1), float(zeta_d2), float(zeta_d3)]
        self._distance_phis: List[Tuple[int, float]] = []  # (distance, phi)
        for i, d in enumerate(self.chord_distances):
            zeta = zetas_default[min(i, len(zetas_default) - 1)]
            phi = 2.0 * zeta  # IsingZZ(phi) = exp(-i phi/2 ZZ) matches e^{i zeta ZZ} with phi=2*zeta
            self._distance_phis.append((int(d), float(phi)))

        # precomputations
        self._prepare_layer_scales()
        self._build_codebooks()
        self._prepare_entangler()

    # -------------------- utilities --------------------
    @staticmethod
    def _next_power_of_two(n: int) -> int:
        p = 1
        while p < n:
            p <<= 1
        return p

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        if n == 1:
            return np.array([[1.0]], dtype=float)
        if n & (n - 1) != 0:
            raise ValueError("Hadamard size must be a power of two.")
        H = np.array([[1.0]], dtype=float)
        m = 1
        while m < n:
            H = np.block([[H, H], [H, -H]])
            m <<= 1
        return H

    def _prepare_layer_scales(self) -> None:
        L = self.layers
        sc_s = list(self.scale_cycle_s)
        sc_t = list(self.scale_cycle_t)
        self._s_layers: List[float] = [float(sc_s[l % len(sc_s)]) for l in range(L)]
        self._t_layers: List[float] = [float(sc_t[l % len(sc_t)]) for l in range(L)]

    def _build_codebooks(self) -> None:
        """Build Walsh-derived codebooks W and V for all blocks and layers.
        Shapes: (blocks, layers * n_qubits, input_dim).
        """
        Q = self.n_qubits
        L = self.layers
        K = self.blocks
        D = self.input_dim

        HN = TWIRLFeatureMap._next_power_of_two(D)
        H = TWIRLFeatureMap._hadamard(HN)
        norm = math.sqrt(float(D))
        cols = slice(0, D)

        rows_per_block = L * Q
        self.W_rows: np.ndarray = np.zeros((K, rows_per_block, D), dtype=float)
        self.V_rows: np.ndarray = np.zeros((K, rows_per_block, D), dtype=float)

        for k in range(K):
            start_W = (k * rows_per_block) % HN
            idx_W = (start_W + np.arange(rows_per_block)) % HN
            start_V = (start_W + HN // 4) % HN  # phase-shifted selection for V
            idx_V = (start_V + np.arange(rows_per_block)) % HN

            self.W_rows[k] = (H[idx_W][:, cols] / norm).astype(float)
            self.V_rows[k] = (H[idx_V][:, cols] / norm).astype(float)

    def _prepare_entangler(self) -> None:
        """Precompute unique wire pairs for entangler distances and their strengths."""
        Q = self.n_qubits
        pairs_per_dist: List[Tuple[int, List[Tuple[int, int]]]] = []
        for d, phi in self._distance_phis:
            seen = set()
            plist: List[Tuple[int, int]] = []
            if Q >= 2 and d % Q != 0:
                for q in range(Q):
                    t = (q + d) % Q
                    a, b = (q, t) if q < t else (t, q)
                    if a != b and (a, b) not in seen:
                        seen.add((a, b))
                        plist.append((a, b))
            pairs_per_dist.append((d, plist))
        self._pairs_per_dist = pairs_per_dist

    # --------- orthogonal transform application (no full matrices stored) ---------
    def _apply_transform(self, x: np.ndarray, block_index: int, echo: bool) -> np.ndarray:
        """Apply the k-th orthogonal transform (forward or its transpose) to a vector x.
        Constructed as a composition of a permutation (circular shift) and paired Givens
        rotations over adjacent indices. This is deterministic and O(D).
        """
        D = self.input_dim
        k = int(block_index)

        # permutation: circular shift by s = k (orthogonal)
        s = k % D
        x_t = np.roll(x, shift=(-s if echo else s))

        # paired Givens rotations with angle (k+1)*alpha0; inverse uses -angle
        angle = float(self.givens_alpha0 * (k + 1))
        if echo:
            angle = -angle
        c = math.cos(angle)
        sgn = math.sin(angle)

        # start offset alternates per block to diversify pairings
        start = k % 2
        # apply rotations on pairs (i, i+1 mod D)
        # use a copy to avoid in-place interference when i+1 wraps to 0
        y = x_t.copy()
        for i in range(start, D + start, 2):
            a = i % D
            b = (i + 1) % D
            xa, xb = y[a], y[b]
            # [c -s; s c] acting on [xa, xb]
            y[a] = c * xa - sgn * xb
            y[b] = sgn * xa + c * xb
        return y

    # ---------------------- circuit ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the TWiRL feature map circuit.
        The input data is a sample reduced to 80 PCA features.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        L = self.layers
        K = self.blocks
        D = self.input_dim

        # preprocess input
        if self.center_input:
            x_proc = (x[:D] - 0.5).astype(float)
        else:
            x_proc = x[:D].astype(float)

        rows_per_block = L * Q

        for k in range(K):
            # forward block: H^{\otimes Q} then L layers
            for q in range(Q):
                qml.Hadamard(wires=q)

            x_fwd = self._apply_transform(x=x_proc, block_index=k, echo=False)
            s_layers = self._s_layers
            t_layers = self._t_layers

            for l in range(L):
                # dual-axis linear encodings using transformed input
                for q in range(Q):
                    idx = l * Q + q
                    wz = float(np.dot(self.W_rows[k, idx], x_fwd))
                    vy = float(np.dot(self.V_rows[k, idx], x_fwd))
                    theta_z = 2.0 * np.pi * s_layers[l] * wz
                    theta_y = np.pi * t_layers[l] * vy
                    qml.RZ(phi=theta_z, wires=q)
                    qml.RY(phi=theta_y, wires=q)

                # entangler E: ring + chords
                for (d, pairs), (_, phi) in zip(self._pairs_per_dist, self._distance_phis):
                    for (a, b) in pairs:
                        qml.IsingZZ(phi=phi, wires=[a, b])

            # echo block: H^{\otimes Q} then reversed layers with sign-flipped angles
            for q in range(Q):
                qml.Hadamard(wires=q)

            x_echo = self._apply_transform(x=x_proc, block_index=k, echo=True)

            for l in reversed(range(L)):
                for q in range(Q):
                    idx = l * Q + q
                    wz = float(np.dot(self.W_rows[k, idx], x_echo))
                    vy = float(np.dot(self.V_rows[k, idx], x_echo))
                    theta_z = -2.0 * np.pi * self._s_layers[l] * wz
                    theta_y = -np.pi * self._t_layers[l] * vy
                    qml.RZ(phi=theta_z, wires=q)
                    qml.RY(phi=theta_y, wires=q)

                for (d, pairs), (_, phi) in zip(self._pairs_per_dist, self._distance_phis):
                    for (a, b) in pairs:
                        qml.IsingZZ(phi=phi, wires=[a, b])
