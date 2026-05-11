import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import pi, sqrt
from typing import Optional, Sequence, List


class MFLARICZFeatureMap(BaseFeatureMap):
    """MF-LAR-ICZ: Multi-Frequency Linear Angle Re-uploading with Incommensurate Frequencies & Brickwork CZ.

    - Linear-only angle encoding: theta = 2*pi*s*x_j
    - Uses all features via modular index re-uploading across layers
    - Deterministic pre/post scramblers and brickwork CZ entanglers

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of encoding/entangling layers (depth L). Defaults to 3.
        s_max (float, optional): max frequency bound (s in [0, s_max]). Defaults to 6.0.
        s_pool (Optional[Sequence[float]], optional): custom pool of frequency multipliers. If None,
            a robust default is constructed and clipped to s_max. Defaults to None.
        seed (int, optional): seed to deterministically permute s_pool and assign per-layer s_y/s_z. Defaults to 1337.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        s_max: float = 6.0,
        s_pool: Optional[Sequence[float]] = None,
        seed: int = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.s_max: float = float(max(0.0, s_max))
        self.seed: int = int(seed)

        # Default frequency pool with incommensurate anchors; clipped by s_max for numerical robustness
        if s_pool is None:
            candidate = [
                1.0,
                sqrt(2.0),
                sqrt(3.0),
                (1.0 + sqrt(5.0)) / 2.0,  # golden ratio φ
                pi,
                np.e,
                2.0,
                3.0,
                5.0,
                7.0,
            ]
            self.s_pool: List[float] = [float(s) for s in candidate if float(s) <= self.s_max + 1e-12]
        else:
            self.s_pool = [float(s) for s in s_pool if float(s) <= self.s_max + 1e-12]

        if len(self.s_pool) == 0:
            # Fallback minimal pool ensuring a valid construction
            self.s_pool = [min(1.0, self.s_max)]

        # Deterministic per-layer assignment of s_y and s_z from s_pool
        rng = np.random.RandomState(self.seed)
        perm = list(self.s_pool)
        rng.shuffle(perm)
        m = len(perm)
        self.s_y_list: List[float] = [perm[(l) % m] for l in range(self.n_layers)]
        # offset by ~half cycle to avoid equality with s_y
        self.s_z_list: List[float] = [perm[(l * 2 + 1) % m] for l in range(self.n_layers)]

        # Fixed, deterministic scrambler schedules
        self._pre_cycle: Sequence[str] = ("H", "I", "RX")
        self._post_cycle: Sequence[str] = ("I", "RX", "H")

    def _apply_scrambler(self, kind: str) -> None:
        """Apply scrambler kind in {"H", "I", "RX"} across all wires."""
        if kind == "H":
            for w in range(self.n_qubits):
                qml.Hadamard(wires=w)
        elif kind == "RX":
            for w in range(self.n_qubits):
                qml.RX(phi=pi / 2.0, wires=w)
        else:
            # kind == "I": no-op
            pass

    def _apply_brickwork_cz(self, layer_index: int) -> None:
        """Apply brickwork CZ with alternating matchings.
        - odd pattern (l even, 0-based): pairs (0,1), (2,3), ...
        - even pattern (l odd): pairs (1,2), (3,4), ..., plus wrap-around (n-1,0) only if n is even.
        """
        n = self.n_qubits
        if n < 2:
            return

        if layer_index % 2 == 0:
            # odd matching (0,1), (2,3), ...
            for i in range(0, n - 1, 2):
                qml.CZ(wires=[i, i + 1])
        else:
            # even matching (1,2), (3,4), ...; wrap-around only if n is even to keep disjoint pairs
            for i in range(1, n - 1, 2):
                qml.CZ(wires=[i, i + 1])
            if n % 2 == 0:
                qml.CZ(wires=[n - 1, 0])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map (no measurements).
        Linear angle re-uploading with deterministic scramblers and brickwork CZ.

        Args:
            x (np.ndarray): input data, shape (80,) by default (uses len(x) modulo indexing).
        """
        n = self.n_qubits
        L = self.n_layers
        d = int(x.shape[0])
        two_pi = 2.0 * pi

        for l in range(L):
            # t0: pre-scrambler
            pre_kind = self._pre_cycle[l % len(self._pre_cycle)]
            self._apply_scrambler(pre_kind)

            s_y = float(self.s_y_list[l])
            s_z = float(self.s_z_list[l])

            # t1, t2: per-qubit encodings (RY then RZ)
            # indices per formula (converted to 0-based with layer index l)
            base = 2 * n * l
            for q in range(n):
                y_idx = (base + q) % d
                z_idx = (base + n + q) % d
                # Linear encoding, no offsets
                theta_y = two_pi * s_y * float(x[y_idx])
                theta_z = two_pi * s_z * float(x[z_idx])
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # t3: post-scrambler
            post_kind = self._post_cycle[l % len(self._post_cycle)]
            self._apply_scrambler(post_kind)

            # t4: brickwork CZ entanglers
            self._apply_brickwork_cz(layer_index=l)
