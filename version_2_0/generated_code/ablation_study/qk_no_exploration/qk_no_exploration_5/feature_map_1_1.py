import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Iterable, List, Optional, Sequence, Tuple


class MFLERv3FeatureMap(BaseFeatureMap):
    """MF-LER v3: Deterministic-Frequency Multi-Stride Linear Reuploading with Minimal-Gate Mixing.

    The feature map is qubit-agnostic and dynamically adapts to any number of qubits.

    Design summary:
    - Linear angle embedding with deterministic integer frequency set (default {1,2}).
    - Multi-stride layer assignment with coverage target to ensure feature mixing.
    - Per-qubit encoding per layer: RX(phi) -> RZ(theta) -> RX(phi), then small fixed RY tilt.
    - CZ ring entanglement across all qubits per layer. Optional small post-CZ RY tilt.

    Args:
        n_qubits (int): number of qubits.
        target_neighbors (int, optional): feature-adjacency coverage target per feature (T). Defaults to 3.
        strides (Tuple[int, ...], optional): deterministic multi-stride schedule. Defaults to (7, 11).
        frequencies (Optional[Sequence[float]], optional): custom frequency list. If None, uses default [1.0, 2.0].
            Values are clipped to [1, 4] and deduplicated.
    """

    # Fixed design constants (non-essential hyperparameters)
    _N_FEATURES_DEFAULT: int = 80
    _ALPHA_MAX: float = 4.0
    _TAU: float = 2.0 * np.pi
    _TILT_PRE_CZ: float = np.pi / 16.0
    _TILT_POST_CZ: float = np.pi / 8.0
    _USE_POST_CZ_RY: bool = True
    _L_BASE_CAP: int = 16  # practical cap for base layers search

    def __init__(
        self,
        n_qubits: int,
        target_neighbors: int = 3,
        strides: Tuple[int, ...] = (7, 11),
        frequencies: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = self._N_FEATURES_DEFAULT
        self.target_neighbors: int = int(max(1, target_neighbors))
        self.strides: Tuple[int, ...] = tuple(int(abs(s)) for s in strides if int(abs(s)) > 0) or (7, 11)

        # Frequencies: deterministic defaults, clipped and unique
        if frequencies is None:
            base_freqs = [1.0, 2.0]
        else:
            base_freqs = [float(f) for f in frequencies]
        self.frequencies: List[float] = self._sanitize_frequencies(base_freqs)

        # Determine minimal base layers L_base via deterministic coverage rule
        self.L_base: int = self._compute_min_layers(
            n_qubits=self.n_qubits,
            n_features=self.n_features,
            target_neighbors=self.target_neighbors,
            strides=self.strides,
        )

        # Precompute layer shifts and feature index assignments per (layer, qubit)
        self.layer_shifts: List[int] = self._compute_layer_shifts(self.L_base, self.strides, self.n_features)
        self.assignments: np.ndarray = self._precompute_assignments(
            n_qubits=self.n_qubits,
            n_features=self.n_features,
            L_base=self.L_base,
            layer_shifts=self.layer_shifts,
        )

    def _sanitize_frequencies(self, freqs: Sequence[float]) -> List[float]:
        # Clip, remove non-positive, deduplicate, sort
        clipped = []
        for f in freqs:
            if f is None:
                continue
            f_val = float(f)
            if f_val <= 0.0:
                continue
            f_val = float(min(self._ALPHA_MAX, max(1.0, f_val)))
            clipped.append(f_val)
        # Deduplicate while preserving order
        uniq: List[float] = []
        seen = set()
        for f in clipped:
            if f not in seen:
                uniq.append(f)
                seen.add(f)
        if not uniq:
            uniq = [1.0, 2.0]
        return uniq

    def _compute_layer_shifts(self, L_base: int, strides: Tuple[int, ...], n_features: int) -> List[int]:
        shifts: List[int] = []
        r = len(strides)
        for l in range(L_base):
            s_idx = l % r
            s_val = strides[s_idx]
            shift_l = (l * s_val) % n_features
            shifts.append(shift_l)
        return shifts

    def _precompute_assignments(
        self,
        n_qubits: int,
        n_features: int,
        L_base: int,
        layer_shifts: Sequence[int],
    ) -> np.ndarray:
        # assignments[l, q, 0] -> i_idx; assignments[l, q, 1] -> j_idx (0-based feature indices)
        assignments = np.zeros((L_base, n_qubits, 2), dtype=int)
        for l in range(L_base):
            shift = int(layer_shifts[l])
            for q in range(n_qubits):
                i_base = 2 * n_qubits * l + 2 * q
                i_idx = (i_base + shift) % n_features
                j_idx = (i_idx + 1) % n_features
                assignments[l, q, 0] = i_idx
                assignments[l, q, 1] = j_idx
        return assignments

    def _compute_min_layers(
        self,
        n_qubits: int,
        n_features: int,
        target_neighbors: int,
        strides: Tuple[int, ...],
    ) -> int:
        # Start from coverage-free lower bound
        L_min = int(np.ceil(n_features / (2 * max(1, n_qubits))))
        L_min = max(1, L_min)

        # Search up to cap for minimal L meeting coverage target
        for L in range(L_min, self._L_BASE_CAP + 1):
            layer_shifts = self._compute_layer_shifts(L, strides, n_features)
            assignments = self._precompute_assignments(n_qubits, n_features, L, layer_shifts)
            # Build adjacency set using ring CZ; each qubit carries two features
            adjacency = [set() for _ in range(n_features)]
            for l in range(L):
                # For each CZ pair, connect all 2x2 feature pairs between neighbor qubits
                for q in range(n_qubits):
                    qn = (q + 1) % n_qubits
                    f_q = assignments[l, q]     # two features on qubit q
                    f_n = assignments[l, qn]    # two features on neighbor
                    for a in f_q:
                        for b in f_n:
                            if a != b:
                                adjacency[a].add(int(b))
                                adjacency[b].add(int(a))
            cover_counts = np.array([len(s) for s in adjacency], dtype=int)
            if int(np.min(cover_counts)) >= target_neighbors:
                return L
        return self._L_BASE_CAP

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the MF-LER v3 feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,). Values should be in [0.0, 1.0].
        """
        # Basic validation and preparation
        if x is None:
            raise ValueError("Input x must be provided.")
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.n_features:
            raise ValueError(f"Expected x to have shape ({self.n_features},), got {x.shape}.")

        n = self.n_qubits
        # Repeat per-frequency passes; each pass contains L_base layers
        for alpha in self.frequencies:
            for l in range(self.L_base):
                # Per-qubit linear sandwich encoding using feature indices (i,j)
                for q in range(n):
                    i_idx = int(self.assignments[l, q, 0])
                    j_idx = int(self.assignments[l, q, 1])
                    theta_i = self._TAU * float(alpha) * float(x[i_idx])
                    phi_j = self._TAU * float(alpha) * float(x[j_idx])

                    qml.RX(phi=phi_j, wires=q)
                    qml.RZ(phi=theta_i, wires=q)
                    qml.RX(phi=phi_j, wires=q)

                # Fixed small basis tilt before entanglement
                for q in range(n):
                    qml.RY(phi=self._TILT_PRE_CZ, wires=q)

                # CZ ring entanglement (nearest neighbors on a ring)
                for q in range(n):
                    qml.CZ(wires=[q, (q + 1) % n])

                # Optional small tilt after CZ for additional interference diversity
                if self._USE_POST_CZ_RY:
                    for q in range(n):
                        qml.RY(phi=self._TILT_POST_CZ, wires=q)
