import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Optional, List, Tuple, Dict


class PQRDCMZZCFeatureMap(BaseFeatureMap):
    """Per-Qubit Row-Projected Dual Banks with Constructive Multiscale ZZ Packing and Certifiable Assignment (PQRD-CMZZ-C).

    Device-agnostic, deterministic, and scalable feature map. Implements:
    - Dual orthonormal banks (Z and Y) projected per qubit.
    - Multiscale ZZ packing via disjoint arithmetic-progression supports.
    - Deterministic edge matchings and assignments.

    Args:
        n_qubits (int): number of qubits
        depth (Optional[int], optional): number of layers; defaults to ceil(80/n_qubits)
        amp_z (float, optional): Z-bank encoding strength (global scale). Defaults to 0.9
        amp_y (float, optional): Y-bank encoding strength (global scale). Defaults to 0.7
        zz_strength (float, optional): ZZ-bank encoding strength (global scale). Defaults to 0.55
        gamma (float, optional): small RX mixer per layer. Defaults to 0.12
        mu_base (float, optional): base coherence threshold for candidate selection (kept for design parity). Defaults to 0.25
        seed (int, optional): deterministic seed. Defaults to 23
    """

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        amp_z: float = 0.9,
        amp_y: float = 0.7,
        zz_strength: float = 0.55,
        gamma: float = 0.12,
        mu_base: float = 0.25,
        seed: int = 23,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth) if depth is not None else max(1, int(np.ceil(80 / max(1, n_qubits))))
        self.amp_z: float = float(amp_z)
        self.amp_y: float = float(amp_y)
        self.zz_strength: float = float(zz_strength)
        self.gamma: float = float(gamma)
        self.mu_base: float = float(mu_base)
        self.seed: int = int(seed)

        # fixed constants for this design
        self._m_features: int = 80
        self._dot_clip: float = 0.5  # clip for single-qubit projections
        self._zz_clip: float = 0.5   # clip for two-qubit projections
        self._k_pattern: List[int] = [2, 3, 4, 5]  # multiscale pattern repeated over layers
        self._max_candidates_per_k: int = 640
        self._stride_count: int = 8  # |S_k| in {6..8}

        # RNG and banks
        self._rng = np.random.RandomState(self.seed)
        self._bank_Z: np.ndarray = self._orthonormal_bank(self.seed + 101)
        self._bank_Y: np.ndarray = self._orthonormal_bank(self.seed * 991 + 7)

        # Plan per-layer bank row indices (deterministic)
        self._z_row_idx, self._y_row_idx = self._plan_bank_rows()

        # Prepare candidate supports per scale k
        unique_ks = set(self._k_pattern)
        self._candidates_per_k: Dict[int, List[Tuple[int, ...]]] = {
            k: self._generate_candidates_for_k(k, self._max_candidates_per_k) for k in unique_ks
        }

        # Deterministic edge matchings per layer and support assignment (certified disjoint within layer)
        self._assignments: List[List[Tuple[int, int, np.ndarray, int]]] = self._precompute_assignments()

    def _orthonormal_bank(self, seed: int) -> np.ndarray:
        """Build a deterministic 80x80 orthonormal matrix; rows used as bank vectors."""
        rng = np.random.RandomState(seed)
        A = rng.randn(self._m_features, self._m_features)
        Q, R = np.linalg.qr(A)
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        Q = Q * d  # fix column signs for determinism
        # Q is orthogonal; rows are orthonormal as well
        return Q

    def _plan_bank_rows(self) -> Tuple[np.ndarray, np.ndarray]:
        """Plan bank row indices per layer and qubit (deterministic mapping)."""
        z_idx = np.zeros((self.depth, self.n_qubits), dtype=int)
        y_idx = np.zeros((self.depth, self.n_qubits), dtype=int)
        for l in range(self.depth):
            for q in range(self.n_qubits):
                base = (l * self.n_qubits + q) % self._m_features
                # Different deterministic scramblings for Z and Y banks
                z_idx[l, q] = (base + 3 * l) % self._m_features
                y_idx[l, q] = (7 * base + 3) % self._m_features
        return z_idx, y_idx

    def _generate_stride_set(self) -> List[int]:
        """Return first few integers in [1,79] coprime to 80 (deterministic)."""
        S: List[int] = []
        for s in range(1, self._m_features):
            if math.gcd(s, self._m_features) == 1:
                S.append(s)
            if len(S) >= self._stride_count:
                break
        return S

    def _generate_candidates_for_k(self, k: int, max_count: int) -> List[Tuple[int, ...]]:
        """Enumerate deterministic AP supports with stride set S_k. Limit to max_count.
        Returns list of tuples (sorted) of feature indices.
        """
        S_k = self._generate_stride_set()
        seen = set()
        candidates: List[Tuple[int, ...]] = []
        for s in S_k:
            for a in range(self._m_features):
                support = tuple(sorted(((a + t * s) % self._m_features) for t in range(k)))
                if support in seen:
                    continue
                seen.add(support)
                candidates.append(support)
                if len(candidates) >= max_count:
                    return candidates
        return candidates

    def _edges_for_layer(self, l: int) -> List[Tuple[int, int]]:
        """Deterministic perfect matching per layer via round-robin shift."""
        if self.n_qubits <= 1:
            return []
        shift = l % self.n_qubits
        wires = list(range(self.n_qubits))
        wires = wires[shift:] + wires[:shift]
        edges: List[Tuple[int, int]] = []
        for i in range(0, len(wires) - 1, 2):
            a, b = wires[i], wires[i + 1]
            if a < b:
                edges.append((a, b))
            else:
                edges.append((b, a))
        return edges

    def _precompute_assignments(self) -> List[List[Tuple[int, int, np.ndarray, int]]]:
        """For each layer, choose disjoint supports and assign to edges deterministically.
        Returns list per layer of (wire_i, wire_j, support_array, k).
        """
        assignments: List[List[Tuple[int, int, np.ndarray, int]]] = []
        history = np.zeros(self._m_features, dtype=int)  # historical usage count per feature
        for l in range(self.depth):
            edges = self._edges_for_layer(l)
            m_edges = len(edges)
            if m_edges == 0:
                assignments.append([])
                continue
            k = self._k_pattern[l % len(self._k_pattern)]
            candidates = self._candidates_per_k[k]
            # Greedy disjoint selection within the layer
            chosen: List[Tuple[int, ...]] = []
            used_features: set = set()
            for supp in candidates:
                sset = set(supp)
                if used_features.isdisjoint(sset):
                    chosen.append(supp)
                    used_features |= sset
                    if len(chosen) >= m_edges:
                        break
            # Order by historical usage cost (lower first), lexicographic tie-breaker
            chosen_sorted = sorted(
                chosen,
                key=lambda t: (sum(history[idx] for idx in t), t),
            )
            # Assign in edge order
            layer_list: List[Tuple[int, int, np.ndarray, int]] = []
            count = min(len(chosen_sorted), m_edges)
            for i in range(count):
                e = edges[i]
                supp = np.array(chosen_sorted[i], dtype=int)
                layer_list.append((e[0], e[1], supp, k))
                # update history deterministically
                for idx in supp:
                    history[idx] += 1
            assignments.append(layer_list)
        return assignments

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the PQRD-CMZZ-C feature map.
        The input data is a sample of MNIST image data, decomposed into 80 PCA features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Center features to [-0.5, 0.5]
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self._m_features:
            raise ValueError(f"Expected input of length {self._m_features}, got {x.size}")
        xc = x - 0.5

        # Pre- and post-Hadamard layers
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Layered encoding
        for l in range(self.depth):
            # Per-qubit single-qubit encodings from dual banks
            for q in range(self.n_qubits):
                rz_row = self._bank_Z[self._z_row_idx[l, q]]
                ry_row = self._bank_Y[self._y_row_idx[l, q]]
                val_z = float(np.dot(rz_row, xc))
                val_y = float(np.dot(ry_row, xc))
                theta_z = 2.0 * np.pi * self.amp_z * float(np.clip(val_z, -self._dot_clip, self._dot_clip))
                theta_y = 2.0 * np.pi * self.amp_y * float(np.clip(val_y, -self._dot_clip, self._dot_clip))
                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)
                qml.RX(phi=self.gamma, wires=q)

            # Constructive multiscale ZZ packing on matched edges
            for (i, j, supp, k) in self._assignments[l]:
                # Support-based projection (normalized by scale)
                if supp.size == 0:
                    continue
                mean_val = float(np.mean(xc[supp]))
                phi = 2.0 * np.pi * (self.zz_strength / float(np.sqrt(k))) * float(
                    np.clip(mean_val, -self._zz_clip, self._zz_clip)
                )
                qml.IsingZZ(phi=phi, wires=[i, j])

        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)
