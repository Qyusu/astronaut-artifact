import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, List, Tuple
import pennylane as qml


class LPPFFeatureMap(BaseFeatureMap):
    """LPPF: LDPC-Parity Phase Feature Map.

    Sparse LDPC-like parity sketches drive per-qubit RY/RZ encoders.
    A ZZ entangler follows edges induced by row overlaps (shared features).

    Args:
        n_qubits (int): number of qubits (M per layer).
        layers (Optional[int], optional): number of reuploading layers. If None, set by coverage.
        column_weight_y (int, optional): target column weight r for H^(y). Default 3.
        column_weight_z (int, optional): target column weight r for H^(z). Default 3.
        repetition (int, optional): coverage multiplier for layer selection. Default 2.
        entangler_angle (float, optional): ζ for ZZ ring; IsingZZ uses phi=2ζ. Default π/4.
        normalize_by_row_weight (bool, optional): divide s_j, t_j by actual row weight. Default True.
        center_data (bool, optional): use x-0.5 before encoding. Default True.
    """

    FEATURE_DIM: int = 80

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        column_weight_y: int = 3,
        column_weight_z: int = 3,
        repetition: int = 2,
        entangler_angle: float = math.pi / 4,
        normalize_by_row_weight: bool = True,
        center_data: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.column_weight_y: int = max(1, int(column_weight_y))
        self.column_weight_z: int = max(1, int(column_weight_z))
        self.repetition: int = max(1, int(repetition))
        self.entangler_angle: float = float(entangler_angle)
        self.normalize_by_row_weight: bool = bool(normalize_by_row_weight)
        self.center_data: bool = bool(center_data)

        self.M: int = max(1, n_qubits)  # rows per layer
        self.N: int = self.FEATURE_DIM

        # Estimate layers via coverage: per layer each qubit touches ~c_y + c_z features
        r_y_eff = min(self.column_weight_y, self.M)
        r_z_eff = min(self.column_weight_z, self.M)
        c_y_est = min(self.N, math.ceil(self.N * r_y_eff / self.M))
        c_z_est = min(self.N, math.ceil(self.N * r_z_eff / self.M))
        denom_slots = max(1, self.M * (c_y_est + c_z_est))
        if layers is None:
            self.layers: int = max(1, math.ceil(self.N * self.repetition / denom_slots))
        else:
            self.layers: int = max(1, int(layers))

        # Precompute parity matrices and entangler edge lists for each layer
        self._Hy_layers: List[np.ndarray] = []  # (M,N) bool
        self._Hz_layers: List[np.ndarray] = []  # (M,N) bool
        self._row_weights_y: List[np.ndarray] = []  # (M,)
        self._row_weights_z: List[np.ndarray] = []  # (M,)
        self._edges_layers: List[List[Tuple[int, int]]] = []  # list of (i,j) edges per layer

        for l in range(self.layers):
            Hy = self._build_ldpc_matrix(M=self.M, N=self.N, r=self.column_weight_y, layer=l, salt=1)
            Hz = self._build_ldpc_matrix(M=self.M, N=self.N, r=self.column_weight_z, layer=l, salt=7)
            self._Hy_layers.append(Hy)
            self._Hz_layers.append(Hz)
            self._row_weights_y.append(Hy.sum(axis=1).astype(int))
            self._row_weights_z.append(Hz.sum(axis=1).astype(int))
            self._edges_layers.append(self._build_overlap_edges(Hy=Hy, Hz=Hz))

        self._phi_zz: float = 2.0 * self.entangler_angle  # IsingZZ(phi) = exp(-i phi/2 Z⊗Z)

    # -------------------- construction helpers --------------------
    def _coprime_stride(self, M: int, base: int) -> int:
        s = max(1, base)
        # find stride co-prime with M
        while math.gcd(s, M) != 1:
            s += 1
        return s

    def _build_ldpc_matrix(self, M: int, N: int, r: int, layer: int, salt: int) -> np.ndarray:
        """Deterministic LDPC-like (M x N) binary matrix with approx column weight r.
        Uses round-robin placements with coprime stride and layer-dependent offset.
        """
        R = min(r, M)
        H = np.zeros((M, N), dtype=np.uint8)
        stride = self._coprime_stride(M, base=(2 * layer + salt))
        offset = (layer * (salt + 3)) % M
        for i in range(N):
            for t in range(R):
                row = (offset + i * stride + t) % M
                H[row, i] = 1
        return H

    def _build_overlap_edges(self, Hy: np.ndarray, Hz: np.ndarray) -> List[Tuple[int, int]]:
        """Edges connect rows that share any feature in Hy ∪ Hz."""
        M, N = Hy.shape
        col_to_rows: List[List[int]] = [[] for _ in range(N)]
        for i in range(N):
            rows = np.nonzero(Hy[:, i] | Hz[:, i])[0].tolist()
            col_to_rows[i] = rows
        edges_set = set()
        for rows in col_to_rows:
            R = len(rows)
            for a in range(R):
                for b in range(a + 1, R):
                    u, v = rows[a], rows[b]
                    if u != v:
                        edges_set.add((min(u, v), max(u, v)))
        return sorted(list(edges_set))

    def _entangle_graph(self, edges: List[Tuple[int, int]]) -> None:
        for (i, j) in edges:
            qml.IsingZZ(phi=self._phi_zz, wires=[i, j])

    # --------------------------- circuit ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the LPPF feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if self.n_qubits <= 0:
            return
        # Prepare input vector length 80
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] < self.FEATURE_DIM:
            x = np.pad(x, (0, self.FEATURE_DIM - x.shape[0]), mode="constant", constant_values=0.0)
        elif x.shape[0] > self.FEATURE_DIM:
            x = x[: self.FEATURE_DIM]
        x_eff = x - 0.5 if self.center_data else x

        # Layers of encoding + entangling
        for l in range(self.layers):
            Hy = self._Hy_layers[l]
            Hz = self._Hz_layers[l]
            wy = self._row_weights_y[l]
            wz = self._row_weights_z[l]

            # Per-qubit encoders (rows map directly to qubits)
            for q in range(self.M):
                # Linear sketches
                s_y = float(Hy[q].dot(x_eff))
                s_z = float(Hz[q].dot(x_eff))
                # Normalization
                denom_y = float(wy[q]) if self.normalize_by_row_weight and wy[q] > 0 else max(1.0, float(wy[q]))
                denom_z = float(wz[q]) if self.normalize_by_row_weight and wz[q] > 0 else max(1.0, float(wz[q]))
                theta_y = math.pi * (s_y / denom_y)
                theta_z = 2.0 * math.pi * (s_z / denom_z)
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # Entangler from Tanner graph overlaps
            self._entangle_graph(edges=self._edges_layers[l])
