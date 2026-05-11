import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional
import math


class IQCYZMCZZFeatureMap(BaseFeatureMap):
    """Interleaved Quantile‑Capped Y/Z with Multi‑Chord Data‑ZZ (IQC‑YZ‑MCZZ) feature map.

    Device-agnostic via a canonical deterministic bank of unit-L2 rows and round-robin mapping.
    Encodes 80 PCA-compressed features x in [0,1] via centered x' = x - 0.5.

    Args:
        n_qubits (int): Number of qubits.
        depth (Optional[int]): Layers L. If None, set to ceil(bank_size / (2*n_qubits)).
        bank_size (int): Size of canonical row bank C. Default 160.
        chords (Optional[List[int]]): Chord distances for ZZ edges (per layer). Defaults to [1, 3] if n_qubits>=6 else [1].
        theta_max (float): Target per-generator phase cap in radians (probabilistic bound). Default pi/2.
        scale_single (float): Safety multiplier for single-qubit encoders (≤1 recommended). Default 0.95.
        scale_zz (float): Safety multiplier for ZZ encoders (≤1 recommended). Default 0.9.
        rx_angle (float): Constant RX angle between Y/Z channels. Default pi/10.
        use_hadamards (bool): Apply H^{\otimes n} at input and output. Default True.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        bank_size: int = 160,
        chords: Optional[List[int]] = None,
        theta_max: float = math.pi / 2.0,
        scale_single: float = 0.95,
        scale_zz: float = 0.9,
        rx_angle: float = math.pi / 10.0,
        use_hadamards: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.bank_size: int = int(bank_size) if bank_size > 0 else 160

        # depth covers the canonical bank once across 2 channels per layer
        if depth is None:
            denom = max(1, 2 * n_qubits)
            self.depth: int = int(math.ceil(self.bank_size / denom))
        else:
            self.depth = max(1, int(depth))

        # chords for ZZ edges
        if chords is None:
            self.chords: List[int] = [1, 3] if n_qubits >= 6 else [1]
        else:
            self.chords = [int(c) for c in chords if int(c) > 0]
            if len(self.chords) == 0:
                self.chords = [1]

        # Phase caps and scales
        self.theta_max: float = float(theta_max)
        self.scale_single: float = float(scale_single)
        self.scale_zz: float = float(scale_zz)
        self.rx_angle: float = float(rx_angle)
        self.use_hadamards: bool = bool(use_hadamards)

        # Hard worst-case cap for |r^T x'| with unit-L2 rows and x' in [-0.5,0.5]^80
        cap = 0.5 * math.sqrt(float(self.n_features))
        # alpha_base ensures 2π * alpha * cap ≤ theta_max
        self.alpha_base: float = self.theta_max / (2.0 * math.pi * cap)
        self.beta_base: float = self.theta_max / (2.0 * math.pi * cap)

        # Build canonical bank and deterministic schedules
        self._build_canonical_bank()
        self._init_schedule()

    # ---------------- canonical bank ----------------
    @staticmethod
    def _dct2_basis(n: int) -> np.ndarray:
        N = float(n)
        k = np.arange(n, dtype=float)
        m = np.arange(n, dtype=float)
        M = np.cos(np.pi / N * (m[:, None] + 0.5) * k[None, :])
        M[:, 0] *= 1.0 / math.sqrt(N)
        M[:, 1:] *= math.sqrt(2.0 / N)
        return M.T  # rows

    @staticmethod
    def _dct4_basis(n: int) -> np.ndarray:
        N = float(n)
        p = np.arange(n, dtype=float)
        q = np.arange(n, dtype=float)
        M = math.sqrt(2.0 / N) * np.cos(np.pi / N * (p[:, None] + 0.5) * (q[None, :] + 0.5))
        return M  # rows

    def _build_canonical_bank(self) -> None:
        """Deterministic bank C of unit-L2 rows (length 80)."""
        N = self.n_features
        dct2 = self._dct2_basis(N)  # (N, N)
        dct4 = self._dct4_basis(N)  # (N, N)

        bank: List[np.ndarray] = []
        # First N rows: DCT-II
        for i in range(N):
            v = dct2[i].astype(float)
            v = v / max(1e-12, np.linalg.norm(v))
            bank.append(v)
        # Next N rows: DCT-IV
        for i in range(N):
            v = dct4[i].astype(float)
            v = v / max(1e-12, np.linalg.norm(v))
            bank.append(v)

        # If requested bank_size exceeds 2N, cycle deterministically
        if self.bank_size <= 2 * N:
            self.bank: List[np.ndarray] = bank[: self.bank_size]
        else:
            ext: List[np.ndarray] = []
            for i in range(self.bank_size):
                ext.append(bank[i % (2 * N)])
            self.bank = ext

    # ---------------- edges and schedules ----------------
    def _edges_for_layer(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        n = self.n_qubits
        for c in self.chords:
            c_eff = int(c) % n
            if c_eff == 0:
                continue
            for i in range(n):
                j = (i + c_eff) % n
                a, b = (i, j) if i < j else (j, i)
                edges.append((a, b))
        # deduplicate while preserving order
        edges = list(dict.fromkeys(edges))
        return edges

    def _init_schedule(self) -> None:
        L = self.depth
        n = self.n_qubits
        N = self.n_features
        B = self.bank_size

        # Precompute per-layer edges
        base_edges = self._edges_for_layer()
        self.edges_per_layer: List[List[Tuple[int, int]]] = [base_edges[:] for _ in range(L)]

        # Prepare per-layer row assignments using round-robin with offsets
        self.rows_Y: List[List[np.ndarray]] = []  # shape (L, n)
        self.rows_Z: List[List[np.ndarray]] = []  # shape (L, n)
        self.rows_ZZ: List[List[np.ndarray]] = []  # shape (L, E_l)

        # Offsets to reduce cross-channel coherence
        off_Y = 0
        off_Z = B // 3
        off_ZZ = (2 * B) // 3

        # Total single-qubit rows consumed so far
        idx_Y = off_Y
        idx_Z = off_Z

        for l in range(L):
            layerY: List[np.ndarray] = []
            layerZ: List[np.ndarray] = []
            for _q in range(n):
                vY = self.bank[idx_Y % B]
                vZ = self.bank[idx_Z % B]
                idx_Y += 1
                idx_Z += 1
                # Ensure unit L2
                vY = vY / max(1e-12, np.linalg.norm(vY))
                vZ = vZ / max(1e-12, np.linalg.norm(vZ))
                layerY.append(vY)
                layerZ.append(vZ)
            self.rows_Y.append(layerY)
            self.rows_Z.append(layerZ)

            # ZZ rows per edge
            layer_edges = self.edges_per_layer[l]
            zz_rows: List[np.ndarray] = []
            for e_idx, _ in enumerate(layer_edges):
                v = self.bank[(off_ZZ + l * len(layer_edges) + e_idx) % B]
                v = v / max(1e-12, np.linalg.norm(v))
                zz_rows.append(v)
            self.rows_ZZ.append(zz_rows)

        # Final scales after safety multipliers
        self.alpha_final: float = self.scale_single * self.alpha_base
        self.beta_final: float = self.scale_zz * self.beta_base

    # ---------------- feature map circuit ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the IQC-YZ-MCZZ quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self.n_features, "Input must have 80 features."
        # Centered features
        x_c = x - 0.5

        # Optional input Hadamards
        if self.use_hadamards:
            for w in range(self.n_qubits):
                qml.Hadamard(wires=w)

        # Apply layers
        for l in range(self.depth):
            # Interleave order across layers for non-commuting channels
            if l % 2 == 0:
                # Y then RX then Z
                for q in range(self.n_qubits):
                    y_arg = 2.0 * np.pi * self.alpha_final * float(np.dot(self.rows_Y[l][q], x_c))
                    qml.RY(phi=y_arg, wires=q)
                    qml.RX(phi=self.rx_angle, wires=q)
                    z_arg = 2.0 * np.pi * self.alpha_final * float(np.dot(self.rows_Z[l][q], x_c))
                    qml.RZ(phi=z_arg, wires=q)
            else:
                # Z then RX then Y
                for q in range(self.n_qubits):
                    z_arg = 2.0 * np.pi * self.alpha_final * float(np.dot(self.rows_Z[l][q], x_c))
                    qml.RZ(phi=z_arg, wires=q)
                    qml.RX(phi=self.rx_angle, wires=q)
                    y_arg = 2.0 * np.pi * self.alpha_final * float(np.dot(self.rows_Y[l][q], x_c))
                    qml.RY(phi=y_arg, wires=q)

            # Data-dependent ZZ along multi-chords
            edges = self.edges_per_layer[l]
            for e_idx, (i, j) in enumerate(edges):
                phi = 2.0 * np.pi * self.beta_final * float(np.dot(self.rows_ZZ[l][e_idx], x_c))
                qml.IsingZZ(phi=phi, wires=[i, j])

        # Optional output Hadamards
        if self.use_hadamards:
            for w in range(self.n_qubits):
                qml.Hadamard(wires=w)
