import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Optional, Sequence, List, Tuple


class WHIP2AXButterflyFeatureMap(BaseFeatureMap):
    """WHIP-2AX Butterfly feature map.

    Dual-axis (Z and Y) Walsh projections with multiscale butterfly ZZ entanglers.

    Args:
        n_qubits (int): number of qubits
        layers (Optional[int], optional): number of encoding-entangling layers. If None,
            it is set to ceil(input_dim / (2 * n_qubits)) to cover all features per layer.
        zeta0 (float, optional): base ZZ entangling strength for the shortest range (k=0),
            with higher ranges scaled by 2^{-k}. Defaults to np.pi / 4.
        center_input (bool, optional): whether to center inputs by 0.5 to reduce DC bias.
            Defaults to True.
        scale_cycle_s (Optional[Sequence[float]], optional): cycle of scales for Z-axis
            projections per layer (used in 2π s_l <w, x_c>). If None, defaults to (1.0, 0.5, 2.0).
        scale_cycle_t (Optional[Sequence[float]], optional): cycle of scales for Y-axis
            projections per layer (used in π t_l <v, x_c>). If None, defaults to (1.0, 2.0, 0.5).
    """

    # fixed configuration
    _INPUT_DIM: int = 80  # PCA dimension

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        zeta0: float = float(np.pi / 4.0),
        center_input: bool = True,
        scale_cycle_s: Optional[Sequence[float]] = None,
        scale_cycle_t: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.input_dim: int = WHIP2AXButterflyFeatureMap._INPUT_DIM

        # determine number of layers to inject 2*Q features per layer
        if layers is None:
            self.layers: int = int(math.ceil(self.input_dim / (2 * max(1, n_qubits))))
        else:
            self.layers: int = int(layers)

        # encoding scale cycles
        self.scale_cycle_s: Sequence[float] = (
            (1.0, 0.5, 2.0) if scale_cycle_s is None else tuple(scale_cycle_s)
        )
        self.scale_cycle_t: Sequence[float] = (
            (1.0, 2.0, 0.5) if scale_cycle_t is None else tuple(scale_cycle_t)
        )

        # entangling base strength
        self.zeta0: float = float(zeta0)

        # input centering flag
        self.center_input: bool = bool(center_input)

        # precompute codebooks (Walsh-like) and entangler connectivity
        self._build_codebooks()
        self._prepare_entangler()
        self._prepare_layer_scales()

    # ---------------------- helpers ----------------------
    @staticmethod
    def _next_power_of_two(n: int) -> int:
        p = 1
        while p < n:
            p <<= 1
        return p

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        """Construct a Sylvester-type Hadamard matrix of size n (n must be power of two)."""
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

    def _build_codebooks(self) -> None:
        """Create two sets of codebook rows W and V (row-wise), each of length input_dim.
        W and V are disjoint sets of rows selected from a larger Hadamard matrix and
        normalized to unit norm over the first input_dim columns.
        """
        Q = self.n_qubits
        L = self.layers
        D = self.input_dim

        HN = WHIP2AXButterflyFeatureMap._next_power_of_two(D)
        H = WHIP2AXButterflyFeatureMap._hadamard(HN)  # shape (HN, HN)

        # pick disjoint row indices for W and V
        total_rows = L * Q
        # ensure we have enough distinct rows; HN is >= D and typically >= total_rows
        base_indices = np.arange(total_rows) % HN
        offset = (HN // 2) if HN >= 2 else 0  # large offset to keep row sets disjoint
        base_indices_V = (base_indices + offset) % HN

        # truncate columns to input_dim and normalize rows to unit L2 norm over D columns
        cols = slice(0, D)
        W_rows = H[base_indices][:, cols]
        V_rows = H[base_indices_V][:, cols]

        norm = math.sqrt(float(D))
        self.W: np.ndarray = (W_rows / norm).astype(float)
        self.V: np.ndarray = (V_rows / norm).astype(float)

    def _prepare_entangler(self) -> None:
        """Prepare butterfly ZZ entangler connectivity and strengths for all distance scales."""
        Q = self.n_qubits
        if Q < 2:
            self._ent_pairs_per_k: List[List[Tuple[int, int]]] = []
            self._phi_per_k: List[float] = []
            return

        max_k = int(math.floor(math.log2(Q - 1))) if Q > 1 else -1
        ent_pairs_per_k: List[List[Tuple[int, int]]] = []
        phi_per_k: List[float] = []
        for k in range(max_k + 1):
            shift = 1 << k
            pairs_set = set()
            for q in range(Q):
                t = (q + shift) % Q
                a, b = (q, t) if q < t else (t, q)
                pairs_set.add((a, b))
            pairs = sorted(pairs_set)
            ent_pairs_per_k.append(pairs)
            # Map e^{i zeta_k ZZ} to IsingZZ(phi) = exp(-i phi/2 ZZ) by choosing phi = 2*zeta_k
            zeta_k = self.zeta0 * (0.5 ** k)
            phi_k = 2.0 * zeta_k
            phi_per_k.append(float(phi_k))
        self._ent_pairs_per_k = ent_pairs_per_k
        self._phi_per_k = phi_per_k

    def _prepare_layer_scales(self) -> None:
        L = self.layers
        sc_s = list(self.scale_cycle_s)
        sc_t = list(self.scale_cycle_t)
        self._s_layers: List[float] = [float(sc_s[l % len(sc_s)]) for l in range(L)]
        self._t_layers: List[float] = [float(sc_t[l % len(sc_t)]) for l in range(L)]

    # ---------------------- circuit ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the WHIP-2AX Butterfly quantum feature map circuit.
        The input data is a sample of MNIST image data decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        L = self.layers
        D = self.input_dim

        # input preprocessing
        if self.center_input:
            x_proc = (x[:D] - 0.5).astype(float)
        else:
            x_proc = x[:D].astype(float)

        # iterate layers
        for l in range(L):
            # initial Hadamards
            for q in range(Q):
                qml.Hadamard(wires=q)

            # per-qubit dual-axis linear encodings from Walsh codebooks
            s_l = self._s_layers[l]
            t_l = self._t_layers[l]
            for q in range(Q):
                idx = l * Q + q
                theta_z = 2.0 * np.pi * s_l * float(np.dot(self.W[idx], x_proc))
                theta_y = np.pi * t_l * float(np.dot(self.V[idx], x_proc))
                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # multiscale butterfly ZZ entangler
            for phi_k, pairs in zip(self._phi_per_k, self._ent_pairs_per_k):
                for (a, b) in pairs:
                    qml.IsingZZ(phi=phi_k, wires=[a, b])

            # mixing layer RX(pi/2)
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
