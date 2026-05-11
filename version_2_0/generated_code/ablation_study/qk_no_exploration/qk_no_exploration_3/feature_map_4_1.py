import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class TriAXYOBPv3FeatureMap(BaseFeatureMap):
    """TriAXY-OBP v3 feature map with per-row scalings and optimal packing heuristics (deterministic).

    This implementation follows the linear, non-trainable encoding design:
      - Single-qubit axis-cycled rotations using per-row unit projections and per-row magnitudes.
      - Pairwise ZZ couplings via CNOT-RZ-CNOT with symmetric per-pair scalings.
      - Triadic ZZZ couplings via parity accumulation (with optional dedicated ancilla) using RZ(2*eta).
      - Deterministic randomized-greedy packing via per-layer permutations.

    All per-row vectors are fixed by a PRNG seed for reproducibility. "Amplifier" scalars are
    provided as constants (default 1.0) and can be precomputed offline and supplied via setters if desired.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of macrocycles L. Defaults to 3.
        seed (int, optional): seed for deterministic projections and schedules. Defaults to 777.
        R (float, optional): norm scale (e.g., R_99). Defaults to 8.0.
        phi_max (float, optional): single-qubit rotation cap. Defaults to np.pi/4.
        gamma_max (float, optional): pairwise rotation cap (for 2*gamma in RZ). Defaults to np.pi/8.
        eta_max (float, optional): triadic rotation cap (for 2*eta in RZ). Defaults to np.pi/8.
        use_ancilla_parity (bool, optional): if True and n_qubits>=4, use a dedicated ancilla for 3-body parity. Defaults to True.
        axis_cycle (bool, optional): cycle single-qubit rotation axes Z->X->Y across layers. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        seed: int = 777,
        R: float = 8.0,
        phi_max: float = np.pi / 4,
        gamma_max: float = np.pi / 8,
        eta_max: float = np.pi / 8,
        use_ancilla_parity: bool = True,
        axis_cycle: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.seed: int = int(seed)
        self.R: float = float(R)
        self.phi_max: float = float(phi_max)
        self.gamma_max: float = float(gamma_max)
        self.eta_max: float = float(eta_max)
        self.use_ancilla_parity: bool = bool(use_ancilla_parity)
        self.axis_cycle: bool = bool(axis_cycle)

        # Derived global baselines (conservative), used multiplicatively with per-row scalars
        # s_phi = phi_max / R; s_gamma = gamma_max / (sqrt(2)*R); s_3 = eta_max / (sqrt(3)*R)
        self.s_phi: float = self.phi_max / self.R
        self.s_gamma: float = self.gamma_max / (np.sqrt(2.0) * self.R)
        self.s_3: float = self.eta_max / (np.sqrt(3.0) * self.R)

        # Lazy build placeholders: initialized on first call with input dimensionality
        self._built: bool = False
        self._x_dim: Optional[int] = None

        # Storage for projection rows and per-row magnitudes
        self.A_unit: Optional[np.ndarray] = None  # shape (L, Q, F)
        self.B_unit: Optional[np.ndarray] = None  # shape (L, Q, F)
        self.C_unit: Optional[np.ndarray] = None  # shape (L, Q, F)
        self.sA_row0: Optional[np.ndarray] = None  # shape (L, Q)
        self.sB_row0: Optional[np.ndarray] = None  # shape (L, Q)
        self.sC_row0: Optional[np.ndarray] = None  # shape (L, Q)

        # Schedules
        self.layer_pairs: List[List[Tuple[int, int]]] = []  # per-layer disjoint pairs
        self.layer_pair_sign: List[List[int]] = []  # per-layer parity bits p∈{0,1}
        self.layer_triads: List[List[Tuple[int, int, int]]] = []  # per-layer disjoint triads

        # Triad amplifiers (per-triad, per-layer), default to 1.0; can be replaced offline
        self.triad_alpha: List[np.ndarray] = []  # list of arrays with shape (num_triads_l,)

        # Ancilla wire selection (if used); default is last wire
        self.ancilla_wire: int = max(0, self.n_qubits - 1)

    # ---------------------------- internal helpers ----------------------------
    def _lazy_build(self, x_dim: int) -> None:
        """Initialize projection rows, per-row scalars, and schedules based on input dim.

        This is deterministic given (seed, n_qubits, layers, x_dim).
        """
        if self._built and self._x_dim == x_dim:
            return

        self._x_dim = int(x_dim)
        Q = self.n_qubits
        L = self.layers
        F = self._x_dim
        rng = np.random.RandomState(self.seed)
        eps = 1e-9

        # Random projection rows for A, B, C (Gaussian i.i.d.)
        A_raw = rng.normal(loc=0.0, scale=1.0, size=(L, Q, F))
        B_raw = rng.normal(loc=0.0, scale=1.0, size=(L, Q, F))
        C_raw = rng.normal(loc=0.0, scale=1.0, size=(L, Q, F))

        # Per-row magnitudes and unit vectors
        sA = np.linalg.norm(A_raw, axis=2) + eps
        sB = np.linalg.norm(B_raw, axis=2) + eps
        sC = np.linalg.norm(C_raw, axis=2) + eps

        self.A_unit = A_raw / sA[:, :, None]
        self.B_unit = B_raw / sB[:, :, None]
        self.C_unit = C_raw / sC[:, :, None]

        self.sA_row0 = sA
        self.sB_row0 = sB
        self.sC_row0 = sC

        # Build schedules per layer using randomized greedy packing (deterministic with seed)
        self.layer_pairs = []
        self.layer_pair_sign = []
        self.layer_triads = []
        self.triad_alpha = []

        for l in range(L):
            # Layer-specific permutation for packing
            perm = np.arange(Q)
            rng.shuffle(perm)

            # Pairs: simple adjacent packing in permuted order
            pairs_l: List[Tuple[int, int]] = []
            pair_sign_l: List[int] = []
            for k in range(0, Q - 1, 2):
                i, j = int(perm[k]), int(perm[k + 1])
                if i == j:
                    continue
                pairs_l.append((i, j))
                # Alternate parity bits to diversify signs
                pair_sign_l.append((k // 2) % 2)

            # Triads: exclude dedicated ancilla if enabled
            triad_pool = list(perm.copy())
            if self.use_ancilla_parity and Q >= 4:
                if self.ancilla_wire in triad_pool:
                    triad_pool.remove(self.ancilla_wire)
            triads_l: List[Tuple[int, int, int]] = []
            for k in range(0, len(triad_pool) - 2, 3):
                i, j, t = int(triad_pool[k]), int(triad_pool[k + 1]), int(triad_pool[k + 2])
                if len({i, j, t}) == 3:
                    triads_l.append((i, j, t))

            self.layer_pairs.append(pairs_l)
            self.layer_pair_sign.append(pair_sign_l)
            self.layer_triads.append(triads_l)
            # Default per-triad amplifiers to 1.0; can be replaced by offline computation
            self.triad_alpha.append(np.ones(len(triads_l), dtype=float))

        self._built = True

    def _apply_single_qubit_layer(self, l: int, x: np.ndarray) -> None:
        """Apply axis-cycled single-qubit rotations for layer l."""
        assert self.A_unit is not None and self.sA_row0 is not None
        axis_selector = l % 3 if self.axis_cycle else 0  # 0: Z, 1: X, 2: Y
        for q in range(self.n_qubits):
            dot_val = float(np.dot(self.A_unit[l, q], x))
            angle = float(self.s_phi * self.sA_row0[l, q] * dot_val)
            if axis_selector == 0:
                qml.RZ(phi=angle, wires=q)
            elif axis_selector == 1:
                qml.RX(phi=angle, wires=q)
            else:
                qml.RY(phi=angle, wires=q)

    def _apply_pair_layer(self, l: int, x: np.ndarray) -> None:
        """Apply pairwise ZZ encodings for layer l using CNOT-RZ-CNOT."""
        assert self.B_unit is not None and self.sB_row0 is not None
        pairs = self.layer_pairs[l]
        signs = self.layer_pair_sign[l]
        for idx, (i, j) in enumerate(pairs):
            p_bit = signs[idx] if idx < len(signs) else 0
            si = float(self.sB_row0[l, i])
            sj = float(self.sB_row0[l, j])
            s_pair = 0.5 * (si + sj)
            gi = float(np.dot(self.B_unit[l, i], x))
            gj = float(np.dot(self.B_unit[l, j], x))
            gamma_raw = (gi + ((-1) ** p_bit) * gj) / np.sqrt(2.0)
            gamma = float(self.s_gamma * s_pair * gamma_raw)
            # ZZ coupling via target=j
            qml.CNOT(wires=[i, j])
            qml.RZ(phi=2.0 * gamma, wires=j)
            qml.CNOT(wires=[i, j])

    def _apply_triad_layer(self, l: int, x: np.ndarray) -> None:
        """Apply triadic ZZZ encodings for layer l via parity accumulation."""
        assert self.C_unit is not None and self.sC_row0 is not None
        triads = self.layer_triads[l]
        alphas = self.triad_alpha[l] if l < len(self.triad_alpha) else np.ones(len(triads), dtype=float)
        for t_idx, (i, j, k) in enumerate(triads):
            ci = float(np.dot(self.C_unit[l, i], x))
            cj = float(np.dot(self.C_unit[l, j], x))
            ck = float(np.dot(self.C_unit[l, k], x))
            eta_raw = (ci + cj + ck) / np.sqrt(3.0)
            s_triad = float(np.mean([self.sC_row0[l, i], self.sC_row0[l, j], self.sC_row0[l, k]]))
            alpha = float(alphas[t_idx]) if t_idx < len(alphas) else 1.0
            eta = float(self.s_3 * s_triad * alpha * eta_raw)

            # Choose work wire: dedicated ancilla if available; else use k
            if self.use_ancilla_parity and self.n_qubits >= 4 and self.ancilla_wire not in (i, j, k):
                w = self.ancilla_wire
                c_list = [i, j, k]
            else:
                w = k
                c_list = [i, j]  # accumulate parity of i and j onto k

            # Parity accumulation
            for ctrl in c_list:
                qml.CNOT(wires=[ctrl, w])
            qml.RZ(phi=2.0 * eta, wires=w)
            for ctrl in reversed(c_list):
                qml.CNOT(wires=[ctrl, w])

    # ---------------------------- public API ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriAXY-OBP v3 feature map.
        The input data is a PCA-compressed MNIST sample with shape (80,), values in [0, 1].

        Args:
            x (np.ndarray): input data, shape (F,).
        """
        x = np.asarray(x, dtype=float).ravel()
        self._lazy_build(x_dim=x.size)

        # Initial layer H^{\otimes n}
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Apply L macrocycles
        for l in range(self.layers):
            self._apply_single_qubit_layer(l=l, x=x)
            # Pair and triad encodings
            if self.n_qubits >= 2:
                self._apply_pair_layer(l=l, x=x)
            if self.n_qubits >= 3:
                self._apply_triad_layer(l=l, x=x)

    # ---------------------------- optional setters ----------------------------
    def set_triad_alphas(self, layer_alphas: List[np.ndarray]) -> None:
        """Optionally set per-layer arrays of triad amplifiers (offline precomputed constants).
        Each entry must have shape equal to the number of triads in that layer.
        If not yet built, call this after the first feature_map invocation to ensure schedules exist.
        """
        if not self._built:
            self.triad_alpha = [np.array([], dtype=float) for _ in range(self.layers)]
            return
        if len(layer_alphas) != self.layers:
            return
        ok = True
        for l in range(self.layers):
            if layer_alphas[l].shape != (len(self.layer_triads[l]),):
                ok = False
                break
        if ok:
            self.triad_alpha = [np.asarray(a, dtype=float) for a in layer_alphas]
        # If not ok, leave existing alphas unchanged
