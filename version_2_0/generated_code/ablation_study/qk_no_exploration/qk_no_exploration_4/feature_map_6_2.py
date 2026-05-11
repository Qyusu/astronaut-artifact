import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Dict, Optional
import pennylane as qml


class IDYZkZZSafeScaledFeatureMap(BaseFeatureMap):
    """ID–YZ–kZZ (Safe-Scaled, Normalized Rows, Device-Policy) feature map.

    - Linear, non-trainable data encoding with per-layer safe caps ensuring per-gate angles ≤ theta0.
    - Alternating Z/Y single-qubit channels with fixed mixers and data-dependent k=2 ZZ couplings.
    - Safe global scaling (g_safe = min(1, g)) or optional water-filling allocation across layers.
    - Works for any number of qubits; maps 80 logical features in parallel round-robin layers.

    Args:
        n_qubits (int): number of physical qubits
        reps (int, optional): number of repetitions of the whole logical stack. Defaults to 1.
        theta0 (float, optional): target per-gate worst-case angle cap (radians). Defaults to 0.20.
        delta (float, optional): tail-prob fallback cap coefficient. Defaults to 1e-3.
        S_single (float, optional): L2-sphere budget for single-qubit channel scales. Defaults to 1.0.
        S_zz (float, optional): L2-sphere budget for ZZ scales. Defaults to 0.5.
        allocation_mode (str, optional): 'safe' (g_safe scaling) or 'waterfill'. Defaults to 'safe'.
        include_idle (bool, optional): if True, include idle wires (>80) in fixed entanglers; else exclude. Defaults to False.
        phi_struct (float, optional): fixed structural ZZ entangler angle. Defaults to math.pi/4.
        gamma_x (float, optional): fixed RX mixer angle used in Z sublayer. Defaults to math.pi/2.
        gamma_y (float, optional): fixed RY mixer angle used in Y sublayer. Defaults to math.pi/3.

    Notes:
        - Input x must be shape (80,) with values in [0, 1]. Internally centered to x' = x - 0.5.
        - No trainable parameters; all angles are deterministic from hyperparameters.
    """

    def __init__(
        self,
        n_qubits: int,
        reps: int = 1,
        theta0: float = 0.20,
        delta: float = 1e-3,
        S_single: float = 1.0,
        S_zz: float = 0.5,
        allocation_mode: str = "safe",
        include_idle: bool = False,
        phi_struct: float = math.pi / 4.0,
        gamma_x: float = math.pi / 2.0,
        gamma_y: float = math.pi / 3.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.reps: int = max(1, int(reps))
        self.theta0: float = float(theta0)
        self.delta: float = float(delta)
        self.S_single: float = float(S_single)
        self.S_zz: float = float(S_zz)
        self.allocation_mode: str = str(allocation_mode).lower()
        if self.allocation_mode not in ("safe", "waterfill"):
            self.allocation_mode = "safe"
        self.include_idle: bool = bool(include_idle)
        self.phi_struct: float = float(phi_struct)
        self.gamma_x: float = float(gamma_x)
        self.gamma_y: float = float(gamma_y)

        # logical constants
        self.n_features: int = 80
        self.L0: int = int(math.ceil(self.n_features / self.n_qubits))

        # mapping and per-layer scalings
        self._layers_active: List[List[Tuple[int, int]]] = []  # per layer: list of (wire, feat_idx)
        self._alpha_layers: Optional[np.ndarray] = None
        self._beta_layers: Optional[np.ndarray] = None

        self._build_mapping()
        self._compute_scales()

    # ----------------------------- utilities -----------------------------
    def _build_mapping(self) -> None:
        """Construct per-layer mapping of features to wires (parallel round-robin)."""
        self._layers_active = []
        for l in range(self.L0):
            base = l * self.n_qubits
            active: List[Tuple[int, int]] = []
            for w in range(self.n_qubits):
                fi = base + w
                if fi < self.n_features:
                    active.append((w, fi))
            self._layers_active.append(active)

    @staticmethod
    def _cap_from_theta(theta0: float, M: float) -> float:
        if M <= 0.0:
            return 0.0
        return float(theta0 / (2.0 * math.pi * M))

    @staticmethod
    def _delta_cap(delta: float) -> float:
        # 1 / (2 sqrt(2) sqrt(-ln(delta/2)))
        val = max(1e-16, -math.log(max(1e-16, delta * 0.5)))
        return float(1.0 / (2.0 * math.sqrt(2.0) * math.sqrt(val)))

    @staticmethod
    def _allocate_scales(tilde: np.ndarray, S: float, mode: str) -> np.ndarray:
        tilde = np.asarray(tilde, dtype=float)
        m = tilde.size
        if m == 0 or S <= 0.0:
            return np.zeros_like(tilde)
        sum_sq = float(np.sum(tilde * tilde))
        if sum_sq <= S:
            return tilde.copy()
        if mode == "safe":
            g = math.sqrt(max(1e-16, S) / max(1e-16, sum_sq))
            g = min(1.0, g)  # safe scaling
            return g * tilde
        # water-filling over squared vars: find c in [0, max(tilde)] s.t. sum min(tilde_i, c)^2 = S
        lo, hi = 0.0, float(np.max(tilde))
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            s = float(np.sum(np.minimum(tilde, mid) ** 2))
            if s > S:
                hi = mid
            else:
                lo = mid
        c = 0.5 * (lo + hi)
        return np.minimum(tilde, c)

    def _compute_scales(self) -> None:
        """Compute per-layer alpha and beta scales under safe caps and allocation policy."""
        # For one-hot normalized rows: ||r||_1 = 1 => M_single = 1/2 for any active row
        # For k=2 ZZ vectors with entries 1/sqrt(2): ||h||_1 = sqrt(2) => M_zz = sqrt(2)/2
        delta_cap = self._delta_cap(self.delta)

        tilde_alpha: List[float] = []
        tilde_beta: List[float] = []
        for l, active in enumerate(self._layers_active):
            M_single = 0.5 if len(active) > 0 else 0.0
            M_zz = (math.sqrt(2.0) / 2.0) if len(active) >= 2 else 0.0
            a_cap = min(self._cap_from_theta(self.theta0, M_single), delta_cap) if M_single > 0 else 0.0
            b_cap = min(self._cap_from_theta(self.theta0, M_zz), delta_cap) if M_zz > 0 else 0.0
            tilde_alpha.append(a_cap)
            tilde_beta.append(b_cap)

        tilde_alpha = np.asarray(tilde_alpha, dtype=float)
        tilde_beta = np.asarray(tilde_beta, dtype=float)

        self._alpha_layers = self._allocate_scales(tilde_alpha, self.S_single, self.allocation_mode)
        self._beta_layers = self._allocate_scales(tilde_beta, self.S_zz, self.allocation_mode)

    # ----------------------------- circuit -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Validate and center input
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.shape[0] != 80:
            raise ValueError("Input x must be shape (80,)")
        xp = x - 0.5  # in [-0.5, 0.5]

        # Initial H layer (IQP-style sandwich)
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        for _rep in range(self.reps):
            for l, active in enumerate(self._layers_active):
                if len(active) == 0:
                    continue
                alpha_l = float(self._alpha_layers[l]) if self._alpha_layers is not None else 0.0
                beta_l = float(self._beta_layers[l]) if self._beta_layers is not None else 0.0

                # Determine structural entangler wires per device policy
                if self.include_idle:
                    struct_wires = list(range(self.n_qubits))
                else:
                    struct_wires = [w for (w, _) in active]

                # Z sublayer: structural entangler -> data ZZ(k=2) -> RZ -> RX mixer
                if len(struct_wires) >= 2:
                    for i in range(len(struct_wires)):
                        u = struct_wires[i]
                        v = struct_wires[(i + 1) % len(struct_wires)]
                        if u != v:
                            qml.IsingZZ(phi=self.phi_struct, wires=(u, v))

                # Data-dependent ZZ edges (matching) with alternating offset
                if len(active) >= 2 and beta_l > 0.0:
                    offset = l % 2
                    # indices in active list to pair: (offset+2k, offset+2k+1)
                    start = offset
                    end = len(active) - 1
                    for k in range(start, end, 2):
                        (i_wire, fi) = active[k]
                        (j_wire, fj) = active[k + 1]
                        hx = (float(xp[fi]) + float(xp[fj])) / math.sqrt(2.0)
                        phi_zz = 2.0 * math.pi * beta_l * hx
                        qml.IsingZZ(phi=phi_zz, wires=(i_wire, j_wire))

                # Per-wire RZ encoding
                if alpha_l > 0.0:
                    for (w, fi) in active:
                        phi_z = 2.0 * math.pi * alpha_l * float(xp[fi])
                        qml.RZ(phi=phi_z, wires=w)

                # RX mixer on active wires
                for (w, _) in active:
                    qml.RX(phi=self.gamma_x, wires=w)

                # Y sublayer: structural entangler -> data ZZ(k=2) -> RY -> RY mixer
                if len(struct_wires) >= 2:
                    for i in range(len(struct_wires)):
                        u = struct_wires[i]
                        v = struct_wires[(i + 1) % len(struct_wires)]
                        if u != v:
                            qml.IsingZZ(phi=self.phi_struct, wires=(u, v))

                if len(active) >= 2 and beta_l > 0.0:
                    offset = (l + 1) % 2  # alternate relative to Z sublayer
                    start = offset
                    end = len(active) - 1
                    for k in range(start, end, 2):
                        (i_wire, fi) = active[k]
                        (j_wire, fj) = active[k + 1]
                        hx = (float(xp[fi]) + float(xp[fj])) / math.sqrt(2.0)
                        phi_zz = 2.0 * math.pi * beta_l * hx
                        qml.IsingZZ(phi=phi_zz, wires=(i_wire, j_wire))

                if alpha_l > 0.0:
                    for (w, fi) in active:
                        phi_y = 2.0 * math.pi * alpha_l * float(xp[fi])
                        qml.RY(phi=phi_y, wires=w)

                for (w, _) in active:
                    qml.RY(phi=self.gamma_y, wires=w)

        # Final H layer
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)
