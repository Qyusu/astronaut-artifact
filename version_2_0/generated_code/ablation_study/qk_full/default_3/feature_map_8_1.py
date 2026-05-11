import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Optional, Sequence


class HPMTv8OrderLCGHybridPermKcycleGuarded(BaseFeatureMap):
    """HPMT-v8-OrderLCG-HybridPerm-Kcycle-Guarded feature map.

    Deterministic, depth-efficient, and qubit-agnostic feature map implementing:
    - A per-block sequence: [H^⊗Q -> brickwork CZ -> H^⊗Q] diffuser
    - Two-layer CNOT brickwork U_M and its adjoint sandwiching RZ parity uploads
    - Checkerboard RX/RY uploads
    - Hybrid index schedules (additive LCG for τ, linear-permutation family for τ2)

    Args:
        n_qubits (int): number of qubits (dynamic, any positive integer)
        n_blocks (Optional[int]): number of repeating blocks B. If None, set to
            max(3, ceil(80/(3*n_qubits))) to roughly cover all 80 features once with
            triple uploads (σ, τ, τ2) while keeping depth shallow.
        kappa_scale (float): global scale applied to κ_b; core control to temper kernel.
        s_cycle (Optional[Sequence[float]]): tone cycle s_b. Default [1.0, 1/sqrt(2), 1/2, 1/φ].
        use_ols_fallback (bool): if True, τ2 uses CRT-based orthogonal Latin-square permutation
            family instead of linear-permutation family over Z_80.

    Notes:
        - Input x must be shape (80,), values in [0,1].
        - No measurements performed here; this builds only the unitary feature map.
    """

    # constants for schedules
    _DIM_FEATURES: int = 80
    _SIGMA_Q_STRIDE: int = 7
    _SIGMA_B_OFFSET_STRIDE: int = 11

    _LCG_A: int = 21
    _LCG_C: int = 1
    _LCG_MOD: int = 80
    _LCG_D1_INIT: int = 13

    # linear permutation family multipliers a_b in U(80)
    _UNITS_80 = [1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39]
    _TAU2_OFFSET_STRIDE: int = 13

    # CRT fallback groups U(16), U(5)
    _U16 = [1, 3, 5, 7, 9, 11, 13, 15]
    _U5 = [1, 2, 3, 4]

    def __init__(
        self,
        n_qubits: int,
        n_blocks: Optional[int] = None,
        kappa_scale: float = 1.0,
        s_cycle: Optional[Sequence[float]] = None,
        use_ols_fallback: bool = False,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.kappa_scale: float = float(kappa_scale)
        self.use_ols_fallback: bool = bool(use_ols_fallback)

        # tone cycle defaults
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        default_s_cycle = [1.0, 1.0 / math.sqrt(2.0), 0.5, 1.0 / phi]
        self.s_cycle = list(default_s_cycle if s_cycle is None else s_cycle)
        if len(self.s_cycle) == 0:
            self.s_cycle = list(default_s_cycle)

        # default block count: cover ~80 features with 3 uploads per qubit per block
        if n_blocks is None:
            base = math.ceil(self._DIM_FEATURES / (3 * max(1, n_qubits)))
            self.n_blocks: int = max(3, base)
        else:
            self.n_blocks: int = max(1, int(n_blocks))

        # precompute schedules σ_b, τ_b, τ2_b for all blocks and wires
        self._sigma_idx = np.zeros((self.n_blocks, self.n_qubits), dtype=int)
        self._tau_idx = np.zeros_like(self._sigma_idx)
        self._tau2_idx = np.zeros_like(self._sigma_idx)
        self._precompute_schedules()

    # -------------------- schedule helpers --------------------
    def _precompute_schedules(self) -> None:
        Q = self.n_qubits
        B = self.n_blocks
        modN = self._DIM_FEATURES

        # σ_b(q) = (o_b + 7q) mod 80, o_b = (11b) mod 80, with b in [1..B]
        # τ uses LCG: d1_{b+1} = (21 d1_b + 1) mod 80, d1_0 = 13
        d1 = [0] * B
        d1[0] = self._LCG_D1_INIT % modN
        for b in range(1, B):
            d1[b] = (self._LCG_A * d1[b - 1] + self._LCG_C) % modN

        for b in range(B):
            b1 = b + 1  # 1-based for formulas
            o_b = (self._SIGMA_B_OFFSET_STRIDE * b1) % modN
            for q in range(Q):
                sig = (o_b + self._SIGMA_Q_STRIDE * q) % modN
                self._sigma_idx[b, q] = sig
                self._tau_idx[b, q] = (sig + d1[b]) % modN

        # τ2 default: linear permutation family over Z_80
        if not self.use_ols_fallback:
            for b in range(B):
                b1 = b + 1
                a_b = self._UNITS_80[b % len(self._UNITS_80)]
                o2_b = (self._TAU2_OFFSET_STRIDE * b1) % modN
                for q in range(Q):
                    sig = self._sigma_idx[b, q]
                    self._tau2_idx[b, q] = (a_b * sig + o2_b) % modN
        else:
            # CRT-based orthogonal Latin square fallback
            # Index i ↔ (u, v) with i = u + 16*v, u in Z_16, v in Z_5
            for b in range(B):
                a1 = self._U16[b % len(self._U16)]
                a2 = self._U5[b % len(self._U5)]
                b1 = (3 * (b + 1)) % 16
                b2 = (2 * (b + 1)) % 5
                for q in range(Q):
                    i = int(self._sigma_idx[b, q])
                    u = i % 16
                    v = i // 16
                    u_p = (a1 * u + b1) % 16
                    v_p = (a2 * v + b2) % 5
                    self._tau2_idx[b, q] = int(u_p + 16 * v_p)

    # -------------------- circuit building blocks --------------------
    def _apply_all_hadamards(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    def _apply_U_M(self) -> None:
        # Two-layer CNOT brickwork
        Q = self.n_qubits
        # layer 1: (0,1), (2,3), ...
        for i in range(0, Q - 1, 2):
            qml.CNOT(wires=[i, i + 1])
        # layer 2: (1,2), (3,4), ...
        for i in range(1, Q - 1, 2):
            qml.CNOT(wires=[i, i + 1])

    def _apply_cz_brickwork(self) -> None:
        Q = self.n_qubits
        for i in range(0, Q - 1, 2):
            qml.CZ(wires=[i, i + 1])
        # ring closure if Q is odd
        if Q % 2 == 1 and Q > 1:
            qml.CZ(wires=[Q - 1, 0])

    # -------------------- feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # safety: ensure 1D length-80 numeric array
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._DIM_FEATURES:
            raise ValueError(f"Expected x.shape == ({self._DIM_FEATURES},), got {x.shape}.")

        Q = self.n_qubits
        alpha = 1.0 / ((1.0 + math.sqrt(5.0)) / 2.0)  # 1/phi

        for b in range(self.n_blocks):
            # κ_b = π * frac((b+1)*α) with global tempering
            frac = ((b + 1) * alpha) % 1.0
            kappa_b = math.pi * frac * self.kappa_scale
            s_b = float(self.s_cycle[b % len(self.s_cycle)])
            scale = kappa_b * s_b

            # A_{b,q} checkerboard with σ indices
            for q in range(Q):
                angle = scale * float(x[int(self._sigma_idx[b, q])])
                if ((b + q) % 2) == 0:
                    qml.RX(phi=angle, wires=q)
                else:
                    qml.RY(phi=angle, wires=q)

            # RZ with τ indices
            for q in range(Q):
                angle = scale * float(x[int(self._tau_idx[b, q])])
                qml.RZ(phi=angle, wires=q)

            # U_M
            self._apply_U_M()

            # parity RZ with τ2 indices
            for q in range(Q):
                angle = scale * float(x[int(self._tau2_idx[b, q])])
                qml.RZ(phi=angle, wires=q)

            # U_M†
            qml.adjoint(self._apply_U_M)()

            # H^⊗Q -> CZ brickwork -> H^⊗Q
            self._apply_all_hadamards()
            self._apply_cz_brickwork()
            self._apply_all_hadamards()
