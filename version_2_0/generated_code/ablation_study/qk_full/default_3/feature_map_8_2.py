import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, Sequence, List
import pennylane as qml


class SYK_HPMTv8_SlotCertified(BaseFeatureMap):
    """sY-K-HPMT-v8 feature map (Slot-Certified HIS with Q-Safe Slots, Certified LCGs, Y-Parity gadget).

    Design:
    - Per block: A(σ) -> RZ(τ) -> U_M -> RZ(τ2) -> U_M^† -> (optional Y-parity gadget) -> H^⊗Q -> CZ brickwork -> H^⊗Q
    - Q-safe slotting with S multiple of 20 s.t. S >= max(ceil(D/4), Q) and 4S >= D.
    - Certified additive LCGs modulo S for d1, d2, dY.
    - Four subchannels map 80-D data without aggregation when 4S=D; generic mapping uses modulo D for safety.

    Args:
        n_qubits (int): number of logical qubits Q.
        n_blocks (Optional[int]): number of blocks B. Default tuned for 10q: 8.
        kappa_scale (float): global scaling for rotation magnitudes (multiplies κ). Default 1.0.
        s_cycle (Optional[Sequence[float]]): tone cycle over blocks. Default [1, 1/sqrt(2), 1/2, 1/phi].
        K (int): insert Y-parity gadget every K blocks (at blocks b where (b+1) % K == 0). Default 6.
        m (int): size of Y-parity subset (odd). Default 3.

    Notes:
        - Input x must have shape (80,) with values typically in [0,1].
        - No measurements are performed; this builds a pure feature unitary.
    """

    _D: int = 80  # data dimension after PCA

    # σ schedule parameters (mod S)
    _SIGMA_Q_STRIDE: int = 7
    _SIGMA_B_OFFSET_STRIDE: int = 11

    # Certified LCGs modulo S (S multiple of 20) – full-period conditions satisfied
    _LCG_A1: int = 21
    _LCG_A2: int = 41
    _LCG_AY: int = 61
    _LCG_C: int = 1
    _LCG_D1_INIT: int = 13
    _LCG_D2_INIT: int = 29
    _LCG_DY_INIT: int = 41

    def __init__(
        self,
        n_qubits: int,
        n_blocks: Optional[int] = 8,
        kappa_scale: float = 1.0,
        s_cycle: Optional[Sequence[float]] = None,
        K: int = 6,
        m: int = 3,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.n_blocks: int = int(n_blocks) if n_blocks is not None else 8
        self.kappa_scale: float = float(kappa_scale)
        self.K: int = max(1, int(K))
        self.m: int = int(m)

        # s_b tones
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        default_s_cycle = [1.0, 1.0 / math.sqrt(2.0), 0.5, 1.0 / phi]
        self.s_cycle: List[float] = list(default_s_cycle if s_cycle is None else s_cycle)
        if len(self.s_cycle) == 0:
            self.s_cycle = list(default_s_cycle)

        # Select S = 20 * ceil(max(ceil(D/4), Q)/20), Q-safe and 4S >= D
        ceil_D4 = math.ceil(self._D / 4)
        base = max(ceil_D4, self.n_qubits)
        self.S: int = 20 * math.ceil(base / 20)

        # Precompute schedules over S slots
        self._sigma = np.zeros((self.n_blocks, self.n_qubits), dtype=int)
        self._tau = np.zeros_like(self._sigma)
        self._tau2 = np.zeros_like(self._sigma)
        self._dY = np.zeros((self.n_blocks,), dtype=int)
        self._precompute_schedules()

    # --------- schedule helpers ---------
    def _precompute_schedules(self) -> None:
        Q = self.n_qubits
        B = self.n_blocks
        S = self.S

        # LCG sequences for d1, d2, dY (1-based b for offsets)
        d1 = np.zeros(B, dtype=int)
        d2 = np.zeros(B, dtype=int)
        dY = np.zeros(B, dtype=int)
        d1[0] = self._LCG_D1_INIT % S
        d2[0] = self._LCG_D2_INIT % S
        dY[0] = self._LCG_DY_INIT % S
        for b in range(1, B):
            d1[b] = (self._LCG_A1 * d1[b - 1] + self._LCG_C) % S
            d2[b] = (self._LCG_A2 * d2[b - 1] + self._LCG_C) % S
            dY[b] = (self._LCG_AY * dY[b - 1] + self._LCG_C) % S
        self._dY = dY

        # σ, τ, τ2 (slots 0..S-1)
        for b in range(B):
            b1 = b + 1
            o_b = (self._SIGMA_B_OFFSET_STRIDE * b1) % S
            for q in range(Q):
                sig = (o_b + self._SIGMA_Q_STRIDE * q) % S
                self._sigma[b, q] = sig
                self._tau[b, q] = (sig + d1[b]) % S
                self._tau2[b, q] = (sig + d2[b]) % S

    # --------- building blocks ---------
    def _apply_all_h(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    def _apply_um(self) -> None:
        # two-layer CNOT brickwork
        Q = self.n_qubits
        for i in range(0, Q - 1, 2):
            qml.CNOT(wires=[i, i + 1])
        for i in range(1, Q - 1, 2):
            qml.CNOT(wires=[i, i + 1])

    def _apply_cz_brick(self) -> None:
        Q = self.n_qubits
        for i in range(0, Q - 1, 2):
            qml.CZ(wires=[i, i + 1])
        if Q % 2 == 1 and Q > 1:
            qml.CZ(wires=[Q - 1, 0])

    def _global_index(self, slot_index: int, subchannel: int) -> int:
        # j = slot_index + subchannel * S, mapped into range [0, D)
        j = int(slot_index) + int(subchannel) * self.S
        return j % self._D

    def _y_subset(self, b: int) -> List[int]:
        # Deterministic odd-sized subset of wires for Y-parity gadget.
        Q = self.n_qubits
        if Q <= 0:
            return []
        m_eff = min(self.m, Q)
        if m_eff % 2 == 0:
            m_eff = max(1, m_eff - 1)
        start = (2 * (b + 1)) % Q  # rotate with block index
        return [((start + t) % Q) for t in range(m_eff)]

    # --------- feature map ---------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data compressed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._D:
            raise ValueError(f"Expected x.shape == ({self._D},), got {x.shape}.")

        Q = self.n_qubits
        B = self.n_blocks
        S = self.S

        # Fixed base kappa (pi/2), with tempering via kappa_scale
        kappa = (math.pi / 2.0) * self.kappa_scale

        for b in range(B):
            s_b = float(self.s_cycle[b % len(self.s_cycle)])
            scale = kappa * s_b

            # A_{b,q}(κ s_b x_{σ}) checkerboard RX/RY, subchannel 0
            for q in range(Q):
                s0 = self._sigma[b, q]
                j = self._global_index(slot_index=s0, subchannel=0)
                angle = scale * float(x[j])
                if ((b + q) % 2) == 0:
                    qml.RX(phi=angle, wires=q)
                else:
                    qml.RY(phi=angle, wires=q)

            # RZ with τ (subchannel 1)
            for q in range(Q):
                s1 = self._tau[b, q]
                j = self._global_index(slot_index=s1, subchannel=1)
                qml.RZ(phi=scale * float(x[j]), wires=q)

            # U_M
            self._apply_um()

            # RZ with τ2 (subchannel 2)
            for q in range(Q):
                s2 = self._tau2[b, q]
                j = self._global_index(slot_index=s2, subchannel=2)
                qml.RZ(phi=scale * float(x[j]), wires=q)

            # U_M^†
            qml.adjoint(self._apply_um)()

            # Y-parity gadget every K blocks (subchannel 3)
            if ((b + 1) % self.K) == 0:
                subset = self._y_subset(b)
                if len(subset) > 0:
                    leader = subset[0]
                    sY = (self._sigma[b, leader] + self._dY[b]) % S
                    jY = self._global_index(slot_index=sY, subchannel=3)
                    theta_b = scale * float(x[jY])
                    # Apply rotation about tensor product of Y on the subset
                    pauli_word = "Y" * len(subset)
                    qml.PauliRot(theta=theta_b, pauli_word=pauli_word, wires=subset)

            # Diffuser: H -> CZ brickwork -> H
            self._apply_all_h()
            self._apply_cz_brick()
            self._apply_all_h()
