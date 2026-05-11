import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Optional, Dict


class RIGODEFASFeatureMap(BaseFeatureMap):
    """RI-GO-DE-FAS feature map with circulant twirls and conservative angle cap.

    This implementation follows the provided design: per-layer amplitude RY re-uploads,
    three B-banks with circulant twirls (period p), two asymmetric CZ echo shells, and
    a parity echo via CNOT fan-in/uncompute. All channel angles are deterministically
    rescaled by a global factor to cap the worst-case per-gate angle at 1.2 rad.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of layers (depth). Defaults to 4.
        period (int, optional): circulant twirl period p. Defaults to 4.
        angle_cap (float, optional): cap for worst-case per-gate angle. Defaults to 1.2.
        parity_echo (bool, optional): enable parity echo block. Defaults to True.
        long_hop (Optional[int], optional): long-hop for the second CZ ring (coprime with n).
            If None, it is chosen automatically. Defaults to None.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        period: int = 4,
        angle_cap: float = 1.2,
        parity_echo: bool = True,
        long_hop: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.twirl_period: int = int(max(2, period))  # small period, default 4
        self.parity_echo: bool = bool(parity_echo)

        # Layer multiplier: m_l = min(1.6, 1 + 0.15*l)
        self.layer_growth: float = 0.15
        self.layer_cap: float = 1.6

        # Global deterministic scaling to enforce |Theta| <= angle_cap
        # Old worst-case at m_l,max * 0.60*pi; s_scale = cap / (1.6 * 0.60*pi)
        self.angle_cap: float = float(angle_cap)
        denom = self.layer_cap * 0.60 * np.pi
        self.s_scale: float = float(self.angle_cap / denom) if denom > 0 else 1.0

        # Channel constants (rescaled)
        self.theta_Z: float = self.s_scale * 0.60 * np.pi
        self.theta_Y: float = self.s_scale * 0.60 * np.pi
        self.theta_e1: float = self.s_scale * 0.45 * np.pi
        self.theta_e2: float = self.s_scale * 0.45 * np.pi
        self.theta_par: float = self.s_scale * 0.40 * np.pi

        # Circulant per-wire twirl base pattern over one period (False->H, True->H S^dagger)
        # H  => conjugates RZ to RX
        # HS => conjugates RZ to RY (we implement directly by choosing RX vs RY)
        # Build a period by alternating [H, HS] deterministically
        self._twirl_pattern = tuple((i % 2 == 1) for i in range(self.twirl_period))
        # True means use RY channel, False means use RX channel, per wire and layer shift.

        # Long hop for second CZ ring: choose smallest hop >=2 coprime with n
        self.long_hop: int = (
            int(long_hop)
            if long_hop is not None
            else self._choose_long_hop(self.n_qubits)
        )

        # Bank-specific cyclic offsets for row selection and multiplicity scheduling (deterministic)
        # These create fixed, rotation-equivariant shifts between banks within a layer.
        self._bank_offsets: Dict[str, int] = {
            "amp": 0,
            "b1": 2 % self.n_qubits if self.n_qubits > 0 else 0,
            "e1": 1 % self.n_qubits if self.n_qubits > 0 else 0,
            "b2": 3 % self.n_qubits if self.n_qubits > 0 else 0,
            "e2": 0,
            "b4": 1 % self.n_qubits if self.n_qubits > 0 else 0,
            "par": 2 % self.n_qubits if self.n_qubits > 0 else 0,
        }

    # ------------------------ helpers ------------------------
    def _choose_long_hop(self, n: int) -> int:
        if n <= 3:
            return 1
        for h in range(2, n):
            if math.gcd(h, n) == 1:
                return h
        return 1

    def _m_l(self, l: int) -> float:
        return float(min(self.layer_cap, 1.0 + self.layer_growth * l))

    def _twirl_axis_is_RY(self, q: int, l: int) -> bool:
        # Determine if the twirl maps RZ -> RY (True) or RZ -> RX (False)
        # index = (q + s_l) mod p, with s_l = l mod p
        if self.twirl_period <= 0:
            return False
        idx = (q + (l % self.twirl_period)) % self.twirl_period
        return self._twirl_pattern[idx]

    def _multiplicity(self, q_eff: int, t: int, r: int) -> int:
        # m_q = t + delta, where delta=1 for first r wires under the cyclic schedule
        return int(t + (1 if (q_eff % self.n_qubits) < r else 0))

    def _feature_indices(self, d: int, n: int, base: int, m_eff: int) -> np.ndarray:
        # Circulant row: indices = base + j*n (mod d), j=0..m_eff-1
        if m_eff <= 0:
            return np.array([], dtype=int)
        return np.array([(base + j * n) % d for j in range(m_eff)], dtype=int)

    def _channel_angle(self, x: np.ndarray, l: int, q: int, bank: str, theta_chan: float) -> float:
        # Deterministic, linear-in-x angle per wire and bank
        n = self.n_qubits
        d = int(x.size)
        if n <= 0 or d <= 0:
            return 0.0
        # dataset-dependent allocation numbers
        t = d // n
        r = d - n * t
        # layer multiplier
        m_l = self._m_l(l)
        # rotated wire index for bank scheduling
        bank_offset = self._bank_offsets.get(bank, 0)
        q_eff = (q + l + bank_offset) % n
        m_q = self._multiplicity(q_eff, t, r)
        m_eff = max(1, m_q)
        kappa = 1.0 / float(m_eff)
        # base index shift within features; circulant with layer and bank
        base_shift = (l * n + bank_offset * self.twirl_period) % d
        base = (q_eff + base_shift) % d
        idx = self._feature_indices(d=d, n=n, base=base, m_eff=m_eff)
        dot = float(np.mean(x[idx])) if idx.size > 0 else 0.0
        return float(m_l * theta_chan * kappa * dot)

    def _ring_cz(self, hop: int) -> None:
        n = self.n_qubits
        if n <= 1:
            return
        for i in range(n):
            j = (i + hop) % n
            if i != j:
                qml.CZ(wires=[i, j])

    # ------------------------ main circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the RI-GO-DE-FAS feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0,1].
        """
        # ensure 1D float array
        x = np.asarray(x, dtype=float).ravel()
        n = self.n_qubits
        d = int(x.size)
        if n <= 0 or d <= 0:
            return

        # Per-layer construction
        for l in range(self.n_layers):
            # 1) Amplitude re-upload: RY on all wires
            for q in range(n):
                theta = self._channel_angle(x=x, l=l, q=q, bank="amp", theta_chan=self.theta_Y)
                qml.RY(phi=theta, wires=q)

            # 2) B1 bank: B^\dagger RZ B -> RX or RY depending on circulant twirl
            for q in range(n):
                theta = self._channel_angle(x=x, l=l, q=q, bank="b1", theta_chan=self.theta_Z)
                if self._twirl_axis_is_RY(q=q, l=l):
                    qml.RY(phi=theta, wires=q)
                else:
                    qml.RX(phi=theta, wires=q)

            # 3) U_A: E1 -> RX(e1) -> E2
            self._ring_cz(hop=1)
            for q in range(n):
                theta = self._channel_angle(x=x, l=l, q=q, bank="e1", theta_chan=self.theta_e1)
                qml.RX(phi=theta, wires=q)
            self._ring_cz(hop=self.long_hop)

            # 4) B2 bank
            for q in range(n):
                theta = self._channel_angle(x=x, l=l, q=q, bank="b2", theta_chan=self.theta_Z)
                if self._twirl_axis_is_RY(q=q, l=l):
                    qml.RY(phi=theta, wires=q)
                else:
                    qml.RX(phi=theta, wires=q)

            # 5) U_B: E1 -> RY(e2) -> E2
            self._ring_cz(hop=1)
            for q in range(n):
                theta = self._channel_angle(x=x, l=l, q=q, bank="e2", theta_chan=self.theta_e2)
                qml.RY(phi=theta, wires=q)
            self._ring_cz(hop=self.long_hop)

            # 6) B4 bank
            for q in range(n):
                theta = self._channel_angle(x=x, l=l, q=q, bank="b4", theta_chan=self.theta_Z)
                if self._twirl_axis_is_RY(q=q, l=l):
                    qml.RY(phi=theta, wires=q)
                else:
                    qml.RX(phi=theta, wires=q)

            # 7) Parity echo (triplet fan-in), optional
            if self.parity_echo and n >= 3:
                start = l % 3  # rotate triplet grouping each layer
                num_triplets = n // 3
                for t_idx in range(num_triplets):
                    a = (start + 3 * t_idx) % n
                    b = (a + 1) % n
                    c = (a + 2) % n
                    qml.CNOT(wires=[a, c])
                    qml.CNOT(wires=[b, c])
                    theta = self._channel_angle(x=x, l=l, q=c, bank="par", theta_chan=self.theta_par)
                    qml.RZ(phi=theta, wires=c)
                    qml.CNOT(wires=[b, c])
                    qml.CNOT(wires=[a, c])
