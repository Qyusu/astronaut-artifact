import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Optional, Sequence, Dict


class RIGODEFAS2EFeatureMap(BaseFeatureMap):
    """RI-GO-DE-FAS-2E feature map (final): rotation-equivariant dual-echo with deterministic
    multi-twirls, count/L2+PCA compensators, and parity safety.

    Design choices
    - Linear, non-trainable encodings.
    - Deterministic ring CZ echoes (two hops) per layer.
    - Global twirl cycle per bank across layers; twirl implemented as axis selection for RZ-conjugation.
    - Compensator schemes: 'count' (default fallback) or 'l2pca' (uses provided PCA variances).
    - Per-layer multiplier m_l = 1 + 0.05*min(l, 4) (caps at 1.20).
    - Channel constants (radians):
        theta_Y = 0.40*pi,
        theta_Z for banks b1, b2, b4 = [0.48*pi, 0.50*pi, 0.46*pi],
        theta_e1 = theta_e2 = 0.30*pi,
        theta_par = 0.25*pi.

    Args:
        n_qubits (int): number of qubits (e.g., 10 for evaluation).
        n_layers (int, optional): circuit depth. Defaults to 5 (reaches multiplier cap at l=4).
        long_hop (Optional[int], optional): long-hop for the second CZ ring (coprime with n). If None,
            chosen deterministically. Defaults to None.
        compensator (str, optional): one of {'auto','count','l2pca'}. 'auto' uses 'l2pca' if pca_variances is
            provided, else 'count'. Defaults to 'auto'.
        pca_variances (Optional[Sequence[float]], optional): vector of PCA coordinate variances (length d=80).
            Used by 'l2pca' scheme; if None, 'count' is used. Defaults to None.
        parity_enabled (bool, optional): enable parity echo (triplets). Defaults to True.
        parity_cap_safety (float, optional): parity safety cap factor in (0,1], scales parity to keep
            worst-case angles ≤ safety*theta_par. Defaults to 0.95.
        twirl_cycle (Optional[Sequence[str]], optional): deterministic global twirl cycle over layers for
            Z-conjugation axis mapping. Entries from {'I','H','S','HS','SH','HSH'}. Defaults to
            ('H','S','HS','SH','HSH','I').
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 5,
        long_hop: Optional[int] = None,
        compensator: str = "auto",
        pca_variances: Optional[Sequence[float]] = None,
        parity_enabled: bool = True,
        parity_cap_safety: float = 0.95,
        twirl_cycle: Optional[Sequence[str]] = ("H", "S", "HS", "SH", "HSH", "I"),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)

        # Echo hop (second ring): choose smallest hop >=2 coprime with n
        self.long_hop: int = (
            int(long_hop)
            if long_hop is not None
            else self._choose_long_hop(self.n_qubits)
        )

        # Compensator scheme
        self._compensator_req: str = str(compensator).lower()
        self._pca_var: Optional[np.ndarray] = (
            np.asarray(pca_variances, dtype=float).ravel() if pca_variances is not None else None
        )

        # Banks and constants (radians)
        self.theta_Y: float = 0.40 * np.pi
        self.theta_Z_banks: Dict[str, float] = {"b1": 0.48 * np.pi, "b2": 0.50 * np.pi, "b4": 0.46 * np.pi}
        self.theta_e1: float = 0.30 * np.pi
        self.theta_e2: float = 0.30 * np.pi
        self.theta_par: float = 0.25 * np.pi

        # Layer multiplier settings
        self._ml_growth: float = 0.05
        self._ml_cap_idx: int = 4
        self._ml_cap_val: float = 1.0 + self._ml_growth * self._ml_cap_idx  # = 1.20

        # Parity safety scaling (deterministic, bank-agnostic)
        self.parity_enabled: bool = bool(parity_enabled)
        self.parity_cap_safety: float = float(np.clip(parity_cap_safety, 0.0, 1.0))
        # ensure worst-case m_l * theta_par * lambda_par <= safety * theta_par => lambda_par <= safety / m_l_max
        self.lambda_par: float = self.parity_cap_safety / max(1.0, self._ml_cap_val)

        # Global twirl cycle per bank across layers
        self._twirl_cycle = tuple(twirl_cycle) if twirl_cycle is not None else ("H", "S", "HS", "SH", "HSH", "I")
        # Twirl axis and sign tables: B^\dagger RZ B -> R_axis(sign*theta)
        self._twirl_axis_map: Dict[str, str] = {
            "I": "Z",
            "H": "X",
            "S": "Z",
            "HS": "Y",
            "SH": "X",
            "HSH": "Y",
        }
        self._twirl_sign_map: Dict[str, float] = {
            "I": 1.0,
            "H": 1.0,
            "S": 1.0,
            "HS": 1.0,
            "SH": 1.0,
            "HSH": -1.0,  # H Y H = -Y
        }

        # Bank-specific deterministic offsets for scheduling
        self._bank_offsets: Dict[str, int] = {
            "amp": 0,
            "b1": 0,
            "e1": 1 % max(1, self.n_qubits),
            "b2": 2 % max(1, self.n_qubits),
            "e2": 3 % max(1, self.n_qubits),
            "b4": 1 % max(1, self.n_qubits),
            "par": 2 % max(1, self.n_qubits),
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
        return float(1.0 + self._ml_growth * min(l, self._ml_cap_idx))

    def _ring_cz(self, hop: int) -> None:
        n = self.n_qubits
        if n <= 1:
            return
        for i in range(n):
            j = (i + hop) % n
            if i != j:
                qml.CZ(wires=[i, j])

    def _alloc_params(self, d: int) -> Dict[str, int]:
        n = self.n_qubits
        t = d // n if n > 0 else 0
        r = d - n * t if n > 0 else 0
        m_max = max(1, t + (1 if r > 0 else 0))
        return {"t": t, "r": r, "m_max": m_max}

    def _eff_wire(self, q: int, l: int, bank: str) -> int:
        return (q + l + self._bank_offsets.get(bank, 0)) % max(1, self.n_qubits)

    def _feature_indices(self, d: int, n: int, base: int, m_eff: int) -> np.ndarray:
        if m_eff <= 0:
            return np.array([], dtype=int)
        return np.array([(base + j * n) % d for j in range(m_eff)], dtype=int)

    def _u_dot_x(self, x: np.ndarray, idx: np.ndarray) -> float:
        if idx.size == 0:
            return 0.0
        # L1-normalized equal weights over selected indices => simple mean
        return float(np.mean(x[idx]))

    def _comp_scheme(self) -> str:
        if self._compensator_req == "auto":
            return "l2pca" if self._pca_var is not None else "count"
        return self._compensator_req

    def _kappa(self, scheme: str, m_eff: int, l: int, bank_theta: float, var_sum: float, m_max: int) -> float:
        # Deterministic κ selection per scheme; κ0 chosen to keep worst-case <= theta_bank (safety implicit via m_l cap)
        # m_l in [1, m_l_max]; u·x in [0,1].
        m_l_max = self._ml_cap_val
        if scheme == "count":
            return 1.0 / float(max(1, m_eff))
        elif scheme == "l2pca":
            # L2-only reduces to S = 1/sqrt(m); with PCA weights we use S = sqrt(sum(var))/m.
            m_eff = max(1, m_eff)
            if var_sum <= 0.0:
                # fallback to count if degenerate variances
                return 1.0 / float(m_eff)
            # κ_raw = κ0 / S = κ0 * m / sqrt(sum(var))
            # choose κ0 = 1 / (m_l_max * m_max) for a conservative cap
            kappa0 = 1.0 / (m_l_max * float(max(1, m_max)))
            return float(kappa0 * (m_eff / math.sqrt(var_sum)))
        else:
            # default: count
            return 1.0 / float(max(1, m_eff))

    def _bank_theta(self, bank: str) -> float:
        if bank == "amp":
            return self.theta_Y
        if bank in ("e1", "e2"):
            return self.theta_e1 if bank == "e1" else self.theta_e2
        if bank in self.theta_Z_banks:
            return self.theta_Z_banks[bank]
        if bank == "par":
            return self.theta_par * self.lambda_par
        return 0.0

    def _twirl_for(self, bank: str, l: int) -> str:
        # Deterministic choice per bank and layer using bank offset as shift inside the cycle
        if not self._twirl_cycle:
            return "H"
        idx = (l + (0 if bank not in ("b1", "b2", "b4") else ["b1", "b2", "b4"].index(bank))) % len(self._twirl_cycle)
        return self._twirl_cycle[idx]

    def _apply_axis_rot(self, axis: str, phi: float, wire: int) -> None:
        if axis == "X":
            qml.RX(phi=phi, wires=wire)
        elif axis == "Y":
            qml.RY(phi=phi, wires=wire)
        else:
            qml.RZ(phi=phi, wires=wire)

    def _angle_for(self, x: np.ndarray, l: int, q: int, bank: str) -> float:
        # Final linear angle: m_l * theta_bank * kappa * (u · x)
        n = self.n_qubits
        d = int(x.size)
        if n <= 0 or d <= 0:
            return 0.0
        alloc = self._alloc_params(d)
        t, r, m_max = alloc["t"], alloc["r"], alloc["m_max"]
        q_eff = self._eff_wire(q=q, l=l, bank=bank)
        m_q = t + (1 if (q_eff % n) < r else 0)
        m_eff = max(1, m_q)
        # base index and indices for u
        base_shift = (l * n + self._bank_offsets.get(bank, 0)) % d
        base = (q_eff + base_shift) % d
        idx = self._feature_indices(d=d, n=n, base=base, m_eff=m_eff)
        u_dot = self._u_dot_x(x=x, idx=idx)
        # compensator
        scheme = self._comp_scheme()
        var_sum = 0.0
        if scheme == "l2pca" and self._pca_var is not None:
            pv = self._pca_var
            if pv.size == d:
                var_sum = float(np.sum(pv[idx])) if idx.size > 0 else 0.0
            else:
                # size mismatch: fallback to count
                scheme = "count"
        theta_chan = self._bank_theta(bank)
        kappa = self._kappa(scheme=scheme, m_eff=m_eff, l=l, bank_theta=theta_chan, var_sum=var_sum, m_max=m_max)
        return float(self._m_l(l) * theta_chan * kappa * u_dot)

    # ------------------------ main circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the RI-GO-DE-FAS-2E feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0,1].
        """
        x = np.asarray(x, dtype=float).ravel()
        n = self.n_qubits
        d = int(x.size)
        if n <= 0 or d <= 0:
            return

        for l in range(self.n_layers):
            # 1) Amplitude re-upload: RY on all wires
            for q in range(n):
                phi = self._angle_for(x=x, l=l, q=q, bank="amp")
                qml.RY(phi=phi, wires=q)

            # 2) B1 bank: apply axis determined by twirl cycle
            b1_tw = self._twirl_for(bank="b1", l=l)
            axis1 = self._twirl_axis_map.get(b1_tw, "X")
            sgn1 = self._twirl_sign_map.get(b1_tw, 1.0)
            for q in range(n):
                phi = sgn1 * self._angle_for(x=x, l=l, q=q, bank="b1")
                self._apply_axis_rot(axis=axis1, phi=phi, wire=q)

            # 3) U_A: E1 -> RX(e1) -> E2
            self._ring_cz(hop=1)
            for q in range(n):
                phi = self._angle_for(x=x, l=l, q=q, bank="e1")
                qml.RX(phi=phi, wires=q)
            self._ring_cz(hop=self.long_hop)

            # 4) B2 bank
            b2_tw = self._twirl_for(bank="b2", l=l)
            axis2 = self._twirl_axis_map.get(b2_tw, "Y")
            sgn2 = self._twirl_sign_map.get(b2_tw, 1.0)
            for q in range(n):
                phi = sgn2 * self._angle_for(x=x, l=l, q=q, bank="b2")
                self._apply_axis_rot(axis=axis2, phi=phi, wire=q)

            # 5) U_B: E1 -> RY(e2) -> E2
            self._ring_cz(hop=1)
            for q in range(n):
                phi = self._angle_for(x=x, l=l, q=q, bank="e2")
                qml.RY(phi=phi, wires=q)
            self._ring_cz(hop=self.long_hop)

            # 6) B4 bank
            b4_tw = self._twirl_for(bank="b4", l=l)
            axis4 = self._twirl_axis_map.get(b4_tw, "X")
            sgn4 = self._twirl_sign_map.get(b4_tw, 1.0)
            for q in range(n):
                phi = sgn4 * self._angle_for(x=x, l=l, q=q, bank="b4")
                self._apply_axis_rot(axis=axis4, phi=phi, wire=q)

            # 7) Parity echo (triplets)
            if self.parity_enabled and n >= 3:
                start = l % 3  # rotate grouping deterministically
                num_triplets = n // 3
                for t_idx in range(num_triplets):
                    a = (start + 3 * t_idx) % n
                    b = (a + 1) % n
                    c = (a + 2) % n
                    qml.CNOT(wires=[a, c])
                    qml.CNOT(wires=[b, c])
                    phi = self._angle_for(x=x, l=l, q=c, bank="par")
                    qml.RZ(phi=phi, wires=c)
                    qml.CNOT(wires=[b, c])
                    qml.CNOT(wires=[a, c])
