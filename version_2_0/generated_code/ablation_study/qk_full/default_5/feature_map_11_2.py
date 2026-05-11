import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional
from math import gcd


class RIDoubleGlideFeatureMap(BaseFeatureMap):
    """RI-DOUBLE-GLIDE feature map (rotation-invariant dual echo with coverage selection).

    - Deterministic coverage parameter selection for d=80 using arithmetic design.
    - Dual-echo entanglers (nearest-neighbor and long-hop), with mid-layer glide indexing.
    - Linear, non-trainable encodings with layer gain and angle caps.

    Works for any number of qubits n_qubits >= 1. Defaults tuned for n_qubits=10.
    """

    # Fixed constants
    _X_DIM: int = 80
    _SEED_BASE: int = 9133  # used only for tiny deterministic dithers if needed

    def __init__(
        self,
        n_qubits: int,
        layers: int = 5,
        theta_y: float = 0.70 * np.pi,
        theta_z1: float = 0.60 * np.pi,
        theta_z2: float = 0.80 * np.pi,
        theta_par: float = 0.35 * np.pi,
        theta_e1: float = 0.40 * np.pi,
        theta_e2: float = 0.45 * np.pi,
    ) -> None:
        """Initialize RI-DOUBLE-GLIDE feature map.

        Args:
            n_qubits (int): number of qubits.
            layers (int, optional): number of circuit layers. Defaults to 5.
            theta_y (float, optional): cap for RY upload angles. Defaults to 0.70*pi.
            theta_z1 (float, optional): cap for first RZ stack. Defaults to 0.60*pi.
            theta_z2 (float, optional): cap for second RZ stack. Defaults to 0.80*pi.
            theta_par (float, optional): cap for parity-lift RZ. Defaults to 0.35*pi.
            theta_e1 (float, optional): cap for first echo channel (RX). Defaults to 0.40*pi.
            theta_e2 (float, optional): cap for second echo channel (RY). Defaults to 0.45*pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.layers: int = int(layers)
        self.theta_y: float = float(theta_y)
        self.theta_z1: float = float(theta_z1)
        self.theta_z2: float = float(theta_z2)
        self.theta_par: float = float(theta_par)
        self.theta_e1: float = float(theta_e1)
        self.theta_e2: float = float(theta_e2)

        # Derived integers for coverage
        self.d: int = self._X_DIM
        self.t: int = int(np.ceil(self.d / max(1, self.n_qubits)))  # canonical stride
        # select long-hop as nearest to n/3 coprime with n
        self.hop2: int = self._nearest_coprime(max(2, int(round(self.n_qubits / 3))), self.n_qubits)

        # Choose (p, tau_range) via deterministic coverage selection
        self.p: int
        self.tau_range: int
        self.p, self.tau_range = self._select_params(d=self.d, n=self.n_qubits, t=self.t)

        # alpha_s list (coprime to d)
        self._alphas: List[int] = [3, 7, 9]

    # -------------------- parameter selection and helpers --------------------
    def _nearest_coprime(self, target: int, n: int) -> int:
        if n <= 2:
            return 1 if n == 2 else 0
        target = int(max(1, min(n - 1, target)))
        if gcd(target, n) == 1:
            return target
        # search outward
        for dlt in range(1, n):
            for cand in (target - dlt, target + dlt):
                if 1 <= cand <= n - 1 and gcd(cand, n) == 1:
                    return cand
        # fallback
        for k in range(1, n):
            if gcd(k, n) == 1:
                return k
        return 1

    def _select_params(self, d: int, n: int, t: int) -> Tuple[int, int]:
        # Deterministic search for minimal tau_range with a coprime step p
        tau_upper_bound = min(d, max(1, t) * 2)
        coprimes = [p for p in range(1, d) if gcd(p, d) == 1]
        # Prefer small odd primes first
        coprimes.sort()
        best: Optional[Tuple[int, int]] = None
        for p in coprimes:
            for tau_range in range(1, tau_upper_bound + 1):
                if self._has_coverage(d=d, n=n, t=t, p=p, tau_range=tau_range):
                    best = (p, tau_range)
                    break
            if best is not None:
                break
        if best is None:
            # escalate to full range
            for p in coprimes:
                for tau_range in range(1, d + 1):
                    if self._has_coverage(d=d, n=n, t=t, p=p, tau_range=tau_range):
                        best = (p, tau_range)
                        break
                if best is not None:
                    break
        if best is None:
            # final fallback (guarantees coverage): p=1, tau_range=d
            return 1, d
        return best

    def _has_coverage(self, d: int, n: int, t: int, p: int, tau_range: int) -> bool:
        seen = np.zeros(d, dtype=bool)
        for q in range(max(1, n)):
            qt = (q * t) % d
            for tau in range(tau_range):
                b = (tau * p) % d
                idx = (qt + b) % d
                seen[idx] = True
        return bool(seen.all())

    def _beta(self, tau: int) -> int:
        return (int(tau) * self.p) % self.d

    def _r_index(self, alpha: int, l: int, q: int, tau: int, extra_shift: int = 0) -> int:
        return (q * self.t + alpha * l + self._beta(tau) + extra_shift) % self.d

    def _m_layer(self, l: int) -> float:
        return float(min(1.8, 1.0 + 0.2 * l))

    def _cap(self, val: float, cap: float) -> float:
        return float(np.clip(val, a_min=-cap, a_max=cap))

    def _unique_ring_pairs(self, hop: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n <= 1:
            return []
        hop = hop % n
        pairs = set()
        for q in range(n):
            r = (q + hop) % n
            if q != r:
                a, b = (q, r) if q < r else (r, q)
                pairs.add((a, b))
        return sorted(pairs)

    # -------------------- circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n <= 0:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size == self._X_DIM, "Input x must be of shape (80,)"
        x_c = x - 0.5  # center to zero mean

        # Precompute a constant glide offset in the input index space
        glide_shift_d = ((n // 2) * self.t) % self.d

        # Layer loop
        for l in range(self.layers):
            m_l = self._m_layer(l)

            # Twirl: period-2 Clifford pattern (HS alternation)
            if (l % 2) == 0:
                for q in range(n):
                    qml.Hadamard(wires=q)
            else:
                for q in range(n):
                    qml.S(wires=q)
                    qml.Hadamard(wires=q)

            # Local uploads (rotation-invariant circulant selectors)
            for q in range(n):
                # Choose tau streams deterministically
                tau_y = (q + 2 * l) % self.tau_range
                tau_z1 = (q + l) % self.tau_range
                tau_z2 = (3 * q + l) % self.tau_range

                r_y = self._r_index(alpha=self._alphas[0], l=l, q=q, tau=tau_y)
                r_z1 = self._r_index(alpha=self._alphas[1], l=l, q=q, tau=tau_z1)
                r_z2 = self._r_index(alpha=self._alphas[2], l=l, q=q, tau=tau_z2)

                ang_y = m_l * self.theta_y * float(x_c[r_y])
                ang_z1 = m_l * self.theta_z1 * float(x_c[r_z1])
                ang_z2 = m_l * self.theta_z2 * float(x_c[r_z2])

                qml.RY(phi=self._cap(ang_y, self.theta_y), wires=q)
                qml.RZ(phi=self._cap(ang_z1, self.theta_z1), wires=q)
                qml.RZ(phi=self._cap(ang_z2, self.theta_z2), wires=q)

                # Parity-lift on even logical positions only
                if ((q + l) % 2) == 0:
                    # Build a deterministic 3-index probe
                    r0 = r_z2
                    r1 = r_z1
                    r2 = r_y
                    aBx = (x_c[r0] - 2.0 * x_c[r1] + x_c[r2]) * 0.5
                    ang_par = m_l * self.theta_par * float(aBx)
                    qml.RZ(phi=self._cap(ang_par, self.theta_par), wires=q)

            # U_A: E2 — RX(Theta_e1) — E1
            pairs_E2 = self._unique_ring_pairs(hop=self.hop2 if n > 2 else 1)
            for (a, b) in pairs_E2:
                qml.CZ(wires=[a, b])
            for q in range(n):
                tau_e1 = (2 * q + l) % self.tau_range
                r_e1 = self._r_index(alpha=self._alphas[1], l=l, q=q, tau=tau_e1)
                ang_e1 = m_l * self.theta_e1 * float(x_c[r_e1])
                qml.RX(phi=self._cap(ang_e1, self.theta_e1), wires=q)
            pairs_E1 = self._unique_ring_pairs(hop=1 if n > 1 else 0)
            for (a, b) in pairs_E1:
                qml.CZ(wires=[a, b])

            # Mid-layer small Clifford to change basis before second echo
            for q in range(n):
                qml.Hadamard(wires=q)

            # U_B: E1 — RY(Theta_e2 with glide) — E2
            for (a, b) in pairs_E1:
                qml.CZ(wires=[a, b])
            for q in range(n):
                tau_e2 = (q + 3 * l) % self.tau_range
                r_e2 = self._r_index(alpha=self._alphas[2], l=l, q=q, tau=tau_e2, extra_shift=glide_shift_d)
                ang_e2 = m_l * self.theta_e2 * float(x_c[r_e2])
                qml.RY(phi=self._cap(ang_e2, self.theta_e2), wires=q)
            for (a, b) in pairs_E2:
                qml.CZ(wires=[a, b])
