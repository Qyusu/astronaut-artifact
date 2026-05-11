import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, Tuple, Optional
import pennylane as qml


class RISSTEDualEngineV3FeatureMap(BaseFeatureMap):
    """RI-SSTE-DE v3: Modular-Mapped, Rotation-Equivariant Scale-Staggered Twirl & Echo Dual-Engine.

    Device independent and dynamic in n_qubits. Implements modular tiling to encode d=80 PCA features
    with exact cyclic permutation equivariance and near-uniform per-qubit multiplicity (max diff 1).

    Angles are deterministic linear functions of x with global scale gamma and per-layer multiplier m_l.
    Per-qubit L1 balancing (divide by local index count) equalizes angle magnitudes across wires.

    Defaults are chosen for strong accuracy on a 10-qubit noiseless simulator.

    Args:
        n_qubits (int): number of qubits.
        L (int, optional): number of layers. Defaults to 6.
        gamma (float, optional): global scaling factor for all uploaded angles. Defaults to 1.0.
        theta_y (float, optional): cap for initial RY embedding (radians). Defaults to 0.45*np.pi.
        theta_z_scales (Optional[Dict[int,float]], optional): caps for Z-banks s in {1,2,4} (radians).
            Defaults to {1:0.45*np.pi, 2:0.5*np.pi, 4:0.5*np.pi}.
        theta_e1 (float, optional): cap for echo-A RX angles (radians). Defaults to 0.35*np.pi.
        theta_e2 (float, optional): cap for echo-B RY angles (radians). Defaults to 0.35*np.pi.
        theta_par (float, optional): cap for parity Z-string angles (radians). Defaults to 0.35*np.pi.
        M (Optional[int], optional): number of disjoint parity strings per applicable layer. If None,
            set to max(1, n_qubits//5). Defaults to None.
        g_shift (int, optional): cyclic wire shift per layer (logical permutation). Defaults to 1.
        seed (int, optional): deterministic seed for setting per-bank base offsets. Defaults to 2025.
        l1_balance (bool, optional): enable per-qubit L1 normalization by local multiplicity. Defaults True.
    """

    D_LOGICAL: int = 80  # fixed PCA dimension

    def __init__(
        self,
        n_qubits: int,
        L: int = 6,
        gamma: float = 1.0,
        theta_y: float = 0.45 * np.pi,
        theta_z_scales: Optional[Dict[int, float]] = None,
        theta_e1: float = 0.35 * np.pi,
        theta_e2: float = 0.35 * np.pi,
        theta_par: float = 0.35 * np.pi,
        M: Optional[int] = None,
        g_shift: int = 1,
        seed: int = 2025,
        l1_balance: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.L: int = int(L)
        self.gamma: float = float(gamma)
        self.theta_y: float = float(theta_y)
        if theta_z_scales is None:
            self.theta_z_scales: Dict[int, float] = {1: 0.45 * np.pi, 2: 0.5 * np.pi, 4: 0.5 * np.pi}
        else:
            dflt = {1: 0.45 * np.pi, 2: 0.5 * np.pi, 4: 0.5 * np.pi}
            dflt.update(theta_z_scales)
            self.theta_z_scales = dflt
        self.theta_e1: float = float(theta_e1)
        self.theta_e2: float = float(theta_e2)
        self.theta_par: float = float(theta_par)
        self.g_shift: int = int(g_shift)
        self.seed: int = int(seed)
        self.l1_balance: bool = bool(l1_balance)

        # parity strings per layer (triplets by default)
        if M is None:
            self.M: int = max(1, self.n_qubits // 5)
        else:
            self.M: int = max(0, int(M))

        # hop for E2: smallest integer >= n/3 coprime with n
        self.h2: int = self._compute_h2(self.n_qubits)

        # per-bank base offsets (uniform across qubits; ensure determinism)
        self._banks = ["Y", "Z1", "Z2", "Z4", "E1", "E2", "PAR"]
        rng = np.random.default_rng(self.seed)
        self.base_offsets: Dict[str, int] = {b: int(rng.integers(0, max(1, self.n_qubits))) for b in self._banks}

        # per-bank layer deltas (staggered, co-prime-ish choices w.r.t n when possible)
        # Chosen to spread offsets over layers; fall back to 1 if n small
        self.layer_deltas: Dict[str, int] = {
            "Y": 1 if self.n_qubits == 0 else (1 % max(1, self.n_qubits)),
            "Z1": 2 if self.n_qubits >= 2 else 1,
            "Z2": 3 if self.n_qubits >= 3 else 1,
            "Z4": 5 if self.n_qubits >= 5 else 1,
            "E1": 4 if self.n_qubits >= 4 else 1,
            "E2": 6 if self.n_qubits >= 6 else 1,
            "PAR": 7 if self.n_qubits >= 7 else 1,
        }

    # -------------------- helpers --------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        return math.gcd(a, b)

    def _compute_h2(self, n: int) -> int:
        if n <= 2:
            return 1
        start = max(1, math.ceil(n / 3))
        for h in range(start, n):
            if math.gcd(h, n) == 1:
                return h
        return 1

    @staticmethod
    def _layer_multiplier(l: int) -> float:
        # m_l = 1 + 0.1 * min(l, 2) for l starting at 0; cap 1.2
        return float(min(1.2, 1.0 + 0.1 * min(l, 2)))

    @staticmethod
    def _twirl_axis(s: int, l: int) -> str:
        # Identical twirl on all qubits: HS if (s+l) even -> RZ conjugates to RY; else H -> RX
        return "Y" if ((s + l) % 2 == 0) else "X"

    def _counts_per_qubit(self, n: int, d: int, offset: int) -> np.ndarray:
        if n <= 0:
            return np.zeros(0, dtype=int)
        base = d // n
        rem = d % n
        counts = np.full(n, base, dtype=int)
        # the first 'rem' congruence classes (shifted by offset) have one extra
        for t in range(rem):
            counts[(offset + t) % n] += 1
        return counts

    def _modular_sum(self, x: np.ndarray, n: int, offset: int) -> np.ndarray:
        # sums over indices i in [0,d) assigned to each qubit q via (i - offset) % n == q
        d = min(self.D_LOGICAL, int(x.size))
        if n <= 0:
            return np.zeros(0)
        sums = np.zeros(n, dtype=float)
        # iterate via arithmetic progressions: i = offset + q + k*n
        for q in range(n):
            i = offset + q
            while i < d:
                sums[q] += float(x[i])
                i += n
        return sums

    def _angles_bank(self, x: np.ndarray, l: int, bank: str, cap: float) -> np.ndarray:
        n = self.n_qubits
        if n <= 0:
            return np.zeros(0)
        offset = (self.base_offsets[bank] + self.layer_deltas[bank] * l) % n
        sums = self._modular_sum(x=x, n=n, offset=offset)
        if self.l1_balance:
            counts = self._counts_per_qubit(n=n, d=min(self.D_LOGICAL, x.size), offset=offset).astype(float)
            counts[counts == 0.0] = 1.0
            sums = sums / counts
        scale = self.gamma * self._layer_multiplier(l) * float(cap)
        return scale * sums

    def _apply_entangler_ring(self, hop: int, wire_offset: int) -> None:
        n = self.n_qubits
        if n < 2:
            return
        hop = hop % n
        for i in range(n):
            j = (i + hop) % n
            wi = (i - wire_offset) % n
            wj = (j - wire_offset) % n
            if wi != wj:
                qml.CZ(wires=[wi, wj])

    # -------------------- feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare a fixed-length logical vector (pad/truncate to d=80 deterministically)
        xv = np.zeros(self.D_LOGICAL, dtype=float)
        x = np.asarray(x, dtype=float).ravel()
        m = min(self.D_LOGICAL, x.size)
        xv[:m] = x[:m]

        n = self.n_qubits
        if n <= 0:
            return

        wire_offset = 0  # implements cyclic permutation without explicit Permute

        for l in range(self.L):
            # 1) Initial amplitude upload via RY using modular sums (bank Y)
            thetas_y = self._angles_bank(x=xv, l=l, bank="Y", cap=self.theta_y)
            for q in range(n):
                qml.RY(phi=float(thetas_y[q]), wires=(q - wire_offset) % n)

            # 2) Z-bank at scale s=1 under twirl B1 -> RX or RY
            axis = self._twirl_axis(s=1, l=l)
            thetas_z1 = self._angles_bank(x=xv, l=l, bank="Z1", cap=self.theta_z_scales[1])
            for q in range(n):
                if axis == "X":
                    qml.RX(phi=float(thetas_z1[q]), wires=(q - wire_offset) % n)
                else:
                    qml.RY(phi=float(thetas_z1[q]), wires=(q - wire_offset) % n)

            # 3) Echo A: E2 -> RX(e1) -> E1
            self._apply_entangler_ring(hop=self.h2, wire_offset=wire_offset)
            thetas_e1 = self._angles_bank(x=xv, l=l, bank="E1", cap=self.theta_e1)
            for q in range(n):
                qml.RX(phi=float(thetas_e1[q]), wires=(q - wire_offset) % n)
            self._apply_entangler_ring(hop=1, wire_offset=wire_offset)

            # 4) Z-bank at scale s=2 under twirl B2
            axis = self._twirl_axis(s=2, l=l)
            thetas_z2 = self._angles_bank(x=xv, l=l, bank="Z2", cap=self.theta_z_scales[2])
            for q in range(n):
                if axis == "X":
                    qml.RX(phi=float(thetas_z2[q]), wires=(q - wire_offset) % n)
                else:
                    qml.RY(phi=float(thetas_z2[q]), wires=(q - wire_offset) % n)

            # 5) Echo B: E1 -> RY(e2) -> E2
            self._apply_entangler_ring(hop=1, wire_offset=wire_offset)
            thetas_e2 = self._angles_bank(x=xv, l=l, bank="E2", cap=self.theta_e2)
            for q in range(n):
                qml.RY(phi=float(thetas_e2[q]), wires=(q - wire_offset) % n)
            self._apply_entangler_ring(hop=self.h2, wire_offset=wire_offset)

            # 6) Z-bank at scale s=4 under twirl B4
            axis = self._twirl_axis(s=4, l=l)
            thetas_z4 = self._angles_bank(x=xv, l=l, bank="Z4", cap=self.theta_z_scales[4])
            for q in range(n):
                if axis == "X":
                    qml.RX(phi=float(thetas_z4[q]), wires=(q - wire_offset) % n)
                else:
                    qml.RY(phi=float(thetas_z4[q]), wires=(q - wire_offset) % n)

            # 7) Parity Z-strings (odd layers only); implement 3-qubit strings by CNOT ladder
            if (l % 2 == 1) and (n >= 3) and (self.M > 0):
                # angles for parity bank per qubit root
                thetas_par = self._angles_bank(x=xv, l=l, bank="PAR", cap=self.theta_par)
                used = set()
                # choose approximately uniform disjoint triplets
                stride = max(1, n // self.M)
                start = (l + self.base_offsets["PAR"]) % n
                placed = 0
                for j in range(n):  # safe upper bound
                    r = (start + j * stride) % n
                    t1 = (r + 1) % n
                    t2 = (r + 2) % n
                    if (r in used) or (t1 in used) or (t2 in used):
                        continue
                    used.update([r, t1, t2])
                    phi = float(thetas_par[r])
                    wr = (r - wire_offset) % n
                    wt1 = (t1 - wire_offset) % n
                    wt2 = (t2 - wire_offset) % n
                    qml.CNOT(wires=[wt1, wr])
                    qml.CNOT(wires=[wt2, wr])
                    qml.RZ(phi=phi, wires=wr)
                    qml.CNOT(wires=[wt2, wr])
                    qml.CNOT(wires=[wt1, wr])
                    placed += 1
                    if placed >= self.M:
                        break

            # 8) Logical cyclic shift for next layer
            if n > 0:
                wire_offset = (wire_offset + (self.g_shift % n)) % n
