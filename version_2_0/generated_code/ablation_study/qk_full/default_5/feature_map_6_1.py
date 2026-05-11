import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List
import math


class TMGraceFeatureMapV12(BaseFeatureMap):
    """TM‑GRACE v1.2 — balanced coverage & robust diagnostics feature map.

    Deterministic, depth-aware, time-multiplexed linear angle encoding with
    basis twirls, local and long-range CZ patterns, and sparse orthogonal mixing fallback.

    Args:
        n_qubits (int): number of qubits
        L (Optional[int]): number of layers (depth). If None, set deterministically
            using recommended practical values: {6:10, 8:10, 10:8}; otherwise L_min=ceil(d/n) is used if larger.
        epsilon (float): linear layer-scaling slope for m_l = min(1 + epsilon*l, cap)
        theta_y (float): safe angle cap for RY channel (radians)
        theta_z (float): safe angle cap for RZ channel (radians)
        theta_e (float): safe angle cap for RX echo channel (radians)
        w_loc (int): number of local CZ steps in E1 (e.g., 1..w_loc on a ring)
        enable_e2 (bool): enable long-range CZ chords (E2)
        use_sparse_e2 (bool): use disjoint matching (even q only) for E2 to reduce per-round load
        stagger_e2 (bool): stagger E2 steps across layers to avoid peak rounds
        twirl (bool): enable basis twirls B in {I, H, S·H} for Z-encodings
        cap (float): upper cap for m_l schedule
    """

    def __init__(
        self,
        n_qubits: int,
        L: Optional[int] = None,
        epsilon: float = 0.05,
        theta_y: float = 0.45 * np.pi,
        theta_z: float = 0.50 * np.pi,
        theta_e: float = 0.35 * np.pi,
        w_loc: int = 2,
        enable_e2: bool = True,
        use_sparse_e2: bool = True,
        stagger_e2: bool = True,
        twirl: bool = True,
        cap: float = 1.3,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        # depth selection with deterministic recommendations
        self.L_recommended = {6: 10, 8: 10, 10: 8}
        self.L: int = L if L is not None else self.L_recommended.get(n_qubits, max(1, math.ceil(80 / max(1, n_qubits))))
        self.epsilon: float = float(epsilon)
        self.theta_y: float = float(theta_y)
        self.theta_z: float = float(theta_z)
        self.theta_e: float = float(theta_e)
        self.cap: float = float(cap)
        # entanglers
        self.w_loc: int = int(w_loc)
        self.enable_e2: bool = bool(enable_e2)
        self.use_sparse_e2: bool = bool(use_sparse_e2)
        self.stagger_e2: bool = bool(stagger_e2)
        self.twirl: bool = bool(twirl)
        # deterministic mixing shifts (used only if L < L_min)
        self._mix_shifts: List[int] = [7, 11, 13]
        # Z-channel multi-scale taps (s in {1,2,4})
        self._z_taps: List[int] = [1, 2, 4]

    # ---------------------- helpers ----------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        return math.gcd(a, b)

    @staticmethod
    def _first_coprime_candidate(d: int, candidates: List[int]) -> int:
        for c in candidates:
            if math.gcd(c, d) == 1:
                return c
        # fallback to 1 if none (degenerate); coverage will still proceed
        return 1

    @staticmethod
    def _finite(v: float) -> float:
        # sanitize to avoid NaN/inf-driven numerical warnings in simulators
        return float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))

    def _idx_base(self, l: int, q: int, d: int, s_layer: int) -> int:
        # time-multiplexed deterministic index; uses uploads in lexical order then scrambles by a coprime step
        return ((l * self.n_qubits + q) * s_layer) % d

    def _feature_val(self, x: np.ndarray, j: int, d: int, l: int, mixing_on: bool) -> float:
        if not mixing_on:
            return self._finite(float(x[j]))
        # sparse orthogonal mixing fallback; cycle deterministic shifts
        s_mix = self._mix_shifts[l % len(self._mix_shifts)] % d
        jp = (j + s_mix) % d
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        vj = self._finite(float(x[j]))
        vjp = self._finite(float(x[jp]))
        return inv_sqrt2 * (vj - vjp)

    def _apply_twirled_rz(self, theta: float, wire: int, mode: int) -> None:
        # mode in {0,1,2} -> {I, H, S·H}
        if not self.twirl or mode == 0:
            qml.RZ(phi=theta, wires=wire)
            return
        if mode == 1:
            qml.Hadamard(wires=wire)
            qml.RZ(phi=theta, wires=wire)
            qml.Hadamard(wires=wire)
            return
        # mode == 2 -> S then H, sandwich
        qml.S(wires=wire)
        qml.Hadamard(wires=wire)
        qml.RZ(phi=theta, wires=wire)
        qml.Hadamard(wires=wire)
        qml.adjoint(qml.S)(wires=wire)

    def _apply_e1(self) -> None:
        # Local ring CZs for steps 1..w_loc; apply each unique edge once
        n = self.n_qubits
        if n < 2 or self.w_loc <= 0:
            return
        for t in range(1, self.w_loc + 1):
            for q in range(n):
                q2 = (q + t) % n
                if q < q2:
                    qml.CZ(wires=[q, q2])

    def _e2_steps_for_layer(self, l: int, n: int) -> List[int]:
        # default deterministic step cycle: ceil(n/3), ceil(n/2), ceil(n/4)
        cycle = [int(math.ceil(n / 3)), int(math.ceil(n / 2)), int(math.ceil(n / 4))]
        # remove zeros and duplicates while preserving order
        seen = set()
        step_cycle = []
        for s in cycle:
            if s > 0 and s not in seen:
                step_cycle.append(s)
                seen.add(s)
        if not self.stagger_e2:
            return step_cycle[:1] if step_cycle else []
        # stagger pattern: odd l -> step_cycle[0]; even l -> step_cycle[1] if exists; every 3rd layer include step_cycle[2]
        steps = []
        if step_cycle:
            base = step_cycle[0] if (l % 2 == 1 or len(step_cycle) == 1) else (step_cycle[1] if len(step_cycle) > 1 else step_cycle[0])
            steps.append(base)
            if len(step_cycle) > 2 and (l % 3 == 2):
                steps.append(step_cycle[2])
        return steps

    def _apply_e2(self, l: int) -> None:
        if not self.enable_e2 or self.n_qubits < 2:
            return
        n = self.n_qubits
        steps = self._e2_steps_for_layer(l=l, n=n)
        # skip duplicates with E1 steps
        steps = [s for s in steps if s not in range(1, self.w_loc + 1)]
        if not steps:
            return
        for s in steps:
            if self.use_sparse_e2:
                # disjoint matching: even q only
                for q in range(0, n, 2):
                    q2 = (q + s) % n
                    if q != q2:
                        qml.CZ(wires=[q, q2])
            else:
                # full unique edges for this step
                for q in range(n):
                    q2 = (q + s) % n
                    if q < q2:
                        qml.CZ(wires=[q, q2])

    # ---------------------- main feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of TM‑GRACE v1.2 feature map.
        The input data is a sample compressed to d features (default MNIST PCA d=80).

        Args:
            x (np.ndarray): input data shape is (d,).
        """
        # dynamic dimension and deterministic coprime layer step
        d: int = int(x.shape[0])
        d = max(1, d)
        s_layer = self._first_coprime_candidate(d=d, candidates=[7, 11, 13, 17, 19, 23, 29, 31, 37, 41])

        # practical safeguard: ensure L not trivially below L_min unless user intends mixing fallback
        L_min = math.ceil(d / max(1, self.n_qubits))
        L = self.L if self.L > 0 else 1
        mixing_on = L < L_min

        # safe scales (rows L1-normalized, so bound by caps)
        sY = self.theta_y / self.cap
        sZ = self.theta_z / self.cap
        sE = self.theta_e / self.cap

        # per-layer construction
        for l in range(L):
            m_l = min(1.0 + self.epsilon * (l + 1), self.cap)

            # RY channel (amplitude encoding surrogate)
            for q in range(self.n_qubits):
                j = self._idx_base(l=l, q=q, d=d, s_layer=s_layer)
                val = self._feature_val(x=x, j=j, d=d, l=l, mixing_on=mixing_on)
                theta_y = m_l * sY * val
                qml.RY(phi=theta_y, wires=q)

            # Z-channel with basis twirls and three taps s in {1,2,4}
            for q in range(self.n_qubits):
                j0 = self._idx_base(l=l, q=q, d=d, s_layer=s_layer)
                for s in self._z_taps:
                    js = (j0 + s * (l + 1)) % d
                    val = self._feature_val(x=x, j=js, d=d, l=l, mixing_on=mixing_on)
                    theta_z = m_l * sZ * val
                    mode = (q + l + s) % 3
                    self._apply_twirled_rz(theta=theta_z, wire=q, mode=mode)

            # local entanglers E1
            self._apply_e1()

            # RX echo channel between E1 and E2
            for q in range(self.n_qubits):
                j0 = self._idx_base(l=l, q=q, d=d, s_layer=s_layer)
                # deterministic offset for echo channel
                je = (j0 + (d // 2 + 3)) % d
                val = self._feature_val(x=x, j=je, d=d, l=l, mixing_on=mixing_on)
                theta_e = m_l * sE * val
                qml.RX(phi=theta_e, wires=q)

            # long-range entanglers E2 (optional)
            self._apply_e2(l=l)
