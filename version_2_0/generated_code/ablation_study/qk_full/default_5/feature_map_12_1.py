# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RIDoubleGlideGOParEchoFeatureMap(BaseFeatureMap):
    """RI-DOUBLE-GLIDE-GO-ParEcho feature map (device-independent, multiplicity-balanced, embedding-aware).

    This implementation follows the design intent using deterministic, non-trainable linear encodings,
    circulant sparse banks, dual echo blocks, multi-scale twirled Z-banks, and parity echoes.

    The construction is independent of the number of qubits (n_qubits) and dynamically adapts entanglers
    to any given n_qubits. Angles are linear functions of the 80-D PCA input vector x in [0, 1].

    Args:
        n_qubits (int): number of physical qubits
        L (int, optional): number of layers (depth). Defaults to 4.
        theta_y (float, optional): cap for initial RY embedding. Defaults to np.pi/2.
        theta_z_scales (Optional[Dict[int, float]], optional): caps for Z-banks at scales {1,2,4}.
            Defaults to {1: 0.9*pi/2, 2: 0.95*pi/2, 4: 1.0*pi/2}.
        theta_e1 (float, optional): cap for RX angles inside U_A echo. Defaults to 0.6*pi/2.
        theta_e2 (float, optional): cap for RY angles inside U_B echo. Defaults to 0.6*pi/2.
        theta_par (float, optional): cap for parity echo angles. Defaults to 0.7*pi/2.
        M (Optional[int], optional): number of parity roots per layer. If None, set to min(2, n_qubits//3).
            Defaults to None.
        g (int, optional): logical cyclic shift per layer (GO permutation). Defaults to 1.
        r_seed (int, optional): deterministic seed for layer-wise bank offsets. Defaults to 3.

    Notes:
        - All parameters are deterministic and non-trainable.
        - No measurements are performed inside the feature map.
        - When n_qubits < 3, parity echoes are skipped (no valid 3-qubit triple).
    """

    # fixed logical dimension (PCA80)
    D_LOGICAL: int = 80

    # fixed per-bank sparsities (k)
    K_Y: int = 4
    K_S: int = 5  # for each s in {1,2,4}
    K_E: int = 5  # echo banks
    K_PAR: int = 4

    # fixed circulant strides (coprime with 80)
    STRIDE_Y: int = 7
    STRIDE_S: Dict[int, int] = {1: 13, 2: 17, 4: 19}
    STRIDE_E: int = 23
    STRIDE_PAR: int = 29

    # distinct per-bank deterministic beta seeds
    BETA_SEEDS: Dict[str, int] = {
        "Wy": 11,
        "A1": 13,
        "A2": 17,
        "A4": 19,
        "We1": 23,
        "We2": 29,
        "Par": 31,
    }

    def __init__(
        self,
        n_qubits: int,
        L: int = 4,
        theta_y: float = np.pi / 2,
        theta_z_scales: Optional[Dict[int, float]] = None,
        theta_e1: float = 0.6 * (np.pi / 2),
        theta_e2: float = 0.6 * (np.pi / 2),
        theta_par: float = 0.7 * (np.pi / 2),
        M: Optional[int] = None,
        g: int = 1,
        r_seed: int = 3,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = int(L)
        self.theta_y: float = float(theta_y)
        if theta_z_scales is None:
            self.theta_z_scales: Dict[int, float] = {1: 0.9 * (np.pi / 2), 2: 0.95 * (np.pi / 2), 4: 1.0 * (np.pi / 2)}
        else:
            # ensure required keys exist; fill missing with sensible defaults
            defaults = {1: 0.9 * (np.pi / 2), 2: 0.95 * (np.pi / 2), 4: 1.0 * (np.pi / 2)}
            d = defaults.copy()
            d.update(theta_z_scales)
            self.theta_z_scales = d
        self.theta_e1: float = float(theta_e1)
        self.theta_e2: float = float(theta_e2)
        self.theta_par: float = float(theta_par)
        # parity roots per layer; if None, set adaptively
        if M is None:
            self.M: int = max(0, min(2, self.n_qubits // 3))
        else:
            self.M: int = max(0, int(M))
        self.g: int = int(g)
        self.r_seed: int = int(r_seed)

        # compute hop h2: smallest integer >= n/3 coprime with n; fallback to 1
        self.h2: int = self._compute_h2(self.n_qubits)

        # compute total rows R per bank given sparsity k and L so that R*k divisible by D_LOGICAL
        self.R_banks: Dict[str, int] = self._compute_bank_rows()

    # ------------------------ helpers ------------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        return math.gcd(a, b)

    @staticmethod
    def _lcm(a: int, b: int) -> int:
        return abs(a * b) // math.gcd(a, b) if a and b else 0

    def _compute_h2(self, n: int) -> int:
        if n <= 2:
            return 1
        start = max(1, math.ceil(n / 3))
        for h in range(start, n):
            if math.gcd(h, n) == 1:
                return h
        return 1

    def _compute_R(self, k: int, L: int) -> int:
        # minimal R s.t. R % L == 0 and (R*k) % D == 0
        D = self.D_LOGICAL
        need = D // self._gcd(D, k)
        return self._lcm(need, L)

    def _compute_bank_rows(self) -> Dict[str, int]:
        R = {}
        R["Wy"] = self._compute_R(self.K_Y, self.L)
        R["A1"] = self._compute_R(self.K_S, self.L)
        R["A2"] = self._compute_R(self.K_S, self.L)
        R["A4"] = self._compute_R(self.K_S, self.L)
        R["We1"] = self._compute_R(self.K_E, self.L)
        R["We2"] = self._compute_R(self.K_E, self.L)
        R["Par"] = self._compute_R(self.K_PAR, self.L)
        return R

    def _layer_multiplier(self, l: int) -> float:
        # m_l = 1 + 0.15*l, capped at 1.6
        return float(min(1.6, 1.0 + 0.15 * l))

    def _twirl_axis(self, s: int, l: int) -> str:
        # B_s^{(l)} = HS if (s+l) even else H; conjugation maps RZ -> RY (HS) or RX (H)
        if (s + l) % 2 == 0:
            return "Y"  # HS twirl -> RY
        return "X"  # H twirl -> RX

    def _bank_params(self, bank: str) -> Tuple[int, int, int]:
        # return (k, stride, beta_seed)
        if bank == "Wy":
            return (self.K_Y, self.STRIDE_Y, self.BETA_SEEDS[bank])
        if bank in ("A1", "A2", "A4"):
            s = int(bank[1])  # 1,2,4
            return (self.K_S, self.STRIDE_S[s], self.BETA_SEEDS[bank])
        if bank in ("We1", "We2"):
            return (self.K_E, self.STRIDE_E, self.BETA_SEEDS[bank])
        if bank == "Par":
            return (self.K_PAR, self.STRIDE_PAR, self.BETA_SEEDS[bank])
        # fallback
        return (4, 7, 11)

    def _row_index(self, bank: str, l: int, w_logical: int) -> int:
        # map (layer, logical wire) to a global bank row index in [0, R_bank)
        R = self.R_banks[bank]
        rows_per_layer = max(1, R // self.L)
        # cycle across rows deterministically, covering all rows across wires and layers
        return int((l * rows_per_layer + w_logical) % R)

    def _angle_from_bank(self, x: np.ndarray, bank: str, l: int, w_logical: int, cap: float) -> float:
        # build k-sparse circulant mask row and compute a^T x; apply cap and layer multiplier
        k, stride, beta_seed = self._bank_params(bank)
        R = self.R_banks[bank]
        d = self.D_LOGICAL
        row = self._row_index(bank, l, w_logical)
        # layer-dependent deterministic offset (beta)
        beta = (beta_seed * (self.r_seed + l)) % d
        start = (row + beta) % d
        idxs = [(start + j * stride) % d for j in range(k)]
        # robust to x length mismatch: wrap-around
        xi = float(np.sum([x[i % len(x)] for i in idxs]))
        return float(self._layer_multiplier(l) * cap * xi)

    def _apply_entangler_ring(self, delta: int, logical_offset: int) -> None:
        # apply CZ on a ring with hop 'delta' using logical->physical mapping given by logical_offset
        n = self.n_qubits
        if n < 2:
            return
        for i in range(n):
            j = (i + delta) % n
            wi = (i - logical_offset) % n
            wj = (j - logical_offset) % n
            if wi == wj:
                continue
            qml.CZ(wires=[wi, wj])

    # def _apply_entangler_ring(self, delta, logical_offset):
    #     n = self.n_qubits
    #     seen = set()
    #     for i in range(n):
    #         j = (i + delta) % n
    #         a, b = (i - logical_offset) % n, (j - logical_offset) % n
    #         if a == b:
    #             continue
    #         u, v = (a, b) if a < b else (b, a)
    #         if (u, v) in seen:
    #             continue
    #         seen.add((u, v))
    #         qml.CZ(wires=[u, v])

    # ------------------------ feature map ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure 1D float array
        x = np.asarray(x, dtype=float).ravel()
        # logical parameters
        n = self.n_qubits
        if n <= 0:
            return
        # dynamic logical->physical cyclic offset (GO permutation)
        logical_offset = 0

        for l in range(self.L):
            # 1) Initial RY embedding using W_y bank
            for w in range(n):
                phi_y = self._angle_from_bank(x=x, bank="Wy", l=l, w_logical=w, cap=self.theta_y)
                qml.RY(phi=phi_y, wires=(w - logical_offset) % n)

            # 2) Z-bank at scale s=1 with twirl B1 -> RX or RY as per twirl axis
            axis = self._twirl_axis(s=1, l=l)
            for w in range(n):
                phi = self._angle_from_bank(x=x, bank="A1", l=l, w_logical=w, cap=self.theta_z_scales[1])
                if axis == "X":
                    qml.RX(phi=phi, wires=(w - logical_offset) % n)
                else:
                    qml.RY(phi=phi, wires=(w - logical_offset) % n)

            # 3) U_A = E2 -> RX(e1) -> E1
            self._apply_entangler_ring(delta=self.h2 % max(1, n), logical_offset=logical_offset)
            for w in range(n):
                phi = self._angle_from_bank(x=x, bank="We1", l=l, w_logical=w, cap=self.theta_e1)
                qml.RX(phi=phi, wires=(w - logical_offset) % n)
            self._apply_entangler_ring(delta=1, logical_offset=logical_offset)

            # 4) Z-bank at scale s=2 with twirl B2
            axis = self._twirl_axis(s=2, l=l)
            for w in range(n):
                phi = self._angle_from_bank(x=x, bank="A2", l=l, w_logical=w, cap=self.theta_z_scales[2])
                if axis == "X":
                    qml.RX(phi=phi, wires=(w - logical_offset) % n)
                else:
                    qml.RY(phi=phi, wires=(w - logical_offset) % n)

            # 5) U_B = E1 -> RY(e2) -> E2
            self._apply_entangler_ring(delta=1, logical_offset=logical_offset)
            for w in range(n):
                phi = self._angle_from_bank(x=x, bank="We2", l=l, w_logical=w, cap=self.theta_e2)
                qml.RY(phi=phi, wires=(w - logical_offset) % n)
            self._apply_entangler_ring(delta=self.h2 % max(1, n), logical_offset=logical_offset)

            # 6) Z-bank at scale s=4 with twirl B4
            axis = self._twirl_axis(s=4, l=l)
            for w in range(n):
                phi = self._angle_from_bank(x=x, bank="A4", l=l, w_logical=w, cap=self.theta_z_scales[4])
                if axis == "X":
                    qml.RX(phi=phi, wires=(w - logical_offset) % n)
                else:
                    qml.RY(phi=phi, wires=(w - logical_offset) % n)

            # 7) Parity echo on M roots (skip if not enough qubits)
            if n >= 3 and self.M > 0:
                M_eff = min(self.M, n // 3)
                if M_eff > 0:
                    spacing = max(1, n // M_eff)
                    for j in range(M_eff):
                        r = (j * spacing) % n
                        t1 = (r + 1) % n
                        t2 = (r + 2) % n
                        phi_par = self._angle_from_bank(x=x, bank="Par", l=l, w_logical=r, cap=self.theta_par)
                        qml.CNOT(wires=[(t1 - logical_offset) % n, (r - logical_offset) % n])
                        qml.CNOT(wires=[(t2 - logical_offset) % n, (r - logical_offset) % n])
                        qml.RZ(phi=phi_par, wires=(r - logical_offset) % n)
                        qml.CNOT(wires=[(t2 - logical_offset) % n, (r - logical_offset) % n])
                        qml.CNOT(wires=[(t1 - logical_offset) % n, (r - logical_offset) % n])

            # 8) Logical cyclic shift (GO permutation) for next layer
            if n > 0:
                logical_offset = (logical_offset + (self.g % n)) % n
