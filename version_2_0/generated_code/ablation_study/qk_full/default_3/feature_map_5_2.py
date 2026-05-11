import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional, List
import pennylane as qml
import math


class SYLiteHPMTFeatureMap(BaseFeatureMap):
    """sY‑Lite‑HPMT (BCH‑aware, alias‑robust defaults) feature map.

    Deterministic, qubit‑agnostic, strict linear encoding with sparse-Y axis alternation,
    brickwork/long‑range parity compute–uncompute, and H–CZ–H diffuser.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of HIS blocks (depth). Defaults to 12.
        kappa (Optional[float], optional): global bandwidth. If None, set to pi/2. Defaults to None.
        safety_margin (float, optional): per‑feature scale margin m in (0,1). Defaults to 0.95.
        y_interval (int, optional): apply RY on blocks where b % y_interval == 0 (sparse Y). Defaults to 2.
        scale_seed (int, optional): deterministic seed to permute scale palette across blocks. Defaults to 777.
        entangle_distance (Optional[int], optional): long‑range entangler distance for odd blocks. Defaults to None (auto).
    """

    # Fixed dataset constants
    F: int = 80  # PCA feature count

    # Fixed structural constants
    _A_step: int = 7            # co-prime to F
    _o_mult: int = 11           # base offset multiplier

    def __init__(
        self,
        n_qubits: int,
        n_blocks: int = 12,
        kappa: Optional[float] = None,
        safety_margin: float = 0.95,
        y_interval: int = 2,
        scale_seed: int = 777,
        entangle_distance: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)
        self.kappa: float = float(kappa) if kappa is not None else (math.pi / 2.0)
        self.m: float = float(safety_margin)
        self.y_interval: int = max(1, int(y_interval))
        self.scale_seed: int = int(scale_seed)
        # long-range entangler distance (odd blocks); ensure valid
        if entangle_distance is None:
            self.entangle_distance: int = max(1, min(3, max(1, self.n_qubits // 3)))
        else:
            self.entangle_distance: int = max(1, int(entangle_distance))

        # Deterministic preprocessing (alias-robust defaults for [0,1] data)
        # median mu=0.5, span=0.5 => alpha=2.0; apply safety margin m => alpha' = 2m
        self._mu: np.ndarray = np.full(self.F, 0.5, dtype=float)
        self._alpha_prime: np.ndarray = np.full(self.F, 2.0 * self.m, dtype=float)

        # Scale palette S = {1, 1/sqrt2, 1/2, 1/phi, 1/pi}
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self._S: List[float] = [
            1.0,
            1.0 / math.sqrt(2.0),
            0.5,
            1.0 / phi,
            1.0 / math.pi,
        ]
        self._s_seq: List[float] = self._build_scale_sequence(n_blocks=self.n_blocks, seed=self.scale_seed)

    # ------------------------------- helpers -------------------------------
    def _build_scale_sequence(self, n_blocks: int, seed: int) -> List[float]:
        # Repeat palette to cover blocks, then deterministically shuffle with seed
        reps = (n_blocks + len(self._S) - 1) // len(self._S)
        seq = (self._S * reps)[:n_blocks]
        # simple deterministic permutation using a tiny LCG to avoid global RNG state
        # x_{k+1} = (a x_k + c) mod m
        a, c, m = 1103515245, 12345, 2 ** 31
        x = seed & 0x7FFFFFFF
        seq_idx = list(range(n_blocks))
        for k in range(n_blocks - 1, 0, -1):
            x = (a * x + c) % m
            j = int(x % (k + 1))
            seq_idx[k], seq_idx[j] = seq_idx[j], seq_idx[k]
        return [seq[i] for i in seq_idx]

    def _scale_for_block(self, b: int) -> float:
        return self._s_seq[b % len(self._s_seq)]

    def _angles(self, x: np.ndarray, s_b: float) -> np.ndarray:
        centered = x - self._mu
        return self.kappa * s_b * (self._alpha_prime * centered)

    def _axis_is_ry(self, wire: int, block: int) -> bool:
        # Sparse Y: only on blocks multiple of y_interval, checkerboard by wire
        if (block % self.y_interval) != 0:
            return False
        return ((wire + block) % 2) == 0

    def _apply_diffuser(self, block: int) -> None:
        Q = self.n_qubits
        for w in range(Q):
            qml.H(wires=w)
        if Q >= 2:
            step = 1 if (block % 2) == 0 else 2
            for i in range(Q):
                j = (i + step) % Q
                if i != j:
                    qml.CZ(wires=[i, j])
        for w in range(Q):
            qml.H(wires=w)

    # ------------------------------- main map -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the sY‑Lite‑HPMT feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            return
        # Length guard: pad/truncate deterministically to F
        if x.shape[0] < self.F:
            x_use = np.zeros(self.F, dtype=float)
            x_use[: x.shape[0]] = x.astype(float)
        else:
            x_use = x.astype(float)[: self.F]

        Q = self.n_qubits
        if Q <= 0:
            return

        for b in range(self.n_blocks):
            s_b = self._scale_for_block(b)
            theta = self._angles(x=x_use, s_b=s_b)

            # Base permutation A_b(q) = (o_b + step*q) mod F, with different offsets for two RZ sets
            o_b = (self._o_mult * (b + 1)) % self.F
            d2 = (13 * (b + 1) + 31) % self.F  # decorrelated offset for second RZ

            rz_first = (b % 2 == 0)

            # 1) Local uploads: RZ and RX/RY (strict linear angles)
            for q in range(Q):
                base = (o_b + self._A_step * q) % self.F
                idx_axis = base
                idx_rz1 = base
                phi_axis = float(theta[idx_axis])
                phi_rz1 = float(theta[idx_rz1])

                if rz_first:
                    qml.RZ(phi=phi_rz1, wires=q)
                if self._axis_is_ry(wire=q, block=b):
                    qml.RY(phi=phi_axis, wires=q)
                else:
                    qml.RX(phi=phi_axis, wires=q)
                if not rz_first:
                    qml.RZ(phi=phi_rz1, wires=q)

            # 2) Parity compute – phase – uncompute (U_M,b)
            def U_M_b() -> None:
                if (b % 2) == 0:
                    # brickwork NN two layers
                    for i in range(0, Q - 1, 2):
                        qml.CNOT(wires=[i, i + 1])
                    for i in range(1, Q - 1, 2):
                        qml.CNOT(wires=[i, i + 1])
                else:
                    # seeded long‑range ring CNOTs
                    d = min(self.entangle_distance, max(1, Q - 1))
                    for i in range(Q):
                        j = (i + d) % Q
                        if i != j:
                            qml.CNOT(wires=[i, j])

            U_M_b()
            # second RZ set on tau2 indices
            for q in range(Q):
                base = (o_b + self._A_step * q) % self.F
                idx_rz2 = (base + d2) % self.F
                qml.RZ(phi=float(theta[idx_rz2]), wires=q)
            qml.adjoint(U_M_b)()

            # 3) H–CZ–H diffuser
            self._apply_diffuser(block=b)
