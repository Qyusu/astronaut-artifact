import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional, List, Tuple
import pennylane as qml
import math


class HPMTv52FeatureMap(BaseFeatureMap):
    """HPMT‑v5.2 feature map (Safe‑Bandwidth, Long‑Period Scheduling, Strict‑Linear HIS).

    Deterministic, qubit‑count agnostic implementation.

    Args:
        n_qubits (int): number of qubits (wires)
        n_blocks (int, optional): number of HIS blocks (circuit depth). Defaults to 12.
        kappa (Optional[float], optional): global bandwidth scale. If None, set to pi. Defaults to None.
        safety_margin (float, optional): conservative m in (0,1) for per‑feature scaling. Defaults to 0.95.

    Notes:
        - Input x must be shape (80,), values in [0,1].
        - Default preprocessing assumes median 0.5 and quantile span 0.5 => alpha = 2.0.
          With safety_margin m=0.95, alpha' = 1.9 ensures |theta| < pi for s_b<=1 and kappa<=pi.
    """

    # Fixed design constants (do not expose as __init__ args)
    F: int = 80  # feature count after PCA
    _A_step: int = 7
    _o_mult: int = 11
    _S_cycle: Tuple[float, ...] = (
        1.0,
        1.0 / math.sqrt(2.0),
        0.5,
        1.0 / math.sqrt(3.0),
        2.0 / 3.0,
        1.0 / ((1.0 + math.sqrt(5.0)) / 2.0),  # 1/phi
        math.sqrt(2.0) / 3.0,
    )
    _prime_P: int = 101  # > F
    _delta_shift: int = 17  # decorrelate d1 and d2

    def __init__(self, n_qubits: int, n_blocks: int = 12, kappa: Optional[float] = None, safety_margin: float = 0.95) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)
        self.m: float = float(safety_margin)
        # global bandwidth (fallback to pi per design)
        self.kappa: float = float(kappa) if kappa is not None else float(np.pi)

        # Default, deterministic preprocessing stats (dataset assumed normalized to [0,1])
        # median mu_j = 0.5, span = 0.5 => alpha_j = 2.0; alpha'_j = m * alpha_j
        self._mu: np.ndarray = np.full(self.F, 0.5, dtype=float)
        self._alpha_prime: np.ndarray = np.full(self.F, 2.0 * self.m, dtype=float)

        # Primitive root for P to build long-period offsets
        self._g: int = self._primitive_root(self._prime_P)

    # -------------------------------
    # Internal helpers (deterministic)
    # -------------------------------
    @staticmethod
    def _is_primitive_root(g: int, p: int) -> bool:
        if g <= 1 or g >= p:
            return False
        phi = p - 1
        # factorize phi (p is prime so phi is even; small p here)
        factors = set()
        n = phi
        d = 2
        while d * d <= n:
            while n % d == 0:
                factors.add(d)
                n //= d
            d += 1
        if n > 1:
            factors.add(n)
        for q in factors:
            if pow(g, phi // q, p) == 1:
                return False
        return True

    @classmethod
    def _primitive_root(cls, p: int) -> int:
        # find smallest primitive root modulo prime p
        for g in range(2, p):
            if cls._is_primitive_root(g, p):
                return g
        # Fallback (should not happen for prime p)
        return 2

    def _scale_cycle(self, b: int) -> float:
        return self._S_cycle[b % len(self._S_cycle)]

    def _angles(self, x: np.ndarray, s_b: float) -> np.ndarray:
        # Strict linear encoding: theta_j = kappa * s_b * alpha'_j * (x_j - mu_j)
        centered = x - self._mu
        return self.kappa * s_b * (self._alpha_prime * centered)

    def _axis_is_ry(self, wire: int, block: int) -> bool:
        # Deterministic axis alternation pattern
        # base: checkerboard by wire and block; add mod-3 flip for extra spread
        return ((wire + block) % 2 == 0) ^ ((wire % 3) == (block % 3))

    def _apply_diffuser(self, block: int) -> None:
        # H⊗Q – CZ – H⊗Q with alternating offset
        Q = self.n_qubits
        if Q <= 0:
            return
        for w in range(Q):
            qml.H(wires=w)
        if Q >= 2:
            step = 1 + (block % 2)  # alternate 1-hop and 2-hop rings
            used = set()
            for i in range(Q):
                j = (i + step) % Q
                a, b = (i, j) if i < j else (j, i)
                if a != b and (a, b) not in used:
                    qml.CZ(wires=[a, b])
                    used.add((a, b))
        for w in range(Q):
            qml.H(wires=w)

    # -------------------------------
    # Main feature map circuit
    # -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the HPMT‑v5.2 quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Safety: ensure correct shape
        if x is None:
            return
        # If x has larger length, truncate; if shorter, zero-pad deterministically
        if x.shape[0] < self.F:
            x_use = np.zeros(self.F, dtype=float)
            x_use[: x.shape[0]] = x.astype(float)
        else:
            x_use = x.astype(float)[: self.F]

        Q = self.n_qubits
        if Q <= 0:
            return

        # Precompute for the whole sample (shared across blocks)
        # Note: theta depends on s_b; compute per block.

        for b in range(self.n_blocks):
            s_b = self._scale_cycle(b)
            theta = self._angles(x_use, s_b)

            # Long‑period offsets via primitive powers mod prime
            # r_b = g^b mod P with b starting at 1 as per spec
            r_b = pow(self._g, b + 1, self._prime_P)
            r_bd = pow(self._g, b + 1 + self._delta_shift, self._prime_P)
            d1 = r_b % self.F
            d2 = r_bd % self.F

            # Base permutation A_b(q) = (o_b + 7*q) mod F with o_b = (11*b) mod F
            o_b = (self._o_mult * (b + 1)) % self.F  # b+1 keeps o_b moving even at b=0

            # Build one-to-one indices for uploads
            tau = []    # for first RZ set
            tau2 = []   # for parity-projected RZ set
            sigma = []  # for axis-rotation set
            for q in range(Q):
                base = (o_b + self._A_step * q) % self.F
                tau.append((base + d1) % self.F)
                tau2.append((base + d2) % self.F)
                sigma.append(base)

            # Upload order alternates by block
            rz_first = (b % 2 == 0)

            # 1) Local uploads (strict linear angles)
            for q in range(Q):
                # First RZ using tau mapping
                phi_rz = float(theta[tau[q]])
                # Axis rotation using sigma mapping, deterministic axis choice
                phi_ax = float(theta[sigma[q]])
                if rz_first:
                    qml.RZ(phi=phi_rz, wires=q)
                # axis choice
                if self._axis_is_ry(q, b):
                    qml.RY(phi=phi_ax, wires=q)
                else:
                    qml.RX(phi=phi_ax, wires=q)
                if not rz_first:
                    qml.RZ(phi=phi_rz, wires=q)

            # 2) Parity compute–phase–uncompute with U_{M,b}
            def U_M_b() -> None:
                # Even blocks: brickwork nearest‑neighbor CNOTs (two layers)
                if (b % 2) == 0:
                    # layer 1
                    for i in range(0, Q - 1, 2):
                        qml.CNOT(wires=[i, i + 1])
                    # layer 2
                    for i in range(1, Q - 1, 2):
                        qml.CNOT(wires=[i, i + 1])
                else:
                    # Odd blocks: seeded long‑range pattern (distance d)
                    if Q >= 2:
                        d = 3 if Q >= 6 else 1
                        for i in range(Q):
                            j = (i + d) % Q
                            if i != j:
                                qml.CNOT(wires=[i, j])

            # Compute parities
            U_M_b()
            # Apply second RZ set on raw wires using tau2 mapping
            for q in range(Q):
                qml.RZ(phi=float(theta[tau2[q]]), wires=q)
            # Uncompute
            qml.adjoint(U_M_b)()

            # 3) Diffuser H⊗Q–CZ–H⊗Q
            self._apply_diffuser(block=b)
