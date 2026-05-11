import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Tuple, Optional


class SLiMPaXHISFeatureMapV12(BaseFeatureMap):
    """SLiM‑PaX‑HIS v1.2 — quantization‑aware kappa & partial‑cycle balanced scheduling.

    Design goals:
    - Linear, non-trainable encoding with block-wise micro-perturbation of kappa.
    - Small-B balanced scheduling (LCG) and long-period residue scheduling.
    - Works for any number of qubits (Q), tested target Q=10.

    Args:
        n_qubits (int): number of qubits Q.
        B (int, optional): number of encoding blocks (circuit depth proxy). Defaults to 4.
        K (int, optional): X-gadget activation period (block multiple). If <=0, disabled. Defaults to 4.
        m (int, optional): X-gadget active subset size (clipped to Q). Defaults to 4.
        schedule_mode (str, optional): 'auto'|'lcg'|'residue'. Defaults to 'auto'.
        use_microperturb (bool, optional): enable kappa micro-perturbation. Defaults to True.
        quantization_levels (Optional[int], optional): QL for input quantization grid; if None, treated as continuous. Defaults to 256.
        delta_theta_min (float, optional): reference minimal angular shift (radians) for perturbation floor. Defaults to 1e-3.
        eta (Optional[float], optional): override for perturbation amplitude; if None, computed from QL. Defaults to None.
        s1 (int, optional): LCG stride for tau1 (coprime to 80). Defaults to 13.
        c1 (int, optional): LCG offset for tau1. Defaults to 5.
        s2 (int, optional): LCG stride for tau2 (coprime to 80). Defaults to 19.
        c2 (int, optional): LCG offset for tau2. Defaults to 13.
    """

    def __init__(
        self,
        n_qubits: int,
        B: int = 4,
        K: int = 4,
        m: int = 4,
        schedule_mode: str = "auto",
        use_microperturb: bool = True,
        quantization_levels: Optional[int] = 256,
        delta_theta_min: float = 1e-3,
        eta: Optional[float] = None,
        s1: int = 13,
        c1: int = 5,
        s2: int = 19,
        c2: int = 13,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.B: int = int(B)
        self.K: int = int(K)
        self.m: int = int(m)
        self.schedule_mode: str = schedule_mode
        self.use_microperturb: bool = bool(use_microperturb)
        self.quantization_levels: Optional[int] = quantization_levels
        self.delta_theta_min: float = float(delta_theta_min)
        self.eta: Optional[float] = None if eta is None else float(eta)
        self.s1: int = int(s1)
        self.c1: int = int(c1)
        self.s2: int = int(s2)
        self.c2: int = int(c2)

        # fixed design constants
        self.kappa0: float = float(np.pi / np.sqrt(2.0))
        self.L_kappa: int = 239  # prime, coprime to 240
        self._feature_mod: int = 80  # feature space size after PCA
        self._long_period_P: int = 241  # prime, P ≡ 1 (mod 80)
        self._long_period_threshold_B: int = int(0.1 * self._long_period_P)  # switch point for 'auto'

        # s_b cycle values
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self._s_cycle = np.array([1.0, 1.0 / np.sqrt(2.0), 0.5, 1.0 / phi], dtype=float)

        # default eta if not provided
        if self.eta is None:
            if self.use_microperturb and (self.quantization_levels is not None):
                dx = 2.0 / (float(self.quantization_levels) - 1.0)
                eta_min = self.delta_theta_min / (self.kappa0 * dx)
                self.eta = 1.1 * eta_min  # recommended safety margin
            else:
                self.eta = 0.0

        # precompute long-period primitive root generator for residue schedule
        self._residue_g: int = self._primitive_root(self._long_period_P)

        # sanity adjustments
        if self.m < 0:
            self.m = 0
        if self.K < 0:
            self.K = 0

    # ----------------------------- core circuit ----------------------------- #
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        M = int(self._feature_mod)

        # normalize to [-1, 1] to match the analytic design domain
        x = np.asarray(x, dtype=float)
        x_std = 2.0 * x - 1.0

        for b in range(1, self.B + 1):
            kappa_b = self._kappa_b(b)
            s_b = float(self._s_cycle[(b - 1) % len(self._s_cycle)])
            d1_b, d2_b = self._schedule_offsets(b)

            # rightmost: local A_{b,q} followed by RZ(kappa_b*s_b*x[ tau1 ])
            for q in range(Q):
                idx_sigma = (11 * b + 7 * q) % M
                idx_tau1 = (q + d1_b) % M
                phi_sigma = kappa_b * s_b * float(x_std[idx_sigma])
                phi_tau1 = kappa_b * s_b * float(x_std[idx_tau1])
                if ((b + q) % 2) == 0:
                    qml.RX(phi=phi_sigma, wires=q)
                else:
                    qml.RY(phi=phi_sigma, wires=q)
                qml.RZ(phi=phi_tau1, wires=q)

            # U_M^\dagger (RZ_tau2) U_M  ==> implement as U_M; RZ_tau2; adjoint(U_M)
            self._U_M()
            for q in range(Q):
                idx_tau2 = (q + d2_b) % M
                phi_tau2 = kappa_b * s_b * float(x_std[idx_tau2])
                qml.RZ(phi=phi_tau2, wires=q)
            qml.adjoint(self._U_M)()

            # X-gadget (sparse), if active this block
            if (self.K > 0) and (self.m > 0) and (b % self.K == 0):
                self._x_gadget_block(b=b, x_std=x_std, kappa_b=kappa_b, s_b=s_b)

            # H^⊗Q, entangler E_b (CZ brickwork), H^⊗Q
            for q in range(Q):
                qml.H(wires=q)
            self._cz_layer(b)
            for q in range(Q):
                qml.H(wires=q)

    # --------------------------- building blocks --------------------------- #
    def _U_M(self) -> None:
        """Two shallow CNOT layers (brickwork)."""
        Q = self.n_qubits
        # layer 1: even -> next
        for i in range(0, Q - 1, 2):
            qml.CNOT(wires=[i, i + 1])
        # layer 2: odd -> next
        for i in range(1, Q - 1, 2):
            qml.CNOT(wires=[i, i + 1])

    def _cz_layer(self, b: int) -> None:
        """CZ brickwork with alternating offset; includes wrap-around pair when applicable."""
        Q = self.n_qubits
        if Q <= 1:
            return
        offset = b % 2
        for k in range(Q // 2 + (Q % 2)):
            i = (offset + 2 * k) % Q
            j = (i + 1) % Q
            if i != j:
                qml.CZ(wires=[i, j])

    def _x_gadget_block(self, b: int, x_std: np.ndarray, kappa_b: float, s_b: float) -> None:
        """Implements sparse X gadget on an m-qubit subset S_b with local RZ on one anchor qubit.

        Sequence: H on S_b -> U_X (CNOT chain) -> RZ(anchor) -> U_X^† -> H on S_b.
        """
        Q = self.n_qubits
        m_active = int(min(self.m, Q))
        if m_active <= 0:
            return

        start = (3 * b + 1) % Q
        S = [(start + t) % Q for t in range(m_active)]

        # pre-H
        for q in S:
            qml.H(wires=q)

        # U_X: forward CNOT chain
        for t in range(m_active - 1):
            qml.CNOT(wires=[S[t], S[t + 1]])

        # data-dependent phase on anchor (first in chain)
        anchor = S[0]
        idx_tauX = (anchor + (19 * b + 13)) % self._feature_mod
        phi_tauX = kappa_b * s_b * float(x_std[idx_tauX])
        qml.RZ(phi=phi_tauX, wires=anchor)

        # U_X^†: reverse CNOT chain
        for t in range(m_active - 2, -1, -1):
            qml.CNOT(wires=[S[t], S[t + 1]])

        # post-H
        for q in S:
            qml.H(wires=q)

    # ----------------------------- scheduling ------------------------------ #
    def _schedule_offsets(self, b: int) -> Tuple[int, int]:
        """Compute (d1_b, d2_b) offsets for tau1 and tau2 according to the selected schedule."""
        mode = self.schedule_mode.lower()
        if mode == "auto":
            use_lcg = self.B < self._long_period_threshold_B
        elif mode == "lcg":
            use_lcg = True
        else:
            use_lcg = False

        M = self._feature_mod
        if use_lcg:
            d1 = (b * self.s1 + self.c1) % M
            d2 = (b * self.s2 + self.c2) % M
        else:
            # long-period residue sequence
            r_b = pow(self._residue_g, b, self._long_period_P)
            d1 = (r_b + 5) % M
            d2 = (r_b + 13) % M
        return int(d1), int(d2)

    # ------------------------- kappa perturbation -------------------------- #
    def _kappa_b(self, b: int) -> float:
        if not self.use_microperturb or self.eta == 0.0:
            return self.kappa0
        delta_b = self.eta * np.sin(2.0 * np.pi * float(b) / float(self.L_kappa))
        return self.kappa0 * (1.0 + float(delta_b))

    # ---------------------------- number theory ---------------------------- #
    @staticmethod
    def _primitive_root(p: int) -> int:
        """Find a primitive root modulo prime p (small p; deterministic)."""
        assert p > 2 and SLiMPaXHISFeatureMapV12._is_prime(p)
        phi = p - 1
        # factorization of 240 = 2^4 * 3 * 5
        factors = SLiMPaXHISFeatureMapV12._prime_factors(phi)
        for g in range(2, p - 1):
            ok = True
            for f in factors:
                if pow(g, phi // f, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2  # fallback (should not happen for small p)

    @staticmethod
    def _is_prime(n: int) -> bool:
        if n <= 1:
            return False
        if n <= 3:
            return True
        if n % 2 == 0 or n % 3 == 0:
            return False
        i = 5
        while i * i <= n:
            if n % i == 0 or n % (i + 2) == 0:
                return False
            i += 6
        return True

    @staticmethod
    def _prime_factors(n: int):
        i = 2
        factors = set()
        m = n
        while i * i <= m:
            while m % i == 0:
                factors.add(i)
                m //= i
            i += 1
        if m > 1:
            factors.add(m)
        return sorted(factors)
