import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional
import math


class PaMHISv3FeatureMap(BaseFeatureMap):
    """PaM-HIS v3: Robust-Scaled Parity-Cycle Hadamard Interference Map.

    - Robust percentile scaling (defaults to 2.5%/97.5% if not provided).
    - Linear RY and RZ uploads per block.
    - Parity mixers (neighbor brickwork and coprime-stride circulant), with optional butterfly.
    - H ⊗ Q – brickwork CZ – H ⊗ Q diffusion sandwich per block.

    Args:
        n_qubits (int): Number of qubits (Q).
        coverage_target (int, optional): Coverage target C used for B_min = ceil(C*F/(3Q)). Defaults to 2.
        user_blocks (Optional[int], optional): If provided, B = max(B_min, user_blocks). Defaults to None.
        gamma_ry (Optional[float], optional): Phase scale for RY uploads. Defaults to 0.5*pi if None.
        gamma_rz (Optional[float], optional): Phase scale for RZ uploads. Defaults to 0.5*pi if None.
        s_stride (Optional[int], optional): Feature stride s for sigma_b mapping; forced to be coprime to F. Defaults to 7 if None.
        include_butterfly (bool, optional): Include butterfly parity mixer as the third pattern. Defaults to False.
        p_low (Optional[np.ndarray], optional): Per-feature low percentile (2.5%) array of shape (F,). Defaults to None.
        p_high (Optional[np.ndarray], optional): Per-feature high percentile (97.5%) array of shape (F,). Defaults to None.
    """

    def __init__(
        self,
        n_qubits: int,
        coverage_target: int = 2,
        user_blocks: Optional[int] = None,
        gamma_ry: Optional[float] = None,
        gamma_rz: Optional[float] = None,
        s_stride: Optional[int] = None,
        include_butterfly: bool = False,
        p_low: Optional[np.ndarray] = None,
        p_high: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.coverage_target: int = max(1, int(coverage_target))
        self.user_blocks: Optional[int] = int(user_blocks) if user_blocks is not None else None
        self.gamma_ry: float = float(gamma_ry) if gamma_ry is not None else 0.5 * np.pi
        self.gamma_rz: float = float(gamma_rz) if gamma_rz is not None else 0.5 * np.pi
        self.s_stride: int = int(s_stride) if s_stride is not None else 7
        self.include_butterfly: bool = bool(include_butterfly)
        self.parity_cycle_len: int = 3 if self.include_butterfly else 2
        # robust scaling percentiles (set at first call if None)
        self.p_low: Optional[np.ndarray] = None if p_low is None else np.asarray(p_low, dtype=float).ravel()
        self.p_high: Optional[np.ndarray] = None if p_high is None else np.asarray(p_high, dtype=float).ravel()
        # circulant stride r for U_M^(1)
        self._circulant_r: int = self._coprime_stride_greater_than_two(self.n_qubits)

    # ========================= Helper utilities ========================= #
    @staticmethod
    def _coprime_stride_greater_than_two(q: int) -> int:
        t = 3
        while True:
            if math.gcd(t, q) == 1:
                return t
            t += 1

    @staticmethod
    def _ensure_1d(arr: np.ndarray, F: int) -> np.ndarray:
        arr = np.asarray(arr, dtype=float).ravel()
        if arr.size == 1:
            return np.full(F, float(arr[0]), dtype=float)
        if arr.size != F:
            # fallback: tile or truncate deterministically
            reps = int(np.ceil(F / arr.size))
            arr = np.tile(arr, reps)[:F]
        return arr

    def _setup_scalers(self, F: int) -> None:
        # defaults to 2.5%/97.5% for normalized [0,1] if not provided
        if self.p_low is None:
            self.p_low = np.full(F, 0.025, dtype=float)
        else:
            self.p_low = self._ensure_1d(self.p_low, F)
        if self.p_high is None:
            self.p_high = np.full(F, 0.975, dtype=float)
        else:
            self.p_high = self._ensure_1d(self.p_high, F)
        # ensure valid ordering; if not, widen minimally
        eps = 1e-6
        same = self.p_high - self.p_low
        self.p_high = np.where(same < eps, self.p_low + eps, self.p_high)

    def _normalize_features(self, x: np.ndarray) -> np.ndarray:
        F = x.size
        if (self.p_low is None) or (self.p_high is None) or (self.p_low.size != F) or (self.p_high.size != F):
            self._setup_scalers(F)
        denom = np.maximum(self.p_high - self.p_low, 1e-6)
        x_prime = 2.0 * (x - self.p_low) / denom - 1.0
        x_prime = np.clip(x_prime, -1.0, 1.0)
        return x_prime

    @staticmethod
    def _coprime_to_F(s: int, F: int) -> int:
        # ensure s is in [1, F-1] and coprime to F
        s = int(s) % F
        if s == 0:
            s = 1
        if math.gcd(s, F) == 1:
            return s
        # search forward deterministically
        for t in range(2, 2 * F + 3):
            cand = (s + t) % F
            if cand == 0:
                cand = 1
            if math.gcd(cand, F) == 1:
                return cand
        # fallback
        return 1

    # ========================= Circuit primitives ========================= #
    def _hadamard_layer(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    def _cz_brickwork(self, block_index: int) -> None:
        # single-layer brickwork with alternation and ring closure
        Q = self.n_qubits
        if Q < 2:
            return
        start = block_index % 2
        if start == 0:
            # pairs: (0,1), (2,3), ...
            last = Q - 1 if (Q % 2 == 1) else Q
            for i in range(0, last, 2):
                j = (i + 1) % Q
                if i != j:
                    qml.CZ(wires=[i, j])
        else:
            # pairs: (1,2), (3,4), ..., plus ring (Q-1,0)
            last = Q - 1 if (Q % 2 == 0) else Q
            for i in range(1, last, 2):
                j = (i + 1) % Q
                if i != j:
                    qml.CZ(wires=[i, j])
            # ring closure
            qml.CZ(wires=[Q - 1, 0])

    def _parity_mixer_neighbor(self) -> None:
        # U_M^(0): two-layer nearest-neighbor CNOT brickwork (ring)
        Q = self.n_qubits
        if Q < 2:
            return
        # even layer
        last = Q - 1 if (Q % 2 == 1) else Q
        for i in range(0, last, 2):
            j = (i + 1) % Q
            if i != j:
                qml.CNOT(wires=[i, j])
        # odd layer
        last = Q - 1 if (Q % 2 == 0) else Q
        for i in range(1, last, 2):
            j = (i + 1) % Q
            if i != j:
                qml.CNOT(wires=[i, j])
        # ring closure in odd layer is naturally handled by modulo for odd Q

    def _parity_mixer_circulant(self) -> None:
        # U_M^(1): coprime-stride circulant CNOTs (two layers: even, odd)
        Q = self.n_qubits
        if Q < 2:
            return
        r = self._circulant_r
        # even layer
        for i in range(0, Q, 2):
            j = (i + r) % Q
            if i != j:
                qml.CNOT(wires=[i, j])
        # odd layer
        for i in range(1, Q, 2):
            j = (i + r) % Q
            if i != j:
                qml.CNOT(wires=[i, j])

    def _parity_mixer_butterfly(self) -> None:
        # U_M^(2): deterministic butterfly (depth O(log Q))
        Q = self.n_qubits
        if Q < 2:
            return
        d = 1
        while d < Q:
            # disjoint pairs (i, i+d) for blocks of size 2d
            for i in range(0, Q - d, 2 * d):
                for k in range(d):
                    ctrl = i + k
                    tgt = i + k + d
                    if tgt < Q and ctrl != tgt:
                        qml.CNOT(wires=[ctrl, tgt])
            d <<= 1

    def _apply_parity_mixer(self, pattern_id: int) -> None:
        if pattern_id % 3 == 0:
            self._parity_mixer_neighbor()
        elif pattern_id % 3 == 1:
            self._parity_mixer_circulant()
        else:
            self._parity_mixer_butterfly()

    # ========================= Main feature map ========================= #
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of PaM-HIS v3 feature map.
        The input data is PCA-compressed MNIST (F=80 by default), values in [0,1].

        Args:
            x (np.ndarray): input data shape is (F,).
        """
        # prepare data
        x = np.asarray(x, dtype=float).ravel()
        F = x.size
        Q = self.n_qubits
        if F == 0 or Q <= 0:
            return

        # robust affine scaling + clipping to [-1,1]
        x_prime = self._normalize_features(x)

        # deterministic schedules
        s = self._coprime_to_F(self.s_stride, F)
        d_choices = [13, 17, 19, 23]
        d2_choices = [29, 31, 37, 39]

        # number of blocks per coverage target
        B_min = int(math.ceil(self.coverage_target * F / (3.0 * Q)))
        B = max(B_min, self.user_blocks) if self.user_blocks is not None else B_min
        B = max(1, B)

        # parity cycle
        m = self.parity_cycle_len
        if not self.include_butterfly:
            m = 2

        # main block loop
        for b in range(B):
            # schedules
            o_b = (11 * b) % F
            d_b = d_choices[b % len(d_choices)]
            d2_b = d2_choices[b % len(d2_choices)]

            # 1) RY uploads
            for q in range(Q):
                idx_sigma = (o_b + s * q) % F
                phi = self.gamma_ry * float(x_prime[idx_sigma])
                qml.RY(phi=phi, wires=q)

            # 2) RZ uploads (tau)
            for q in range(Q):
                idx_sigma = (o_b + s * q) % F
                idx_tau = (idx_sigma + d_b) % F
                phi = self.gamma_rz * float(x_prime[idx_tau])
                qml.RZ(phi=phi, wires=q)

            # 3) Parity mixer U_M^{(p_b)}
            p_b = b % m
            def _um_pattern() -> None:
                self._apply_parity_mixer(p_b)

            _um_pattern()

            # 4) Conjugated RZ uploads (tau2)
            for q in range(Q):
                idx_sigma = (o_b + s * q) % F
                idx_tau2 = (idx_sigma + d2_b) % F
                phi = self.gamma_rz * float(x_prime[idx_tau2])
                qml.RZ(phi=phi, wires=q)

            # 5) U_M^{(p_b)†}
            qml.adjoint(_um_pattern)()

            # 6) H layer
            self._hadamard_layer()

            # 7) brickwork CZ entangler
            self._cz_brickwork(block_index=b)

            # 8) H layer
            self._hadamard_layer()
