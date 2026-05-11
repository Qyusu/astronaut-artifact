import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, Tuple, List, Dict
import pennylane as qml


class HPMTv9OrderLCGPlusPlusFeatureMap(BaseFeatureMap):
    """HPMT‑v9‑OrderLCG+++ (Production‑Normalized & Schedule‑Optimized).

    Non-trainable, linear angle embedding with compute–uncompute parity and
    role-aware schedules. Works with any number of qubits (n_qubits >= 1).

    The circuit per block b:
      A(σ)  -> RZ(τ) -> U_M^{(b)} -> RZ(τ2) -> U_M^{(b)†} -> H^⊗Q -> E_b(CZ ring) -> H^⊗Q

    Angle rule: theta = kappa * gamma * s_b * alpha_q * x[j_role]

    Defaults target a 10-qubit noiseless simulator. Gamma may be fit once from
    training statistics via fit_normalizer(...); otherwise a conservative fallback is used.
    """

    def __init__(
        self,
        n_qubits: int,
        blocks: Optional[int] = None,
        theta_target: float = float(np.pi / 8.0),
        kappa: float = float(np.pi / 2.0),
        eta: float = 0.0,
        schedule_family: str = "latin",  # {"latin", "lcg"}
        schedule_params: Optional[Dict[str, int]] = None,
        gamma: Optional[float] = None,
    ) -> None:
        """Initialize HPMT‑v9 feature map.

        Args:
            n_qubits: number of qubits Q.
            blocks: number of encoding blocks B; if None, set to ceil(80/(3Q)).
            theta_target: target angle used to compute gamma from dataset stats.
            kappa: global fixed multiplier (π/2 default, or π/4 alternative).
            eta: symmetry breaker strength; 0 disables, 0.01 or 0.02 recommended alternatives.
            schedule_family: schedule generator family ("latin" default or "lcg").
            schedule_params: optional dict of schedule params. For latin: {"r1": int, "r2": int} (coprime to 80).
                               For lcg: {"a1": int, "c1": int, "d1_0": int, "a2": int, "c2": int, "d2_0": int}.
            gamma: fixed dataset-scale multiplier; if None, computed as theta_target / 0.2 (fallback).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.blocks: int = int(math.ceil(80.0 / (3.0 * n_qubits))) if blocks is None else int(blocks)
        self.theta_target: float = float(theta_target)
        self.kappa: float = float(kappa)
        self.eta: float = float(eta)
        self.schedule_family: str = str(schedule_family).lower()

        # Schedule parameters (deterministic defaults)
        if schedule_params is None:
            if self.schedule_family == "latin":
                # Coprime to 80; empirically robust spreaders
                self.schedule_params: Dict[str, int] = {"r1": 29, "r2": 47}
            else:
                # LCG defaults satisfying Hull–Dobell for modulus 80
                self.schedule_family = "lcg"
                self.schedule_params = {"a1": 21, "c1": 1, "d1_0": 1, "a2": 41, "c2": 1, "d2_0": 3}
        else:
            self.schedule_params = dict(schedule_params)

        # Angle scale gamma (production should use fit_normalizer on training set)
        self._gamma: float = float(gamma) if gamma is not None else float(self.theta_target / 0.2)

        # s_b cycle (tones)
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self._s_cycle: Tuple[float, ...] = (
            1.0,
            1.0 / math.sqrt(2.0),
            0.5,
            1.0 / phi,
        )

        # Mixer style alternation: even blocks -> brickwork, odd blocks -> butterfly-lite
        self._use_alternating_mixers: bool = True

        # Internal modulus for PCA-compressed features
        self._mod: int = 80

    # --------------------- Public utilities (optional) ---------------------
    def fit_normalizer(
        self,
        X: np.ndarray,
        method: str = "quantile90",
        topk_k: int = 10,
    ) -> None:
        """Fit gamma on training data once and freeze it.

        Args:
            X: training data of shape (N, 80).
            method: "quantile90" (default) or "topk_rms".
            topk_k: K for top-K RMS aggregator (when method="topk_rms").
        """
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self._mod:
            raise ValueError(f"X must have shape (N, {self._mod})")
        stds = X.std(axis=0, ddof=1)
        if method == "quantile90":
            qstd = float(np.quantile(stds, 0.90))
        elif method == "topk_rms":
            k = int(max(1, min(topk_k, self._mod)))
            topk = np.sort(stds)[-k:]
            qstd = float(np.sqrt(np.mean(topk**2)))
        else:
            raise ValueError("method must be 'quantile90' or 'topk_rms'")
        # Conservative guard
        qstd = max(qstd, 1e-8)
        self._gamma = float(self.theta_target / qstd)

    def set_gamma(self, gamma: float) -> None:
        """Set gamma directly (overrides fitted value)."""
        self._gamma = float(gamma)

    # --------------------- Internal helpers ---------------------
    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)

    def _alpha_vector(self) -> List[float]:
        # Alpha symmetry breaker per qubit (default 1, else 1 + eta * frac(q*phi))
        if self.eta == 0.0:
            return [1.0] * self.n_qubits
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        return [1.0 + self.eta * self._frac(q * phi) for q in range(self.n_qubits)]

    def _s_b(self, b: int) -> float:
        return float(self._s_cycle[b % len(self._s_cycle)])

    def _sigma_idx(self, b: int, q: int) -> int:
        # σ_b(q) = (o_b + 7q) mod 80, o_b = (11b) mod 80
        return int(((11 * b) % self._mod + 7 * q) % self._mod)

    def _tau_offsets(self, b: int, d1_prev: int, d2_prev: int) -> Tuple[int, int]:
        # Returns (d1_b, d2_b) for block b
        if self.schedule_family == "latin":
            r1 = int(self.schedule_params.get("r1", 29))
            r2 = int(self.schedule_params.get("r2", 47))
            d1_b = (r1 * b) % self._mod
            d2_b = (r2 * b) % self._mod
            return d1_b, d2_b
        # LCG
        if b == 0:
            d1_b = int(self.schedule_params.get("d1_0", 1)) % self._mod
            d2_b = int(self.schedule_params.get("d2_0", 3)) % self._mod
            return d1_b, d2_b
        a1 = int(self.schedule_params.get("a1", 21))
        c1 = int(self.schedule_params.get("c1", 1))
        a2 = int(self.schedule_params.get("a2", 41))
        c2 = int(self.schedule_params.get("c2", 1))
        d1_b = (a1 * d1_prev + c1) % self._mod
        d2_b = (a2 * d2_prev + c2) % self._mod
        return d1_b, d2_b

    def _tau_indices(self, b: int, q: int, d1_b: int, d2_b: int) -> Tuple[int, int]:
        # τ_b(q) = (σ_b(q) + d1_b) mod 80, τ2_b(q) = (σ_b(q) + d2_b) mod 80
        sigma = self._sigma_idx(b=b, q=q)
        return int((sigma + d1_b) % self._mod), int((sigma + d2_b) % self._mod)

    def _apply_h_layer(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    def _edges_brickwork(self) -> List[Tuple[int, int]]:
        # Two-layer brickwork nearest-neighbor CNOT pairs
        edges: List[Tuple[int, int]] = []
        # layer 0
        for i in range(0, self.n_qubits - 1, 2):
            edges.append((i, i + 1))
        # layer 1
        for i in range(1, self.n_qubits - 1, 2):
            edges.append((i, i + 1))
        return edges

    def _edges_butterfly_lite(self) -> List[Tuple[int, int]]:
        # Two strides: 1 then 2 (mod ring), avoiding duplicates
        if self.n_qubits <= 1:
            return []
        edges: List[Tuple[int, int]] = []
        # stride 1 (half-ring to avoid redundancy)
        for i in range(0, self.n_qubits - 1):
            edges.append((i, i + 1))
        # stride 2
        for i in range(self.n_qubits):
            j = (i + 2) % self.n_qubits
            if i < j:
                edges.append((i, j))
        return edges

    def _apply_um(self, b: int, forward: bool = True) -> None:
        if self.n_qubits <= 1:
            return
        # Alternate mixer families per block
        if self._use_alternating_mixers:
            use_brick = (b % 2 == 0)
        else:
            use_brick = True
        edges = self._edges_brickwork() if use_brick else self._edges_butterfly_lite()
        ops = [(ctl, tgt) for (ctl, tgt) in edges]
        if not forward:
            ops = ops[::-1]
        for (ctl, tgt) in ops:
            qml.CNOT(wires=[ctl, tgt])

    def _apply_diffuser_Eb(self) -> None:
        # E_b as CZ ring (or chain for open boundary). Here ring for better mixing.
        if self.n_qubits <= 1:
            return
        for i in range(self.n_qubits):
            j = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, j])

    # --------------------- Core feature map ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map for one sample.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.shape[0] != self._mod:
            raise ValueError(f"x must be a 1D array of shape ({self._mod},)")

        alpha_vec = self._alpha_vector()
        gamma = self._gamma

        # Maintain LCG offsets if needed
        d1_prev = int(self.schedule_params.get("d1_0", 1)) % self._mod
        d2_prev = int(self.schedule_params.get("d2_0", 3)) % self._mod

        # Iterate blocks
        for b in range(self.blocks):
            s_b = self._s_b(b=b)
            # Block-specific offsets
            d1_b, d2_b = self._tau_offsets(b=b, d1_prev=d1_prev, d2_prev=d2_prev)
            d1_prev, d2_prev = d1_b, d2_b

            # 1) A_{b,q}(theta_sigma)
            for q in range(self.n_qubits):
                j_sigma = self._sigma_idx(b=b, q=q)
                theta_sigma = self.kappa * gamma * s_b * alpha_vec[q] * float(x[j_sigma])
                # Checkerboard RX/RY
                if (b + q) % 2 == 0:
                    qml.RX(phi=theta_sigma, wires=q)
                else:
                    qml.RY(phi=theta_sigma, wires=q)

            # 2) RZ(θ_tau)
            for q in range(self.n_qubits):
                j_tau, _ = self._tau_indices(b=b, q=q, d1_b=d1_b, d2_b=d2_b)
                theta_tau = self.kappa * gamma * s_b * alpha_vec[q] * float(x[j_tau])
                qml.RZ(phi=theta_tau, wires=q)

            # 3) U_M^{(b)} forward
            self._apply_um(b=b, forward=True)

            # 4) RZ(θ_tau2)
            for q in range(self.n_qubits):
                _, j_tau2 = self._tau_indices(b=b, q=q, d1_b=d1_b, d2_b=d2_b)
                theta_tau2 = self.kappa * gamma * s_b * alpha_vec[q] * float(x[j_tau2])
                qml.RZ(phi=theta_tau2, wires=q)

            # 5) U_M^{(b)†} (reverse)
            self._apply_um(b=b, forward=False)

            # 6) H^⊗Q -> E_b (CZ ring) -> H^⊗Q
            self._apply_h_layer()
            self._apply_diffuser_Eb()
            self._apply_h_layer()
