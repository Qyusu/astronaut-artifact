import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, List, Tuple, Optional
import pennylane as qml


class SigmaDelta_ILRpp_FeatureMap(BaseFeatureMap):
    """ΣΔ-ILR++: Calibrated ΣΔ Interleaved Local-Remote feature map.

    Linear, non-trainable encoding using RX–RZ–RX with fixed RY tilt, two ZZ
    substeps per layer (Σ local checkerboard and Δ remote leap ring), and a
    deterministic slot-filling schedule that utilizes all 80 PCA features for any
    number of qubits. Device-agnostic and n-qubit independent.

    Args:
        n_qubits (int): number of qubits.
        passes (int, optional): number of passes P. Defaults to 3 (good expressivity on n=10).
        alpha_scale (float, optional): global angle scale multiplier. Defaults to 1.0.
        R_step (int, optional): rotation step for feature-block shift modulo 80. Defaults to 3.
        J_step (Optional[int], optional): qubit-index shift per pass (coprime with n). If None, auto-select
            the smallest integer >1 coprime with n. Defaults to None.
        d_delta (Optional[int], optional): remote leap distance for Δ ring (coprime with n and >1). If None,
            choose a coprime value near n/2 to favor remote coupling. Defaults to None.
    """

    def __init__(
        self,
        n_qubits: int,
        passes: int = 3,
        alpha_scale: float = 1.0,
        R_step: int = 3,
        J_step: Optional[int] = None,
        d_delta: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.passes: int = int(max(1, passes))
        self.alpha_scale: float = float(alpha_scale)
        self.R_step: int = int(R_step) % 80 if 80 > 0 else int(R_step)

        # constants
        self.input_dim: int = 80
        self.ry_tilt: float = float(np.pi / 16.0)

        # choose coprime J_step if not provided
        self.J_step: int = self._auto_coprime_step(J_step)
        # choose remote leap for Δ if not provided
        self.d_delta: int = self._auto_remote_leap(d_delta)

        # alphas (axis-incommensurate)
        self.alpha_X_choices: Tuple[float, float] = (1.0, 2.0)
        self.alpha_Z_choices: Tuple[float, float] = (math.sqrt(2.0), (1.0 + math.sqrt(5.0)) / 2.0)
        self.alpha_sigma: float = 1.0
        self.alpha_delta: float = 1.5

        # derived layers per pass (formal L_base)
        self.L_base: int = int(max(1, math.ceil(self.input_dim / float(2 * max(1, self.n_qubits)))))

        # manifest (for audit/debug; not used at runtime in the circuit)
        self.manifest: Dict[str, object] = {
            "n": self.n_qubits,
            "passes": self.passes,
            "L_base": self.L_base,
            "R_step": self.R_step,
            "J_step": self.J_step,
            "d_delta": self.d_delta,
        }

    # ---------------------------- helpers ----------------------------
    def _auto_coprime_step(self, J_step: Optional[int]) -> int:
        n = max(1, self.n_qubits)
        if J_step is not None and math.gcd(J_step, n) == 1:
            return int(J_step)
        # choose smallest integer >1 that is coprime with n
        for k in range(2, n + 10):
            if math.gcd(k, n) == 1:
                return k
        return 1

    def _auto_remote_leap(self, d: Optional[int]) -> int:
        n = max(1, self.n_qubits)
        if n <= 2:
            return 1
        if d is not None and 1 < d < n and math.gcd(d, n) == 1:
            return int(d)
        # pick a coprime candidate near n/2 for remote connectivity
        target = max(2, n // 2 + 1)
        for off in range(0, n):
            for cand in (target + off, target - off):
                if cand is None:
                    continue
                if cand <= 1 or cand >= n:
                    continue
                if math.gcd(cand, n) != 1:
                    continue
                return cand
        # fallback to first coprime >1
        for cand in range(2, n):
            if math.gcd(cand, n) == 1:
                return cand
        return 1

    def _angle(self, coeff: float) -> float:
        return float(2.0 * math.pi * self.alpha_scale * coeff)

    def _feature_block(self, l: int, p: int) -> List[int]:
        # Build S_{l,p}: 2n contiguous indices in [0,79], starting at ((l)*2n + sigma_p) mod 80.
        n = self.n_qubits
        start = (l * 2 * n + (p * self.R_step) % self.input_dim) % self.input_dim
        return [int((start + r) % self.input_dim) for r in range(2 * n)]

    # ---------------------------- circuit ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of ΣΔ-ILR++ feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n <= 0:
            return

        # Iterate passes and base layers
        for p in range(self.passes):
            # Per-pass tones
            aX = self.alpha_X_choices[p % 2]
            aZ = self.alpha_Z_choices[p % 2]
            J0_p = (p * self.J_step) % n

            for l in range(self.L_base):
                S = self._feature_block(l=l, p=p)  # length 2n

                # index accessors as per formula
                def i_idx(q: int) -> int:
                    return S[q]

                def j_idx(q: int) -> int:
                    return S[n + ((q + J0_p) % n)]

                # Local block: RX(i->j), RZ(i), RX(j), RY tilt
                for q in range(n):
                    xi = float(x[i_idx(q)])
                    xj = float(x[j_idx(q)])
                    qml.RX(phi=self._angle(aX * xj), wires=q)
                    qml.RZ(phi=self._angle(aZ * xi), wires=q)
                    qml.RX(phi=self._angle(aX * xj), wires=q)
                    qml.RY(phi=self.ry_tilt, wires=q)

                # Σ substep: checkerboard local pairing (near-perfect matching). Offset rotates with (p+l).
                offset_sigma = (p + l) % n if n > 0 else 0
                for t in range(n // 2):
                    q1 = (2 * t + offset_sigma) % n
                    q2 = (q1 + 1) % n
                    val = 0.5 * (float(x[i_idx(q1)]) + float(x[i_idx(q2)]))
                    qml.IsingZZ(phi=self._angle(self.alpha_sigma * val), wires=[q1, q2])

                # Δ substep: remote leap ring with distance d_delta (apply each undirected pair once)
                d = self.d_delta
                for q1 in range(n):
                    q2 = (q1 + d) % n
                    if q1 >= q2:
                        continue
                    val = float(x[i_idx(q1)]) - float(x[i_idx(q2)])
                    qml.IsingZZ(phi=self._angle(self.alpha_delta * val), wires=[q1, q2])
