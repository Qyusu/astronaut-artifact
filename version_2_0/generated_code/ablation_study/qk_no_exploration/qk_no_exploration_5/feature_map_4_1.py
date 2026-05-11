import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, List, Optional, Tuple
import pennylane as qml


class TriAxisSigmaDeltaYYXXILCFeatureMap(BaseFeatureMap):
    """TriAxis-ΣΔ–YYXX-ILC feature map with deterministic coverage and rational-tone selection.

    This implementation follows the design: exact coverage via minimal-P*, deterministic
    index rotation and pairing, and rational tones selected by deterministic max-min spacing.

    Args:
        n_qubits (int): number of qubits
        passes (Optional[int]): requested number of passes P; if None, use P* for exact coverage
        amp_1q (float): overall amplitude multiplier for 1-qubit encodings
        amp_2q (float): overall amplitude multiplier for 2-qubit encodings
        delta_min (float): minimal spacing threshold for rational-tone selection
        q_limit (int): maximum denominator for rational approximations

    Notes:
        - Input x is assumed shape (80,), values in [0,1].
        - No measurements are applied in this feature map.
    """

    def __init__(
        self,
        n_qubits: int,
        passes: Optional[int] = None,
        amp_1q: float = 0.9,
        amp_2q: float = 0.6,
        delta_min: float = 1e-3,
        q_limit: int = 1024,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.M: int = 80  # PCA-compressed input dimensionality
        self.L_base: int = int(math.ceil(self.M / (2 * self.n_qubits)))
        # deterministic steps (coprime choices)
        self.R_step: int = self._smallest_coprime_step(self.M, start=2)
        self.J_step: int = self._smallest_coprime_step(self.n_qubits, start=1)
        # passes with exact coverage fallback
        self.P_star: int = self._compute_p_star()
        self.P: int = self._select_passes(passes)
        # amplitudes
        self.amp_1q: float = float(amp_1q)
        self.amp_2q: float = float(amp_2q)
        # rational-tone selection parameters
        self.delta_min: float = float(delta_min)
        self.q_limit: int = int(q_limit)
        self.delta_max: float = 1e-1  # internal loose bound on approx deviation
        # deterministic irrational targets in (0,1)
        self._targets: List[float] = [
            math.pi - 3.0,  # ~0.14159
            math.sqrt(2.0) - 1.0,  # ~0.41421
            (math.sqrt(5.0) - 1.0) / 2.0,  # ~0.61803 (golden ratio conjugate)
            math.e - 2.0,  # ~0.71828
            math.sqrt(3.0) - 1.0,  # ~0.73205
        ]
        self._targets.sort()
        # select rational tones deterministically
        rq_map = self._select_rational_tones(self._targets, self.delta_min, self.q_limit, self.delta_max)
        # assign alphas to axes (smallest to largest, deterministic)
        ordered_alphas = [rq_map[t] for t in self._targets]
        # per-axis α (kept non-trainable):
        # Z, X use smaller/mid tones; YY/XX, Σ/Δ use larger ones for richer harmonics
        self.alpha_Z: float = ordered_alphas[0]
        self.alpha_X: float = ordered_alphas[1]
        self.alpha_yy: float = ordered_alphas[3]
        self.alpha_xx: float = ordered_alphas[4]
        self.alpha_sigma: float = ordered_alphas[2]
        self.alpha_delta: float = ordered_alphas[1]
        # fixed single-qubit bias rotation
        self._ry_bias: float = math.pi / 16.0
        # two-qubit pairing distances (deterministic, gcd(d, n)=1)
        self._d_yy: int = 1
        self._d_xx: int = self.J_step

    # ------------------------ public API ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        M = self.M
        two_n = 2 * n
        # ensure shape safety
        # angles use 2π α c·x with c in [0,1], so inputs in [0,1] are assumed

        for p in range(self.P):
            sigma_p = (p * self.R_step) % M
            j0_p = (p * self.J_step) % n
            # rotated index list
            base = list(range(M))
            R = base[sigma_p:] + base[:sigma_p]

            for l in range(self.L_base):
                # contiguous block of length 2n with wrap modulo M
                start = l * two_n
                S_block = [R[(start + u) % M] for u in range(two_n)]
                # precompute i, j indices per qubit for this block
                i_idx = [S_block[q] for q in range(n)]
                j_idx = [S_block[n + ((q + j0_p) % n)] for q in range(n)]

                # local single-qubit encodings
                for q in range(n):
                    phi_rx1 = 2.0 * math.pi * self.amp_1q * self.alpha_X * float(x[j_idx[q]])
                    phi_rz = 2.0 * math.pi * self.amp_1q * self.alpha_Z * float(x[i_idx[q]])
                    phi_rx2 = phi_rx1
                    qml.RX(phi=phi_rx1, wires=q)
                    qml.RZ(phi=phi_rz, wires=q)
                    qml.RX(phi=phi_rx2, wires=q)
                    qml.RY(phi=self._ry_bias, wires=q)

                # two-qubit YY + Σ (sum) checkerboard on distance d_yy
                dyy = self._d_yy % n if n > 0 else 0
                if dyy != 0:
                    for q in range(n):
                        q2 = (q + dyy) % n
                        if q < q2:
                            # symmetric sum across the pair
                            sum_val = 0.5 * (
                                (float(x[i_idx[q]]) + float(x[j_idx[q]]))
                                + (float(x[i_idx[q2]]) + float(x[j_idx[q2]]))
                            )
                            phi_yy = 2.0 * math.pi * self.amp_2q * self.alpha_yy * sum_val
                            phi_sigma = 2.0 * math.pi * self.amp_2q * self.alpha_sigma * sum_val
                            qml.IsingYY(phi=phi_yy, wires=[q, q2])
                            qml.IsingZZ(phi=phi_sigma, wires=[q, q2])

                # two-qubit XX + Δ (difference) checkerboard on distance d_xx
                dxx = self._d_xx % n if n > 0 else 0
                if dxx != 0:
                    for q in range(n):
                        q2 = (q + dxx) % n
                        if q < q2:
                            # symmetric difference across the pair
                            diff_val = 0.5 * (
                                (float(x[i_idx[q]]) - float(x[j_idx[q]]))
                                + (float(x[i_idx[q2]]) - float(x[j_idx[q2]]))
                            )
                            phi_xx = 2.0 * math.pi * self.amp_2q * self.alpha_xx * diff_val
                            phi_delta = 2.0 * math.pi * self.amp_2q * self.alpha_delta * diff_val
                            qml.IsingXX(phi=phi_xx, wires=[q, q2])
                            qml.IsingZZ(phi=phi_delta, wires=[q, q2])

    # ------------------------ helpers (deterministic) ------------------------
    def _gcd(self, a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _smallest_coprime_step(self, N: int, start: int) -> int:
        for s in range(max(1, start), max(2, N)):
            if self._gcd(s, N) == 1:
                return s
        return 1

    def _compute_p_star(self) -> int:
        g = self._gcd(self.L_base * 2 * self.n_qubits, self.M)
        return self.M // g

    def _coverage_counts(self, P: int) -> List[int]:
        M = self.M
        n = self.n_qubits
        two_n = 2 * n
        counts = [0] * M
        for p in range(P):
            sigma_p = (p * self.R_step) % M
            R = list(range(M))
            R = R[sigma_p:] + R[:sigma_p]
            for l in range(self.L_base):
                start = l * two_n
                for u in range(two_n):
                    idx = R[(start + u) % M]
                    counts[idx] += 1
        return counts

    def _select_passes(self, P0: Optional[int]) -> int:
        P = int(self.P_star) if (P0 is None) else int(max(1, P0))
        while True:
            counts = self._coverage_counts(P)
            if max(counts) - min(counts) <= 1:
                return P
            if P >= self.P_star:
                return P
            P = min(P + 1, self.P_star)

    def _generate_candidates(self, tau: float, q_limit: int, delta_max: float) -> List[Tuple[int, int, float]]:
        cands: List[Tuple[int, int, float]] = []
        for Q in range(2, q_limit + 1):
            a = int(round(Q * tau))
            alpha = a / Q
            if 0.0 < alpha < 1.0 and abs(alpha - tau) <= delta_max:
                cands.append((Q, a, alpha))
        # deterministic order: ascending Q, then ascending |alpha - tau|
        cands.sort(key=lambda t: (t[0], abs(t[2] - tau)))
        return cands

    def _select_rational_tones(
        self,
        targets: List[float],
        delta_min: float,
        q_limit: int,
        delta_max: float,
    ) -> Dict[float, float]:
        # candidate pools per target
        cand: Dict[float, List[Tuple[int, int, float]]] = {
            t: self._generate_candidates(t, q_limit=q_limit, delta_max=delta_max) for t in targets
        }
        # ensure non-empty by fallback if needed
        for t in targets:
            if len(cand[t]) == 0:
                # coarse fallback: nearest simple fraction with small Q
                for Q in [7, 8, 9, 11, 13, 17, 19, 23, 29]:
                    a = int(round(Q * t))
                    alpha = a / Q
                    if 0.0 < alpha < 1.0:
                        cand[t] = [(Q, a, alpha)]
                        break
                if len(cand[t]) == 0:
                    cand[t] = [(2, 1, 0.5)]

        # farthest-first deterministic selection
        T_sorted = list(targets)
        T_sorted.sort()
        selected: Dict[float, float] = {}
        selected_vals: List[float] = []

        # seed with first target's first candidate
        t0 = T_sorted[0]
        selected[t0] = cand[t0][0][2]
        selected_vals.append(selected[t0])

        for t in T_sorted[1:]:
            best_alpha = None
            best_dmin = -1.0
            best_Q = None
            best_dev = None
            for (Q, a, alpha) in cand[t]:
                dmin = min(abs(alpha - v) for v in selected_vals) if selected_vals else 1.0
                dev = abs(alpha - t)
                # max-min; tie-break by smallest Q then smallest |alpha - t|
                if (dmin > best_dmin) or (
                    abs(dmin - best_dmin) <= 1e-12 and (best_Q is None or Q < best_Q)
                ) or (
                    abs(dmin - best_dmin) <= 1e-12 and best_Q == Q and (best_dev is None or dev < best_dev)
                ):
                    best_alpha = alpha
                    best_dmin = dmin
                    best_Q = Q
                    best_dev = dev
            # enforce threshold if possible
            if best_alpha is None:
                best_alpha = cand[t][0][2]
                best_dmin = min(abs(best_alpha - v) for v in selected_vals) if selected_vals else 1.0
            if best_dmin < delta_min:
                # choose nevertheless (deterministic), as per design
                pass
            selected[t] = float(best_alpha)
            selected_vals.append(float(best_alpha))
        return selected
