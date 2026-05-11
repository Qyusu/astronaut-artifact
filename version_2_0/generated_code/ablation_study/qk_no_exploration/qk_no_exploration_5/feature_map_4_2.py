import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class SigmaDeltaILRNRDeltaTCFeatureMap(BaseFeatureMap):
    """ΣΔ‑ILR+NRΔ‑TC feature map (device-agnostic, qubit-count independent).

    Design highlights implemented:
    - Deterministic rotation/coverage with small-step optimizer (R_step, J_step).
    - Leap optimizer selecting YY and non-regular Δ (XX/ZZ) distances under an LCM cap.
    - Rationalized tones (RQ) with fixed denominator for stable harmonic structure.

    Args:
        n_qubits (int): number of qubits (dynamic; works for any n>=1)
        passes_plan (int, optional): planned number of passes before coverage balancing. Default: 4
        amp_1q (float, optional): amplitude scale for single-qubit encodings. Default: 0.9
        amp_2q (float, optional): amplitude scale for two-qubit encodings. Default: 0.6
        rq_Q (int, optional): denominator for rationalization RQ(value)=round(Q*value)/Q. Default: 32
        lcm_threshold (int, optional): cap for combined periodicity proxy. Default: 200
        p_abs_max (int, optional): absolute cap on number of passes. Default: 10

    Notes:
        - Input x must be shape (80,) with entries in [0,1].
        - No measurements are included in this circuit by design.
    """

    def __init__(
        self,
        n_qubits: int,
        passes_plan: int = 4,
        amp_1q: float = 0.9,
        amp_2q: float = 0.6,
        rq_Q: int = 32,
        lcm_threshold: int = 200,
        p_abs_max: int = 10,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core configuration
        self.n_qubits: int = int(n_qubits)
        self.M: int = 80
        self.L_base: int = int(math.ceil(self.M / (2 * max(1, self.n_qubits))))
        self.amp_1q: float = float(amp_1q)
        self.amp_2q: float = float(amp_2q)
        self.rq_Q: int = int(rq_Q)
        self.lcm_threshold: int = int(lcm_threshold)
        self.p_abs_max: int = int(p_abs_max)
        self.passes_plan: int = int(max(1, passes_plan))

        # rotation and pairing steps
        self.R_step: int = self._choose_R_step_candidate()
        self.J_step: int = self._smallest_coprime(self.n_qubits, start=1)

        # optimized leap sets under LCM cap
        self.D_yy, self.D_nr = self._optimize_leaps()
        # re-evaluate R_step with leaps known (simple collision heuristic)
        self.R_step = self._choose_R_step_candidate()

        # deterministic coverage: prefer exact divisibility if affordable
        self.P_star: int = self._compute_p_star()
        self.P: int = self._select_passes_balanced(self.passes_plan)

        # rationalized tones: derive from fixed irrational targets for diversity
        irr = [
            math.pi - 3.0,                 # ~0.14159
            math.sqrt(2.0) - 1.0,          # ~0.41421
            (math.sqrt(5.0) - 1.0) / 2.0,  # ~0.61803
            math.e - 2.0,                  # ~0.71828
            math.sqrt(3.0) - 1.0,          # ~0.73205
        ]
        irr.sort()
        rq_vals = [self._rq(v) for v in irr]
        # assign tones to axes (spread values deterministically)
        self.alpha_Z: float = rq_vals[0]
        self.alpha_X: float = rq_vals[1]
        self.alpha_sigma: float = rq_vals[2]
        self.alpha_yy: float = rq_vals[3]
        self.alpha_xx: float = rq_vals[4]
        self.alpha_delta: float = rq_vals[1]

        # bias rotation (fixed, small)
        self._ry_bias: float = math.pi / 16.0

    # ------------------------ Public API ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n <= 0:
            return
        M = self.M
        two_n = 2 * n
        # Short-circuit if n==1: only local encodings
        for p in range(self.P):
            sigma_p = (p * self.R_step) % M
            j0_p = (p * self.J_step) % max(1, n)
            R = list(range(M))
            R = R[sigma_p:] + R[:sigma_p]

            dyy = self.D_yy[p % len(self.D_yy)] if (n > 1 and len(self.D_yy) > 0) else 0
            dnr = self.D_nr[p % len(self.D_nr)] if (n > 1 and len(self.D_nr) > 0) else 0

            for l in range(self.L_base):
                start = l * two_n
                S_block = [R[(start + u) % M] for u in range(two_n)]
                i_idx = [S_block[q] for q in range(n)]
                j_idx = [S_block[n + ((q + j0_p) % n)] for q in range(n)]

                # local single-qubit encodings: RX-RZ-RX with small bias RY
                for q in range(n):
                    a_x = float(x[j_idx[q]])
                    a_z = float(x[i_idx[q]])
                    qml.RX(phi=2.0 * math.pi * self.amp_1q * self.alpha_X * a_x, wires=q)
                    qml.RZ(phi=2.0 * math.pi * self.amp_1q * self.alpha_Z * a_z, wires=q)
                    qml.RX(phi=2.0 * math.pi * self.amp_1q * self.alpha_X * a_x, wires=q)
                    qml.RY(phi=self._ry_bias, wires=q)

                if n > 1:
                    # YY + Sigma (sum) on leap dyy
                    if dyy % n != 0:
                        for q in range(n):
                            q2 = (q + dyy) % n
                            if q < q2:
                                s = 0.5 * (float(x[i_idx[q]]) + float(x[j_idx[q]]))  # in [0,1]
                                qml.IsingYY(
                                    phi=2.0 * math.pi * self.amp_2q * self.alpha_yy * s,
                                    wires=[q, q2],
                                )
                                qml.IsingZZ(
                                    phi=2.0 * math.pi * self.amp_2q * self.alpha_sigma * s,
                                    wires=[q, q2],
                                )
                    # XX + Delta (difference) on non-regular leap dnr
                    if dnr % n != 0:
                        for q in range(n):
                            q2 = (q + dnr) % n
                            if q < q2:
                                d = 0.5 * (float(x[i_idx[q]]) - float(x[j_idx[q]]))  # in [-0.5,0.5]
                                qml.IsingXX(
                                    phi=2.0 * math.pi * self.amp_2q * self.alpha_xx * d,
                                    wires=[q, q2],
                                )
                                qml.IsingZZ(
                                    phi=2.0 * math.pi * self.amp_2q * self.alpha_delta * d,
                                    wires=[q, q2],
                                )

    # ------------------------ Deterministic helpers ------------------------
    def _rq(self, v: float) -> float:
        Q = max(2, self.rq_Q)
        return float(round(v * Q) / Q)

    def _gcd(self, a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _lcm2(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return abs(a * b) // self._gcd(a, b)

    def _smallest_coprime(self, N: int, start: int = 1) -> int:
        if N <= 1:
            return 1
        for s in range(max(1, start), N):
            if self._gcd(s, N) == 1:
                return s
        return 1

    def _rstep_pool(self) -> List[int]:
        # small integers coprime to 80; include 1 for minimal period when desired
        pool = [1, 3, 7, 9, 11, 13, 17, 19, 21, 23]
        return [s for s in pool if self._gcd(s, self.M) == 1]

    def _period_rstep(self, r: int) -> int:
        # rotation period length for step r modulo M
        return self.M // self._gcd(r, self.M)

    def _compute_p_star(self) -> int:
        n = max(1, self.n_qubits)
        g = self._gcd(self.L_base * 2 * n, self.M)
        return max(1, self.M // g)

    def _coverage_counts(self, P: int) -> List[int]:
        M = self.M
        n = max(1, self.n_qubits)
        two_n = 2 * n
        counts = [0] * M
        for p in range(P):
            sigma_p = (p * self.R_step) % M
            R = list(range(M))
            R = R[sigma_p:] + R[:sigma_p]
            for l in range(self.L_base):
                start = l * two_n
                for u in range(two_n):
                    counts[R[(start + u) % M]] += 1
        return counts

    def _select_passes_balanced(self, P_plan: int) -> int:
        # enforce absolute cap and prefer exact coverage if within cap
        if self.P_star <= self.p_abs_max:
            P0 = min(P_plan, self.P_star)
        else:
            P0 = min(P_plan, self.p_abs_max)
        P = max(1, P0)
        while True:
            counts = self._coverage_counts(P)
            if max(counts) - min(counts) <= 1:
                return P
            if P >= self.p_abs_max:
                return P
            P += 1

    def _distance_candidates(self) -> List[int]:
        n = self.n_qubits
        if n <= 1:
            return []
        # prefer divisors of M to keep LCM small, and avoid n/2 when n even
        divs = [d for d in range(1, n) if self.M % d == 0]
        others = [d for d in range(1, n) if d not in divs]
        # order by gcd preference then by d
        divs.sort(key=lambda d: (self._gcd(d, n), d))
        others.sort(key=lambda d: (self._gcd(d, n), d))
        cand = divs + others
        if n % 2 == 0 and (n // 2) in cand:
            cand.remove(n // 2)
        return cand

    def _leap_lcm(self, dlist: List[int], r_step: int) -> int:
        l = 1
        l = self._lcm2(l, self.M)
        l = self._lcm2(l, self._period_rstep(r_step))
        for d in dlist:
            l = self._lcm2(l, max(1, d))
        return l

    def _optimize_leaps(self) -> Tuple[List[int], List[int]]:
        n = self.n_qubits
        if n <= 1:
            return [], []
        pool = self._distance_candidates()
        # target sizes
        k_yy = min(3, max(0, len(pool)))
        k_nr = min(2, max(0, len(pool) - k_yy))
        # greedy fill under LCM threshold with provisional R_step=3 (coprime to 80)
        r_probe = 3 if self._gcd(3, self.M) == 1 else self._rstep_pool()[0]
        D_yy: List[int] = []
        for d in pool:
            trial = D_yy + [d]
            if self._leap_lcm(trial, r_probe) <= self.lcm_threshold:
                D_yy = trial
            if len(D_yy) >= k_yy:
                break
        # remaining for D_nr
        remaining = [d for d in pool if d not in D_yy]
        D_nr: List[int] = []
        for d in remaining:
            trial = D_yy + D_nr + [d]
            if self._leap_lcm(trial, r_probe) <= self.lcm_threshold:
                D_nr.append(d)
            if len(D_nr) >= k_nr:
                break
        # ensure non-empty defaults if possible
        if len(D_yy) == 0 and len(pool) > 0:
            D_yy = [pool[0]]
        if len(D_nr) == 0 and len(pool) > 1:
            D_nr = [pool[1]]
        return D_yy, D_nr

    def _collision_score(self, r_step: int, D_yy: List[int], D_nr: List[int]) -> int:
        # simple congruence-collision proxy on small moduli
        mods = [2, 3, 4, 5, 8, 10]
        score = 0
        for m in mods:
            if r_step % m == 0:
                score += 2
            for d in D_yy:
                if d % m == 0:
                    score += 1
            for d in D_nr:
                if d % m == 0:
                    score += 1
        # penalize large rotation period
        score += self._period_rstep(r_step) // 40  # small additional bias
        return score

    def _choose_R_step_candidate(self) -> int:
        pool = self._rstep_pool()
        if len(pool) == 0:
            return 1
        best_r = pool[0]
        best_s = self._collision_score(best_r, getattr(self, 'D_yy', []), getattr(self, 'D_nr', []))
        for r in pool[1:]:
            s = self._collision_score(r, getattr(self, 'D_yy', []), getattr(self, 'D_nr', []))
            lcmv = self._leap_lcm(getattr(self, 'D_yy', []) + getattr(self, 'D_nr', []), r)
            if (s < best_s) or (s == best_s and lcmv <= self.lcm_threshold and r < best_r):
                best_r, best_s = r, s
        return best_r
