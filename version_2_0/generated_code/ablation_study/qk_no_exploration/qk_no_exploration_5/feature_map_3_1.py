import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, List, Optional, Tuple
import pennylane as qml


class PD_SigmaDelta_RYY_ILC_v12(BaseFeatureMap):
    """PD-ΣΔ-RYY-ILC v1.2 feature map.

    Device-agnostic, linear angle-encoding feature map with checkerboarded IsingZZ
    sum/difference steps and sparse IsingYY leap entanglers. Implements adaptive
    rational-approximation for fixed constants, structural diagnostics, and
    deterministic remediation choices. Angles are non-trainable and linear in x.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of base layers per pass (L_base). Defaults to 2.
        passes (int, optional): number of passes P. Defaults to 2.
        alpha_scale (float, optional): global scaling factor for all data-driven angles. Defaults to 1.0.
        delta_tol (float, optional): diagnostic tolerance for remediation trigger. Defaults to 0.25.
        q_min (int, optional): minimum denominator for rational approximants. Defaults to 256.
        q_max (int, optional): maximum denominator for rational approximants. Defaults to 4096.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 2,
        passes: int = 2,
        alpha_scale: float = 1.0,
        delta_tol: float = 0.25,
        q_min: int = 256,
        q_max: int = 4096,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(max(1, depth))
        self.passes: int = int(max(1, passes))
        self.alpha_scale: float = float(alpha_scale)
        self.delta_tol: float = float(delta_tol)
        self.q_min: int = int(q_min)
        self.q_max: int = int(q_max)

        # constants
        self.input_dim: int = 80  # PCA-compressed input dimension
        self.ry_tilt: float = float(np.pi / 16.0)  # fixed RY tilt
        self.j0_step: int = 13  # offset step (coprime with 80) for feature slot rolling

        # manifest records diagnostics and design decisions deterministically
        self.manifest: Dict[str, object] = {
            "n": self.n_qubits,
            "B0": None,
            "B_new": None,
            "Delta_coeff": None,
            "r_mean_baseline": None,
            "r_mean_new": None,
            "r_mean_ratio": None,
            "PR_baseline": None,
            "PR_new": None,
            "Delta_PR": None,
            "remediation_actions": [],
            "reduced_harmonic_case": False,
            "Q": None,
            "exact_eval": None,
            "clustering_map": None,
            "selected_tones": None,
            "selection_stats": None,
            "kernel_sensitivity": None,
        }

        # choose leaps (entangling distances) and rational approximations for constants
        self.yy_leaps: List[int] = []
        self._select_initial_leaps()
        self._rationalize_constants()
        self._compute_diagnostics_and_remediate()

    # ---------------------------- internal utilities ----------------------------
    def _gcd(self, a: int, b: int) -> int:
        while b:
            a, b = b, a % b
            return a
        return a

    def _coprime(self, a: int, b: int) -> bool:
        return math.gcd(a, b) == 1

    def _next_coprime_leap(self, prefer: int, exclude: Optional[List[int]] = None) -> int:
        """Find the smallest leap d >= 2, coprime with n, not in exclude.
        Prefer starting near 'prefer'."""
        n = self.n_qubits
        if n <= 2:
            return 1
        if exclude is None:
            exclude = []
        for delta in range(0, n):
            # scan around the preferred value deterministically
            for cand in (prefer + delta, prefer - delta):
                if cand is None:
                    continue
                if cand < 2 or cand > n - 1:
                    continue
                if not self._coprime(cand, n):
                    continue
                if cand in exclude or (n - cand) in exclude:
                    continue
                return cand
        # fallback
        for d in range(2, n):
            if self._coprime(d, n) and d not in exclude and (n - d) not in exclude:
                return d
        return 1

    def _select_initial_leaps(self) -> None:
        # base leap: co-prime, about n/3 to spread entanglement
        prefer = max(2, int(round(self.n_qubits / 3)))
        d1 = self._next_coprime_leap(prefer=prefer, exclude=[])
        if d1 < 2:
            d1 = 2 if self._coprime(2, self.n_qubits) else 3
        self.yy_leaps = [d1]

    def _rational_approx(self, beta: float, Q: int) -> float:
        return round(beta * Q) / float(Q)

    def _rationalize_constants(self) -> None:
        # Determine Q adaptively; in absence of calibration, use x in [0,1]
        # Candidate alphas (magnitudes) considered for worst-case angle magnitude
        alpha_candidates = [1.0, 2.0, math.sqrt(2.0), (1.0 + math.sqrt(5.0)) / 2.0, 1.5, math.sqrt(3.0)]
        M_theta = 2.0 * math.pi * max(alpha_candidates)  # max |2π α x| with x in [0,1]
        Q_req = int(math.ceil(M_theta / 1e-4))
        Q = int(min(max(self.q_min, Q_req), self.q_max))
        exact_eval = Q_req > self.q_max

        # Define constants; use rational approximants if not in exact mode
        if exact_eval:
            a_sqrt2 = math.sqrt(2.0)
            a_phi = (1.0 + math.sqrt(5.0)) / 2.0
            a_sqrt3 = math.sqrt(3.0)
        else:
            a_sqrt2 = self._rational_approx(math.sqrt(2.0), Q)
            a_phi = self._rational_approx((1.0 + math.sqrt(5.0)) / 2.0, Q)
            a_sqrt3 = self._rational_approx(math.sqrt(3.0), Q)

        # Store alphas (non-trainable)
        self.alphas: Dict[str, object] = {
            "X": [1.0, 2.0],  # RX pair
            "Z": [a_sqrt2, a_phi],  # RZ pair
            "Sigma": 1.0,  # IsingZZ sum
            "Delta": 1.5,  # IsingZZ difference
            "YY": a_sqrt3,  # IsingYY leap
        }

        self.manifest["Q"] = Q
        self.manifest["exact_eval"] = bool(exact_eval)

    def _per_layer_feature_budget(self) -> Tuple[int, int]:
        # Baseline vs new distinct-feature counts per layer
        B0 = min(2 * self.n_qubits, self.input_dim)
        if 2 * self.n_qubits <= self.input_dim:
            B_new = B0
        else:
            B_new = min(self.n_qubits, self.input_dim)
        return B0, B_new

    def _partner_stats(self, leaps: List[int]) -> float:
        # Count unique partners per qubit given ZZ checkerboards and given YY leaps
        n = self.n_qubits
        if n <= 1:
            return 0.0
        partners: List[set] = [set() for _ in range(n)]
        # ZZ pairs: both checkerboards induce left and right neighbors per layer
        for q in range(n):
            partners[q].add((q - 1) % n)
            partners[q].add((q + 1) % n)
        # YY leaps add both +/- d
        for d in leaps:
            for q in range(n):
                partners[q].add((q + d) % n)
                partners[q].add((q - d) % n)
        r_mean = float(np.mean([len(s) for s in partners]))
        return r_mean

    def _compute_diagnostics_and_remediate(self) -> None:
        # compute budgets
        B0, B_new = self._per_layer_feature_budget()
        Delta_coeff = 1.0 - (B_new / float(B0))

        # partner ratios
        r_base = self._partner_stats(self.yy_leaps[:1])  # baseline: first leap only
        r_new = self._partner_stats(self.yy_leaps)
        r_ratio = (r_new / r_base) if r_base > 0 else 1.0

        # Participation ratio proxy: equal weights -> PR = count
        PR_base = float(B0)
        PR_new = float(B_new)
        Delta_PR = 1.0 - (PR_new / PR_base)

        self.manifest.update(
            {
                "B0": int(B0),
                "B_new": int(B_new),
                "Delta_coeff": float(Delta_coeff),
                "r_mean_baseline": float(r_base),
                "r_mean_new": float(r_new),
                "r_mean_ratio": float(r_ratio),
                "PR_baseline": float(PR_base),
                "PR_new": float(PR_new),
                "Delta_PR": float(Delta_PR),
            }
        )

        # remediation policy
        actions: List[str] = []
        trigger = (Delta_coeff > self.delta_tol) or ((1.0 - r_ratio) > self.delta_tol) or (Delta_PR > self.delta_tol)
        remediation_budget = 2

        while trigger and remediation_budget > 0:
            if len(self.yy_leaps) == 1:
                # A. add a secondary leap
                d1 = self.yy_leaps[0]
                d2 = self._next_coprime_leap(prefer=max(2, d1 - 1), exclude=[d1])
                if d2 not in self.yy_leaps:
                    self.yy_leaps.append(d2)
                    actions.append(f"add_secondary_leap_d={d2}")
                # recompute partner stats
                r_new = self._partner_stats(self.yy_leaps)
                r_ratio = (r_new / r_base) if r_base > 0 else 1.0
            elif self.passes < 4:
                # B. add one extra pass with different offset
                self.passes += 1
                actions.append("add_extra_pass")
            else:
                break

            remediation_budget -= 1
            # re-evaluate trigger (note: Delta_coeff and Delta_PR unchanged by these steps)
            trigger = ((1.0 - r_ratio) > self.delta_tol) and remediation_budget > 0

        if (Delta_coeff > self.delta_tol) or (Delta_PR > self.delta_tol):
            # cannot fix with partner diversification alone
            self.manifest["reduced_harmonic_case"] = True

        self.manifest["remediation_actions"] = actions

    def _feature_indices_for(self, p: int, l: int) -> List[Tuple[int, Optional[int]]]:
        # Determine per-qubit feature slot(s) for pass p, layer l
        two_per_qubit = 2 * self.n_qubits <= self.input_dim
        start = ((p * self.depth) + l) * self.j0_step
        n = self.n_qubits
        feat_pairs: List[Tuple[int, Optional[int]]] = []
        if two_per_qubit:
            for q in range(n):
                f1 = (start + q) % self.input_dim
                f2 = (start + n + q) % self.input_dim
                feat_pairs.append((f1, f2))
        else:
            for q in range(n):
                f1 = (start + q) % self.input_dim
                feat_pairs.append((f1, None))
        return feat_pairs

    def _angle(self, coeff: float) -> float:
        return float(2.0 * math.pi * self.alpha_scale * coeff)

    # ---------------------------- circuit construction ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the PD-ΣΔ-RYY-ILC v1.2 feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n <= 0:
            return

        # For each pass and each base layer build U_loc, U_Sigma, U_Delta, U_yy
        for p in range(self.passes):
            for l in range(self.depth):
                # determine feature slots for this (p,l)
                feat_pairs = self._feature_indices_for(p=p, l=l)

                # U_loc: per-qubit RX–RZ–RX with RY tilt
                aX1, aX2 = self.alphas["X"][0], self.alphas["X"][1]
                aZ = self.alphas["Z"][l % 2]  # alternate Z base
                for q in range(n):
                    f1, f2 = feat_pairs[q]
                    v1 = float(x[f1])
                    if f2 is None:
                        v2 = v1
                        vz = v1
                    else:
                        v2 = float(x[f2])
                        vz = 0.5 * (v1 + v2)

                    th_x1 = self._angle(aX1 * v1)
                    th_z = self._angle(aZ * vz)
                    th_x2 = self._angle(aX2 * v2)

                    qml.RX(phi=th_x1, wires=q)
                    qml.RZ(phi=th_z, wires=q)
                    qml.RX(phi=th_x2, wires=q)
                    qml.RY(phi=self.ry_tilt, wires=q)

                # U_Sigma: checkerboard ZZ with sum encoding
                aS = self.alphas["Sigma"]
                for s0 in [0]:  # Sigma checkerboard starts at even index
                    for i in range(s0, s0 + n, 2):
                        q1 = i % n
                        q2 = (i + 1) % n
                        f1, _ = feat_pairs[q1]
                        f2, _ = feat_pairs[q2]
                        val = 0.5 * (float(x[f1]) + float(x[f2]))
                        th = self._angle(aS * val)
                        qml.IsingZZ(phi=th, wires=[q1, q2])

                # U_Delta: checkerboard ZZ with difference encoding (shifted)
                aD = self.alphas["Delta"]
                for s0 in [1]:  # Delta checkerboard starts at odd index
                    for i in range(s0, s0 + n, 2):
                        q1 = i % n
                        q2 = (i + 1) % n
                        f1, _ = feat_pairs[q1]
                        f2, _ = feat_pairs[q2]
                        val = 0.5 * (float(x[f1]) - float(x[f2]))
                        th = self._angle(aD * val)
                        qml.IsingZZ(phi=th, wires=[q1, q2])

                # U_yy: sparse YY entanglers at co-prime leap distances
                aYY = self.alphas["YY"]
                for d in self.yy_leaps:
                    for q1 in range(n):
                        q2 = (q1 + d) % n
                        if q1 >= q2:
                            continue  # apply each undirected pair once
                        f1, _ = feat_pairs[q1]
                        f2, _ = feat_pairs[q2]
                        val = 0.5 * (float(x[f1]) + float(x[f2]))
                        th = self._angle(aYY * val)
                        qml.IsingYY(phi=th, wires=[q1, q2])
