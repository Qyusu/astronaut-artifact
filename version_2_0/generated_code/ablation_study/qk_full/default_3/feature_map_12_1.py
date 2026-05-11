import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Dict, List, Tuple, Optional
from collections import Counter


class CanonHISLCGgV12PP(BaseFeatureMap):
    """Canon-HIS-LCG-γ v12++ feature map (robust stride selection, capped scales, weighted coverage heuristics).

    Deterministic, linear-in-input, data-independent entanglers. Works for any number of qubits.

    Args:
        n_qubits (int): number of qubits Q.
        blocks (Optional[int]): number of encoding blocks B; if None, picked automatically from
            coverage heuristic (default None).
        q_a (float): quantile for base per-feature scaling surrogate (default 0.9).
        q_g (float): quantile for global gamma calibration surrogate (default 0.95).
        theta_target (float): desired target angle coverage threshold in radians (default pi/6).
        k_cap (float): cap multiplier for scale safeguard relative to median (default 10.0).
        stride_cmax (int): number of stride candidates to scan (default 50).
        use_mad (bool): use MAD-based scale surrogate instead of quantile when True (default False).
        gamma_multiplier (float): extra global multiplier to tune gamma if needed (default 1.0).
        coverage_target (float): target fraction of angles within [0, theta_target] (default 0.95).
    """

    def __init__(
        self,
        n_qubits: int,
        blocks: Optional[int] = None,
        q_a: float = 0.9,
        q_g: float = 0.95,
        theta_target: float = math.pi / 6,
        k_cap: float = 10.0,
        stride_cmax: int = 50,
        use_mad: bool = False,
        gamma_multiplier: float = 1.0,
        coverage_target: float = 0.95,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.blocks: Optional[int] = blocks
        self.q_a: float = float(q_a)
        self.q_g: float = float(q_g)
        self.theta_target0: float = float(theta_target)
        self.k_cap: float = float(k_cap)
        self.stride_cmax: int = int(stride_cmax)
        self.use_mad: bool = bool(use_mad)
        self.gamma_multiplier: float = float(gamma_multiplier)
        self.coverage_target: float = float(coverage_target)

        # fixed constants
        self.kappa: float = math.pi / 2  # κ
        self.eps: float = 1e-7
        self._phi: float = (1 + 5 ** 0.5) / 2
        self._s_b_cycle: Tuple[float, ...] = (
            1.0,
            1.0 / math.sqrt(2.0),
            0.5,
            1.0 / self._phi,
        )

        # cache per N_feat
        self._cfg_cache: Dict[int, Dict] = {}

    # ============================= helpers (class-internal, deterministic) =============================
    def _gcd(self, a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    def _coprime_candidates_above_Q(self, n_feat: int, Q: int, cmax: int) -> List[int]:
        cands: List[int] = []
        v = Q + 1
        while len(cands) < cmax and v < Q + 10 * cmax + 3:
            if self._gcd(v, n_feat) == 1:
                cands.append(v)
            v += 1
        if not cands:
            cands = [Q + 1]
        return cands

    def _pairs_from_set(self, S: List[int]) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        m = len(S)
        for i in range(m):
            for j in range(i + 1, m):
                a, b = S[i], S[j]
                if a < b:
                    out.append((a, b))
                elif b < a:
                    out.append((b, a))
        return out

    def _mixing_obj(self, n_feat: int, Q: int, s_stride: int, o_step: int, b_sample: int) -> Tuple[float, Dict[str, float]]:
        # Build frequency of co-occurrence per block over union of sigma, tau, tau2 indices
        counts = Counter()
        for b in range(b_sample):
            o_b = (b * o_step) % n_feat
            d1 = (o_b + (n_feat // 3) + b) % n_feat
            d2 = (o_b + (2 * n_feat // 5) + 2 * b) % n_feat
            S = set()
            for q in range(Q):
                sig = (o_b + s_stride * q) % n_feat
                S.add(sig)
                S.add((sig + d1) % n_feat)
                S.add((sig + d2) % n_feat)
            L = sorted(S)
            for p in self._pairs_from_set(L):
                counts[p] += 1
        if not counts:
            return 0.0, {"max": 0.0, "median": 0.0, "p99": 0.0, "std": 0.0}
        vals = np.array(list(counts.values()), dtype=float)
        vmax = float(np.max(vals))
        vmed = float(np.median(vals))
        vstd = float(np.std(vals))
        p99 = float(np.quantile(vals, 0.99))
        obj = vmax - vmed
        return obj, {"max": vmax, "median": vmed, "p99": p99, "std": vstd}

    def _select_stride_offsets(self, n_feat: int, Q: int) -> Dict:
        # stride candidate set
        cands = self._coprime_candidates_above_Q(n_feat, Q, self.stride_cmax)
        # o_step candidates (small set, coprime with n_feat preferred)
        o_cands = []
        for s in range(1, min(n_feat, 2 * Q) + 1):
            if self._gcd(s, n_feat) == 1:
                o_cands.append(s)
            if len(o_cands) >= 7:
                break
        if not o_cands:
            o_cands = [1]

        b_sample = max(1, int(math.ceil(4 * n_feat / max(1, Q))))
        best = None
        best_stats = None
        best_o = None
        best_obj = None
        # joint search over a handful of o_steps to avoid degeneracy
        for s in cands:
            # pick the o_step with best (min) objective for this s
            local_best_obj = None
            local_best_o = None
            local_best_stats = None
            for o_step in o_cands:
                obj, stats = self._mixing_obj(n_feat, Q, s, o_step, b_sample)
                if (local_best_obj is None) or (obj < local_best_obj) or (
                    math.isclose(obj, local_best_obj) and (o_step < (local_best_o or 10**9))
                ):
                    local_best_obj = obj
                    local_best_o = o_step
                    local_best_stats = stats
            if (best is None) or (local_best_obj < best_obj) or (
                math.isclose(local_best_obj, best_obj) and s < best
            ):
                best = s
                best_o = local_best_o
                best_obj = local_best_obj
                best_stats = local_best_stats
        s_sigma = int(best if best is not None else (Q + 1))
        o_step = int(best_o if best_o is not None else 1)
        # deterministic escalation if very peaky
        if best_stats is not None and best_stats["median"] > 0.0:
            if best_stats["p99"] > 3.0 * best_stats["median"]:
                # choose next candidate if available
                if len(cands) > 1:
                    s_alt = cands[1]
                    s_sigma = int(min(s_sigma, s_alt))
        # deterministic displacements
        d1_step = (n_feat // 3) or 1
        d2_step = (n_feat // 2) or 1
        return {"s_sigma": s_sigma, "o_step": o_step, "d1_step": d1_step, "d2_step": d2_step}

    def _auto_blocks(self, n_feat: int, Q: int) -> int:
        # seed via analytic lower bound, tau=0.05 (top coverage threshold)
        tau = 0.05
        num = 3 * Q
        p_pair = 0.0
        if n_feat > 1:
            p_pair = (num * (num - 1)) / float(n_feat * (n_feat - 1))
        p_pair = max(1e-9, min(0.5, p_pair))
        B_approx = math.log(max(1e-12, 1 - tau)) / math.log(max(1e-12, 1 - p_pair))
        B_guess = int(math.ceil(B_approx * 1.25))
        return int(max(1, min(24, B_guess)))

    def _angles_and_gamma(self, x: np.ndarray, n_feat: int, Q: int, B: int, s_sigma: int, o_step: int, d1_step: int, d2_step: int) -> Tuple[np.ndarray, float, np.ndarray]:
        # Build per-feature scales a_j (deterministic surrogate from single sample)
        absx = np.abs(x[:n_feat])
        if self.use_mad:
            med = float(np.median(absx))
            mad = float(np.median(np.abs(absx - med)))
            denom = 1.4826 * mad + self.eps
            a0 = 1.0 / denom
        else:
            qa = float(np.quantile(absx, min(0.99, max(0.5, self.q_a))))
            a0 = 1.0 / (qa + self.eps)
        # multiplicative cap safeguard
        a_med = a0  # since we took scalar surrogate
        a_max = self.k_cap * a_med
        a_scalar = float(min(a0, a_max))
        a_vec = np.full((n_feat,), a_scalar, dtype=float)

        # gamma calibration
        s_max = max(self._s_b_cycle)
        qg = float(np.quantile(np.abs(a_vec * x[:n_feat]), min(0.999, max(0.5, self.q_g))))
        theta_target = float(self.theta_target0)
        if qg <= 0:
            gamma = 1.0
        else:
            gamma = theta_target / (self.kappa * s_max * qg)
        gamma = float(max(self.eps, gamma))

        # remediation loop for coverage
        def enumerate_thetas() -> np.ndarray:
            thetas: List[float] = []
            for b in range(B):
                s_b = self._s_b_cycle[b % len(self._s_b_cycle)]
                o_b = (b * o_step) % n_feat
                d1 = (o_b + d1_step + b) % n_feat
                d2 = (o_b + d2_step + 2 * b) % n_feat
                for q in range(Q):
                    sig = (o_b + s_sigma * q) % n_feat
                    t_tau = self.kappa * gamma * s_b * a_vec[(sig + d1) % n_feat] * x[(sig + d1) % n_feat]
                    t_sig = self.kappa * gamma * s_b * a_vec[sig] * x[sig]
                    t_par = self.kappa * gamma * s_b * a_vec[(sig + d2) % n_feat] * x[(sig + d2) % n_feat]
                    thetas.extend([abs(t_tau), abs(t_sig), abs(t_par)])
            return np.array(thetas, dtype=float)

        def frac_in_range(th: np.ndarray, thr: float) -> float:
            return float(np.mean(th <= thr)) if th.size else 1.0

        F_act = frac_in_range(enumerate_thetas(), theta_target)
        q_a_local = self.q_a
        steps = 0
        while F_act < self.coverage_target and steps < 3:
            # Step 1 already applied (cap). Step 2: increase q_a to reduce a_j
            q_a_local = min(0.99, q_a_local + 0.05)
            qa = float(np.quantile(absx, q_a_local))
            a0 = 1.0 / (qa + self.eps)
            a_scalar = float(min(a0, a_max))
            a_vec = np.full((n_feat,), a_scalar, dtype=float)
            qg = float(np.quantile(np.abs(a_vec * x[:n_feat]), min(0.999, max(0.5, self.q_g))))
            if qg <= 0:
                gamma = 1.0
            else:
                gamma = theta_target / (self.kappa * s_max * qg)
            gamma = float(max(self.eps, gamma))
            F_act = frac_in_range(enumerate_thetas(), theta_target)
            if F_act >= self.coverage_target:
                break
            # Step 3: tighten theta_target deterministically
            theta_target *= 0.9
            if qg > 0:
                gamma = theta_target / (self.kappa * s_max * qg)
            gamma = float(max(self.eps, gamma))
            F_act = frac_in_range(enumerate_thetas(), theta_target)
            steps += 1
        # final safety fallback if still low
        if F_act < (self.coverage_target - 0.10):
            gamma *= 0.5
        gamma *= self.gamma_multiplier
        return a_vec, float(gamma), np.array([theta_target], dtype=float)

    def _UM(self, wires: List[int]) -> None:
        # two-layer CNOT brickwork
        n = len(wires)
        for i in range(0, n - 1, 2):
            qml.CNOT(wires=[wires[i], wires[i + 1]])
        for i in range(1, n - 1, 2):
            qml.CNOT(wires=[wires[i], wires[i + 1]])

    def _CZ_brick(self, wires: List[int], offset: int = 0) -> None:
        n = len(wires)
        start = offset % 2
        for i in range(start, n - 1, 2):
            qml.CZ(wires=[wires[i], wires[i + 1]])
        for i in range(1 - start, n - 1, 2):
            qml.CZ(wires=[wires[i], wires[i + 1]])

    def _diffuser(self, wires: List[int], offset: int) -> None:
        for w in wires:
            qml.Hadamard(wires=w)
        self._CZ_brick(wires=wires, offset=offset)
        for w in wires:
            qml.Hadamard(wires=w)

    def _prepare_cfg(self, n_feat: int, Q: int) -> Dict:
        if n_feat in self._cfg_cache:
            return self._cfg_cache[n_feat]
        cfg: Dict = {}
        stride_info = self._select_stride_offsets(n_feat, Q)
        cfg.update(stride_info)
        B = self.blocks if (self.blocks is not None and self.blocks > 0) else self._auto_blocks(n_feat, Q)
        cfg["B"] = int(B)
        self._cfg_cache[n_feat] = cfg
        return cfg

    def _build_synthetic_padding(self, x: np.ndarray, Q: int) -> np.ndarray:
        # Generate deterministic synthetic linear features if N_feat < Q using a Sylvester-Hadamard projection
        n_feat = x.shape[0]
        if n_feat >= Q:
            return x
        # Build Hadamard matrix H of size p x p, p is next power of two >= n_feat
        p = 1
        while p < max(n_feat, Q):
            p <<= 1
        H = np.array([[1]], dtype=float)
        while H.shape[0] < p:
            H = np.block([[H, H], [H, -H]])
        H = H / math.sqrt(H.shape[0])
        # Use first (Q - n_feat) rows (starting from n_feat index) over first n_feat columns as padders
        extra_rows = Q - n_feat
        proj = H[n_feat : n_feat + extra_rows, :n_feat]
        syn = proj @ x[:n_feat]
        return np.concatenate([x[:n_feat], syn.astype(float)], axis=0)

    # ===================================== main circuit =====================================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Canon-HIS-LCG-γ v12++ feature map.
        The input data is one PCA-compressed MNIST sample (default 80 features, scaled to [0,1]).

        Args:
            x (np.ndarray): input data shape is (N_feat,).
        """
        # Handle N_feat and optional deterministic padding
        Q = int(self.n_qubits)
        x = np.asarray(x, dtype=float).ravel()
        N_feat_in = int(x.shape[0])
        if N_feat_in < Q:
            x_eff = self._build_synthetic_padding(x, Q)
        else:
            x_eff = x[:N_feat_in]
        n_feat = int(x_eff.shape[0])

        # Prepare deterministic configuration per n_feat
        cfg = self._prepare_cfg(n_feat=n_feat, Q=Q)
        s_sigma = int(cfg["s_sigma"])  # stride
        o_step = int(cfg["o_step"])    # block-wise offset step
        d1_step = int(cfg["d1_step"])  # displacement 1
        d2_step = int(cfg["d2_step"])  # displacement 2
        B = int(cfg["B"])             # number of blocks

        # Scales and gamma
        a_vec, gamma, _ = self._angles_and_gamma(
            x=x_eff, n_feat=n_feat, Q=Q, B=B, s_sigma=s_sigma, o_step=o_step, d1_step=d1_step, d2_step=d2_step
        )

        wires = list(range(Q))

        # Encoding blocks (canonical order per design)
        for b in range(B):
            s_b = float(self._s_b_cycle[b % len(self._s_b_cycle)])
            o_b = (b * o_step) % n_feat
            d1_b = (o_b + d1_step + b) % n_feat
            d2_b = (o_b + d2_step + 2 * b) % n_feat

            # Single-qubit uploads: product_q RZ(θ_tau) A_{b,q}(θ_sigma)
            for q in range(Q):
                sig = (o_b + s_sigma * q) % n_feat
                idx_tau = (sig + d1_b - o_b) % n_feat  # map via tau_b(q) = (sigma + d1_b) mod n_feat
                idx_tau = (sig + d1_b) % n_feat
                idx_sig = sig
                theta_tau = self.kappa * gamma * s_b * a_vec[idx_tau] * x_eff[idx_tau]
                theta_sig = self.kappa * gamma * s_b * a_vec[idx_sig] * x_eff[idx_sig]
                qml.RZ(phi=theta_tau, wires=wires[q])
                if ((b + q) % 2) == 0:
                    qml.RX(phi=theta_sig, wires=wires[q])
                else:
                    qml.RY(phi=theta_sig, wires=wires[q])

            # Parity compute-uncompute: U_M^† (prod_q RZ(θ_tau2)) U_M
            qml.adjoint(self._UM)(wires)
            for q in range(Q):
                sig = (o_b + s_sigma * q) % n_feat
                idx_tau2 = (sig + d2_b) % n_feat
                theta_tau2 = self.kappa * gamma * s_b * a_vec[idx_tau2] * x_eff[idx_tau2]
                qml.RZ(phi=theta_tau2, wires=wires[q])
            self._UM(wires)

            # Diffuser: H^{⊗Q} -> CZ brickwork (alternating offset) -> H^{⊗Q}
            self._diffuser(wires=wires, offset=(b % 2))
