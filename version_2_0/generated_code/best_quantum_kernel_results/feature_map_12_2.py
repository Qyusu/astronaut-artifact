import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Set, Dict, Optional
import pennylane as qml


class EC3EdgeSweepAffWinFeatureMap(BaseFeatureMap):
    """EC3-EdgeSweep-AffWin feature map.

    Deterministic, qubit-count-agnostic construction with:
      - Alternating A/B layers: A-layers apply edge-swept EC3 (one matching per layer from a
        chosen circulant step); B-layers apply brickwork IsingXX mixers.
      - Affine window map per layer (multiplicative generator + stride) for feature-to-wire assignment.
      - Strict linear data encoding in all angle parameters; mixers are data-independent.

    Defaults are chosen for strong accuracy on F=80, Q=10 noiseless simulators.

    Args:
        n_qubits (int): number of qubits.
        num_steps (int, optional): number of positive circulant steps to sweep over in A-layers. Defaults to 4.
        steps (Optional[List[int]], optional): explicit positive step magnitudes (< n_qubits). If provided,
            overrides num_steps (deduplicated/sanitized). Defaults to None.
        gamma (float, optional): base two-qubit RZZ angle scale for A-layers. Defaults to np.pi/16.
        beta_mixer (float, optional): B-layer IsingXX mixer angle (data-independent). Defaults to np.pi/12.
        epsilon_lambda (float, optional): small de-alias factor for per-layer two-qubit scale. Defaults to 0.03.
        ra_axis (str, optional): axis for single-qubit linear encoding ("X" or "Y"). Defaults to "X".
        ra_scale (float, optional): scale for RX/RY encoding angles. Defaults to 1.0.
        rz_scale (float, optional): scale for RZ encoding angles. Defaults to 0.5.
        g_generator (int, optional): multiplicative generator base for affine windows (coprime to F). Defaults to 3.
        s0_stride (int, optional): stride for affine windows (coprime to F). Defaults to 7.
    """

    def __init__(
        self,
        n_qubits: int,
        num_steps: int = 4,
        steps: Optional[List[int]] = None,
        gamma: float = float(np.pi / 16.0),
        beta_mixer: float = float(np.pi / 12.0),
        epsilon_lambda: float = 0.03,
        ra_axis: str = "X",
        ra_scale: float = 1.0,
        rz_scale: float = 0.5,
        g_generator: int = 3,
        s0_stride: int = 7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.num_steps: int = max(1, int(num_steps))
        self.gamma: float = float(gamma)
        self.beta_mixer: float = float(beta_mixer)
        self.epsilon_lambda: float = float(epsilon_lambda)
        self.ra_axis: str = (ra_axis or "X").upper()
        if self.ra_axis not in {"X", "Y"}:
            self.ra_axis = "X"
        self.ra_scale: float = float(ra_scale)
        self.rz_scale: float = float(rz_scale)
        self.g_generator: int = int(g_generator)
        self.s0_stride: int = int(s0_stride)

        # robust, non-trainable kappa constant for x in [0,1]
        # sigma_hat ≈ 1.4826 * MAD, MAD≈0.25 for Uniform[0,1] ⇒ sigma_hat≈0.37065
        sigma_hat = 1.4826 * 0.25
        self.kappa_const: float = float(0.6 / (2.0 * sigma_hat))  # ≈ 0.81
        self.kappa_const = float(np.clip(self.kappa_const, 0.1, 1.5))

        # build step set S_pos (positive steps < Q), prefer odd coprime steps for even Q
        if steps is None:
            self.steps_pos: List[int] = self._default_steps(Q=self.n_qubits, k=self.num_steps)
        else:
            cleaned: List[int] = []
            for s in steps:
                s_int = int(abs(s)) % self.n_qubits
                if s_int == 0:
                    continue
                if s_int not in cleaned:
                    cleaned.append(s_int)
            if len(cleaned) == 0:
                cleaned = self._default_steps(Q=self.n_qubits, k=self.num_steps)
            self.steps_pos = cleaned[: self.num_steps]

        # precompute matchings per step (cycle-based EC3 factorization)
        self._step_matchings: Dict[int, List[Set[Tuple[int, int]]]] = {}
        for s in self.steps_pos:
            self._step_matchings[s] = self._make_step_matchings(Q=self.n_qubits, s=s)

        # precompute brickwork patterns for B-layers
        self._brick_even: List[Tuple[int, int]] = []
        self._brick_odd: List[Tuple[int, int]] = []
        for j in range(0, self.n_qubits - 1, 2):
            self._brick_even.append((j, j + 1))
        for j in range(1, self.n_qubits - 1, 2):
            self._brick_odd.append((j, j + 1))

    # ---------------------------- utilities ----------------------------
    def _default_steps(self, Q: int, k: int) -> List[int]:
        # choose odd steps coprime with Q first, then fill with remaining steps
        cand = [s for s in range(1, Q) if math.gcd(s, Q) == 1 and (s % 2 == 1)]
        steps = cand[:k]
        t = 1
        while len(steps) < k and t < Q:
            if t not in steps and t % Q != 0:
                steps.append(t)
            t += 1
        return steps[:k]

    def _make_step_matchings(self, Q: int, s: int) -> List[Set[Tuple[int, int]]]:
        # Build EC3-style 1-factorization for a single step s using cycle decomposition.
        g = math.gcd(Q, s)
        L = Q // g
        num_colours = 2 if (L % 2 == 0) else 3
        globals_m = [set() for _ in range(num_colours)]  # merge across cycles
        for t in range(g):
            cycle: List[int] = []
            v = t
            while True:
                cycle.append(v)
                v = (v + s) % Q
                if v == t:
                    break
            # edges around the cycle (directed), we make undirected canonical pairs
            for i in range(L):
                u = cycle[i]
                w = cycle[(i + 1) % L]
                e = (u, w) if u < w else (w, u)
                globals_m[i % num_colours].add(e)
        # deduplicate identical matchings (can happen for 2-cycles like s=Q//2)
        uniq: Dict[frozenset, Set[Tuple[int, int]]] = {}
        for M in globals_m:
            if len(M) == 0:
                continue
            uniq[frozenset(M)] = M
        return [set(m) for m in uniq.values()]

    def _lambda_for_layer(self, ell: int, T: int) -> float:
        # de-alias scalar: centered linear ramp with small amplitude epsilon_lambda
        center = 0.5 * (T + 1)
        norm = max(1.0, 0.5 * T)
        return 1.0 + self.epsilon_lambda * ((ell - center) / norm)

    def _apply_single_enc(self, angle: float, wire: int) -> None:
        if self.ra_axis == "X":
            qml.RX(phi=angle, wires=wire)
        else:
            qml.RY(phi=angle, wires=wire)

    def _affine_window_indices(self, F: int, Q: int, ell: int, is_A: bool) -> List[int]:
        # a_ell^p = g^{ell_p} mod F, b_ell^p = (s0 * ell_p) mod F
        # ensure g and s0 are coprime to F deterministically
        g0 = (self.g_generator % F) or 1
        while math.gcd(g0, F) != 1:
            g0 = (g0 + 1) % F or 1
        s0 = (self.s0_stride % F) or 1
        while math.gcd(s0, F) != 1:
            s0 = (s0 + 1) % F or 1
        lp = (ell + 1) // 2 if is_A else ell // 2
        a = pow(g0, lp, F)
        b = (s0 * lp) % F
        idxs: List[int] = []
        base_shift = (lp - 1) * Q
        for j in range(Q):
            base = base_shift + j
            f_idx = (a * base + b) % F
            idxs.append(int(f_idx))
        return idxs

    # ------------------------- main circuit -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the EC3-EdgeSweep-AffWin feature map.

        Args:
            x (np.ndarray): input data shape is (F,), F is typically 80 (PCA-compressed).
        """
        Q = self.n_qubits
        F = int(x.shape[0])
        L_pass = (F + Q - 1) // Q  # ceil(F/Q)
        T = 2 * L_pass
        kappa = self.kappa_const

        for ell in range(1, T + 1):
            is_A = (ell % 2 == 1)
            f_idxs = self._affine_window_indices(F=F, Q=Q, ell=ell, is_A=is_A)
            lam = self._lambda_for_layer(ell=ell, T=T)

            # Strict linear single-qubit encodings (on every layer)
            for j in range(Q):
                xf = float(x[f_idxs[j]])
                self._apply_single_enc(angle=self.ra_scale * kappa * xf, wire=j)
                qml.RZ(phi=self.rz_scale * kappa * xf, wires=j)

            if is_A:
                # Edge-sweep: one active step per A-layer, choose its EC3 matching deterministically
                ell_A = (ell + 1) // 2
                s = self.steps_pos[(ell_A - 1) % len(self.steps_pos)]
                matchings = self._step_matchings[s]
                M = matchings[(ell_A - 1) % len(matchings)]
                for (u, v) in sorted(M):
                    fu = f_idxs[u]
                    fv = f_idxs[v]
                    ang = lam * self.gamma * kappa * (float(x[fu]) + float(x[fv]))
                    qml.IsingZZ(phi=ang, wires=[u, v])
            else:
                # Brickwork IsingXX mixer (data-independent)
                ell_B = ell // 2
                pairs = self._brick_even if (ell_B % 2 == 1) else self._brick_odd
                for (u, v) in pairs:
                    qml.IsingXX(phi=self.beta_mixer, wires=[u, v])
