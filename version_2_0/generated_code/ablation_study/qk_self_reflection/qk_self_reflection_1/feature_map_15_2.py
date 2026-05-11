import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional
import math


class QuotaTunedDualAxisTriMix2CHFeatureMap(BaseFeatureMap):
    """Quota‑Tuned Dual‑Axis TriMix‑2CH (Non‑Overlap, Budget‑Split YY + Coverage Quotas).

    Linear, deterministic feature map with:
    - Non-overlapping per-pass uploads (every feature used exactly once per pass; zero-padded slice end).
    - Full-rank, linear prefilter per slice (orthonormal U_PF with a fixed diagonal envelope D_env).
    - Strictly linear single-qubit angle embeddings.
    - Structured two-local TriMix: A (circulant ZZ by offsets), B (nearest-neighbour XY brickwork),
      C (budget-split ZZ/XX/YY with quotas and attenuation).

    Defaults are tuned for a 10-qubit noiseless simulator but work for any n_qubits >= 1.

    Args:
        n_qubits (int): number of qubits.
        lambda_decay (float, optional): geometric attenuation factor λ for B/C mixers. Default 0.93.
        theta0 (float, optional): base angle θ0 for B-mixer IsingXY. Default π/9.
        gamma0 (float, optional): base budget γ0 for C-mixer. Default π/8.
        rho_split (float, optional): budget fraction ρ to YY on odd C-layers. Default 0.25.
        k_offsets (int, optional): max number of distance offsets per A/C layer (degree cap). Default None → min(3, W//2).
        repeat_guard (int, optional): number of previous layers to exclude offsets from. Default 2.
        horizon_M (int, optional): coverage quota horizon in layers. Default None → max(3*W, 12).
        alpha_X (float, optional): RX scale for pass X. Default π/2.
        beta_X (float, optional): RZ scale for pass X. Default π/2.
        alpha_Y (float, optional): RY scale for pass Y. Default π/2.
        beta_Y (float, optional): RZ scale for pass Y. Default π/2.
        alpha_aux_X (float, optional): small auxiliary RY scale in pass X for early layers. Default π/(4*sqrt(6)).
        alpha_aux_Y (float, optional): small auxiliary RX scale in pass Y for early layers. Default π/(4*sqrt(6)).
        tap_frac (float, optional): fraction of layers per pass to apply auxiliary rotations. Default 0.25.
        nu_aux (int, optional): step for rotating auxiliary wire set (gcd(nu_aux, W)=1 recommended). Default 3.
        eta_env (float, optional): envelope amplitude η for D_env = diag(1 + η*cos(2πk/W)). Default 0.10.
        vdc_base (int, optional): base prime for van der Corput sequence. Default 7.
        use_bit_reversal (bool, optional): apply bit-reversal permutation to vdc index. Default True.
    """

    # caps on two-local allocations
    _PHI_MAX_ZZ: float = 0.6
    _PHI_MAX_XX: float = 0.6
    _PHI_MAX_YY: float = 0.6

    def __init__(
        self,
        n_qubits: int,
        lambda_decay: float = 0.93,
        theta0: float = math.pi / 9.0,
        gamma0: float = math.pi / 8.0,
        rho_split: float = 0.25,
        k_offsets: Optional[int] = None,
        repeat_guard: int = 2,
        horizon_M: Optional[int] = None,
        alpha_X: float = math.pi / 2.0,
        beta_X: float = math.pi / 2.0,
        alpha_Y: float = math.pi / 2.0,
        beta_Y: float = math.pi / 2.0,
        alpha_aux_X: float = math.pi / (4.0 * math.sqrt(6.0)),
        alpha_aux_Y: float = math.pi / (4.0 * math.sqrt(6.0)),
        tap_frac: float = 0.25,
        nu_aux: int = 3,
        eta_env: float = 0.10,
        vdc_base: int = 7,
        use_bit_reversal: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.lambda_decay: float = float(lambda_decay)
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.rho_split: float = float(rho_split)
        self.k_offsets: Optional[int] = None if k_offsets is None else int(k_offsets)
        self.repeat_guard: int = max(0, int(repeat_guard))
        self.horizon_M_default: Optional[int] = None if horizon_M is None else int(horizon_M)
        self.alpha_X: float = float(alpha_X)
        self.beta_X: float = float(beta_X)
        self.alpha_Y: float = float(alpha_Y)
        self.beta_Y: float = float(beta_Y)
        self.alpha_aux_X: float = float(alpha_aux_X)
        self.alpha_aux_Y: float = float(alpha_aux_Y)
        self.tap_frac: float = float(tap_frac)
        self.nu_aux: int = int(nu_aux)
        self.eta_env: float = float(eta_env)
        self.vdc_base: int = int(vdc_base)
        self.use_bit_reversal: bool = bool(use_bit_reversal)

        # device width & per-pass transforms
        self.W: int = self.n_qubits
        self._basis_X: np.ndarray = self._make_orthonormal_basis(self.W, prefer_hadamard=True)
        self._basis_Y: np.ndarray = self._make_dct2(self.W)
        self._env_vec: np.ndarray = self._make_env_vec(self.W, self.eta_env)
        self._C_env: float = self._compute_C_env(self._env_vec)

        # coverage memory per pass
        self._prev_offsets_X: List[List[int]] = []
        self._prev_offsets_Y: List[List[int]] = []
        self._history_X: List[List[int]] = []
        self._history_Y: List[List[int]] = []

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        F: int = int(x.shape[0])
        W: int = self.W
        if W <= 0:
            return

        # per-pass layer count (non-overlap packing, zero-pad if last slice undersized)
        L_per_pass: int = (F + W - 1) // W  # ceil(F/W)
        L_tap: int = max(0, int(math.ceil(self.tap_frac * L_per_pass)))

        # pass X then Y
        for pass_name in ("X", "Y"):
            self._reset_pass_memory(pass_name)
            for ell in range(L_per_pass):
                # pack indices (non-overlap; zero padding beyond F)
                start = ell * W
                idxs = [start + j for j in range(W)]
                x_slice = np.zeros(W, dtype=float)
                for j in range(W):
                    if idxs[j] < F:
                        x_slice[j] = float(x[idxs[j]])

                # prefilter: y = U_PF · D_env · x_slice (C_env normalizes RMS)
                U = self._basis_X if pass_name == "X" else self._basis_Y
                y = U @ (self._env_vec * x_slice)
                y = self._C_env * y

                # upload: strict linear angles
                for j in range(W):
                    w = j
                    yj = float(y[j])
                    if pass_name == "X":
                        qml.RZ(phi=self.beta_X * yj, wires=w)
                        qml.RX(phi=self.alpha_X * yj, wires=w)
                    else:
                        qml.RZ(phi=self.beta_Y * yj, wires=w)
                        qml.RY(phi=self.alpha_Y * yj, wires=w)

                # auxiliary small rotation for early layers on a rotating subset of wires
                if ell < L_tap and W >= 1:
                    aux_size = max(1, int(math.ceil(0.3 * W)))
                    S_w = [((ell * self.nu_aux) + t) % W for t in range(aux_size)]
                    t_lin = 1.0 - (float(ell) / max(1.0, float(L_tap)))
                    if pass_name == "X":
                        for j in S_w:
                            qml.RY(phi=(self.alpha_aux_X * t_lin * float(y[j])), wires=j)
                    else:
                        for j in S_w:
                            qml.RX(phi=(self.alpha_aux_Y * t_lin * float(y[j])), wires=j)

                # TriMix block: H ∘ C ∘ H ∘ B ∘ H ∘ A
                self._apply_all_H(W)

                # A-stage: circulant ZZ using selected offsets with quotas
                S_A = self._select_offsets(pass_name=pass_name, ell=ell)
                self._apply_A_mixer(W=W, offsets=S_A)

                self._apply_all_H(W)

                # B-stage: nearest-neighbour IsingXY with attenuation
                theta_ell = self.theta0 * (self.lambda_decay ** float(ell)) * math.sqrt(max(1, len(S_A)) / max(1.0, float(W)))
                self._apply_B_mixer_xy(W=W, theta=float(theta_ell), layer_index=ell)

                self._apply_all_H(W)

                # C-stage: budget-split
                phi_budget = 2.0 * self.gamma0 * (self.lambda_decay ** float(ell)) * math.sqrt(max(1, len(S_A)) / max(1.0, float(W)))
                self._apply_C_mixer(W=W, offsets=S_A, phi_budget=float(phi_budget), odd_layer=(ell % 2 == 1))

                self._apply_all_H(W)

    # ---------- helper: transforms and envelope ----------
    @staticmethod
    def _make_env_vec(W: int, eta: float) -> np.ndarray:
        k = np.arange(W, dtype=float)
        g = np.cos(2.0 * math.pi * k / max(1.0, float(W)))
        d = 1.0 + float(eta) * g
        return d.astype(float)

    @staticmethod
    def _compute_C_env(d_vec: np.ndarray) -> float:
        W = float(len(d_vec))
        denom = float(np.sum(d_vec * d_vec) / max(1.0, W))
        return 1.0 / math.sqrt(max(1e-12, denom))

    @staticmethod
    def _hadamard_matrix(W: int) -> Optional[np.ndarray]:
        if W <= 0:
            return None
        # only exact Sylvester for power-of-two
        if (W & (W - 1)) != 0:
            return None
        H = np.array([[1.0]])
        size = 1
        while size < W:
            H = np.block([[H, H], [H, -H]])
            size *= 2
        return (H[:W, :W] / math.sqrt(float(W))).astype(float)

    @staticmethod
    def _qr_orthonormal(W: int, seed: int = 1337) -> np.ndarray:
        rng = np.random.RandomState(seed + 97 * W)
        A = rng.normal(size=(W, W))
        Q, R = np.linalg.qr(A)
        # make diag(R) positive for deterministic sign
        signs = np.sign(np.diag(R))
        signs[signs == 0.0] = 1.0
        Q = Q * signs
        return Q.astype(float)

    def _make_orthonormal_basis(self, W: int, prefer_hadamard: bool = True) -> np.ndarray:
        if prefer_hadamard:
            H = self._hadamard_matrix(W)
            if H is not None:
                return H
        return self._qr_orthonormal(W, seed=2025)

    @staticmethod
    def _make_dct2(W: int) -> np.ndarray:
        M = np.zeros((W, W), dtype=float)
        factor = math.pi / float(W)
        for k in range(W):
            ck = math.sqrt(1.0 / W) if k == 0 else math.sqrt(2.0 / W)
            for j in range(W):
                M[k, j] = ck * math.cos(factor * (j + 0.5) * k)
        return M

    # ---------- helper: van der Corput and candidates ----------
    @staticmethod
    def _bit_reverse(n: int) -> int:
        # simple 16-bit reversal for deterministic scrambling
        b = '{:016b}'.format(n)
        return int(b[::-1], 2)

    def _vdc(self, n: int, base: int) -> float:
        # van der Corput sequence in [0,1)
        v = 0.0
        denom = 1.0
        nn = n
        while nn > 0:
            nn, rem = divmod(nn, base)
            denom *= base
            v += rem / denom
        return v

    def _candidate_offsets(self, W: int, pass_name: str, ell: int) -> List[int]:
        if W <= 1:
            return []
        # low-discrepancy offsets from vdc, bit-reversed indexing
        base = max(2, self.vdc_base)
        seq_count = max(2 * W, 16)
        cand = set()
        for n in range(seq_count):
            idx = self._bit_reverse(n) if self.use_bit_reversal else n
            s = self._vdc(idx + 1 + (0 if pass_name == 'X' else base), base)
            o = int(math.floor(W * s)) % W
            if o != 0:
                cand.add(min(o, W - o))
        # include small arithmetic offsets
        for d in (1, 2, 3):
            if d < W:
                cand.add(d)
        L = sorted(cand)
        # restrict to distance classes 1..floor(W/2)
        L = [d for d in L if 1 <= d <= (W // 2)]
        if not L:
            L = list(range(1, (W // 2) + 1))
        return L

    # ---------- helper: quotas and selection ----------
    def _reset_pass_memory(self, pass_name: str) -> None:
        if pass_name == 'X':
            self._prev_offsets_X = []
            self._history_X = []
        else:
            self._prev_offsets_Y = []
            self._history_Y = []

    def _get_prev_sets(self, pass_name: str) -> List[List[int]]:
        return self._prev_offsets_X if pass_name == 'X' else self._prev_offsets_Y

    def _set_prev_sets(self, pass_name: str, new_set: List[int]) -> None:
        if pass_name == 'X':
            self._prev_offsets_X.append(new_set)
            if len(self._prev_offsets_X) > self.repeat_guard:
                self._prev_offsets_X.pop(0)
            self._history_X.append(new_set)
            if len(self._history_X) > self._horizon_M(self.W):
                self._history_X.pop(0)
        else:
            self._prev_offsets_Y.append(new_set)
            if len(self._prev_offsets_Y) > self.repeat_guard:
                self._prev_offsets_Y.pop(0)
            self._history_Y.append(new_set)
            if len(self._history_Y) > self._horizon_M(self.W):
                self._history_Y.pop(0)

    def _horizon_M(self, W: int) -> int:
        if self.horizon_M_default is not None:
            return max(1, int(self.horizon_M_default))
        return max(12, 3 * int(W))

    def _k_cap(self, W: int) -> int:
        if self.k_offsets is not None:
            return max(1, min(W // 2, int(self.k_offsets)))
        return max(1, min(3, W // 2))

    @staticmethod
    def _circ_dist(a: int, b: int, W: int) -> int:
        d = abs(a - b)
        return min(d, W - d)

    def _select_offsets(self, pass_name: str, ell: int) -> List[int]:
        W = self.W
        kmax = self._k_cap(W)
        candidates = self._candidate_offsets(W=W, pass_name=pass_name, ell=ell)
        prev_sets = self._get_prev_sets(pass_name)
        # memory union for repeat guard
        mem = set()
        for s in prev_sets[-self.repeat_guard:]:
            mem.update(s)
        # coverage quotas within horizon
        history = self._history_X if pass_name == 'X' else self._history_Y
        covered = set()
        for s in history[-self._horizon_M(W):]:
            covered.update(s)
        unmet = [d for d in range(1, (W // 2) + 1) if d not in covered]

        # deterministic rotation of candidates by layer index
        if candidates:
            rot = ell % len(candidates)
            candidates = candidates[rot:] + candidates[:rot]

        chosen: List[int] = []
        while len(chosen) < kmax and candidates:
            pool = [c for c in candidates if c not in mem] or candidates
            best_c = None
            best_score = (-1, -1, -1)  # (min_gap, quota_hit, lexicographic inverse preference)
            for idx, c in enumerate(pool):
                min_gap = self.W if not chosen else min(self._circ_dist(c, s, W) for s in chosen)
                quota_hit = 1 if c in unmet else 0
                score = (min_gap, quota_hit, -idx)
                if score > best_score:
                    best_score = score
                    best_c = c
            if best_c is None:
                break
            chosen.append(best_c)
            if best_c in unmet:
                unmet.remove(best_c)
            candidates.remove(best_c)
        self._set_prev_sets(pass_name, chosen)
        return chosen

    # ---------- helper: mixers ----------
    @staticmethod
    def _apply_all_H(W: int) -> None:
        for j in range(W):
            qml.Hadamard(wires=j)

    def _apply_A_mixer(self, W: int, offsets: List[int]) -> None:
        # small ZZ with weight decreasing in distance
        for s in offsets:
            w_s = 1.0 / (1.0 + float(s))
            phi = 2.0 * 0.07 * w_s  # small fixed base with distance weight
            phi = max(-self._PHI_MAX_ZZ, min(self._PHI_MAX_ZZ, phi))
            for j in range(W):
                k = (j + s) % W
                if j < k:
                    qml.IsingZZ(phi=float(phi), wires=[j, k])

    def _apply_B_mixer_xy(self, W: int, theta: float, layer_index: int) -> None:
        if W < 2:
            return
        pairs: List[Tuple[int, int]]
        # brickwork: even layers (0-1,2-3,...); odd layers shifted (1-2,3-4,... wrap)
        if layer_index % 2 == 0:
            pairs = [(2 * t, (2 * t + 1) % W) for t in range(W // 2)]
        else:
            pairs = [((2 * t + 1) % W, (2 * t + 2) % W) for t in range(W // 2)]
            if W % 2 == 0:
                pairs[-1] = (W - 1, 0)
        for (a, b) in pairs:
            qml.IsingXY(phi=float(theta), wires=[a, b])

    def _apply_C_mixer(self, W: int, offsets: List[int], phi_budget: float, odd_layer: bool) -> None:
        if not offsets or W < 2:
            return
        # deterministic weights per offset
        weights = np.array([1.0 / (1.0 + float(s)) for s in offsets], dtype=float)
        weights = weights / max(1e-12, float(np.sum(weights)))
        if not odd_layer:
            # even: ZZ only
            for idx, s in enumerate(offsets):
                phi = float(weights[idx] * phi_budget)
                phi = max(-self._PHI_MAX_ZZ, min(self._PHI_MAX_ZZ, phi))
                for j in range(W):
                    k = (j + s) % W
                    if j < k:
                        qml.IsingZZ(phi=phi, wires=[j, k])
        else:
            # odd: split to YY and XX
            k_tot = len(offsets)
            n_yy = int(math.ceil(self.rho_split * float(k_tot)))
            S_YY = offsets[:n_yy]
            S_XX = offsets[n_yy:]
            phi_yy_tot = self.rho_split * phi_budget
            phi_xx_tot = (1.0 - self.rho_split) * phi_budget
            # YY allocations
            for s in S_YY:
                idx = offsets.index(s)
                phi = float(weights[idx] * phi_yy_tot)
                phi = max(-self._PHI_MAX_YY, min(self._PHI_MAX_YY, phi))
                for j in range(W):
                    k = (j + s) % W
                    if j < k:
                        # YY via RX(π/2) wrappers around ZZ
                        qml.RX(phi=math.pi / 2.0, wires=j)
                        qml.RX(phi=math.pi / 2.0, wires=k)
                        qml.IsingZZ(phi=phi, wires=[j, k])
                        qml.RX(phi=-math.pi / 2.0, wires=j)
                        qml.RX(phi=-math.pi / 2.0, wires=k)
            # XX allocations
            for s in S_XX:
                idx = offsets.index(s)
                phi = float(weights[idx] * phi_xx_tot)
                phi = max(-self._PHI_MAX_XX, min(self._PHI_MAX_XX, phi))
                for j in range(W):
                    k = (j + s) % W
                    if j < k:
                        # XX via H wrappers around ZZ
                        qml.Hadamard(wires=j)
                        qml.Hadamard(wires=k)
                        qml.IsingZZ(phi=phi, wires=[j, k])
                        qml.Hadamard(wires=j)
                        qml.Hadamard(wires=k)
