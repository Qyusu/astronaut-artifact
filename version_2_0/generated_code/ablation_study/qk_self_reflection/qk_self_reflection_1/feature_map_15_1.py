import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict, Optional
import math


class OverlapBasisTriMix2CHRefinedV2FeatureMap(BaseFeatureMap):
    """Overlap-Basis TriMix-2CH (Refined v2) Feature Map.

    Implements a linear, deterministic multi-basis re-upload feature map with two-pass (X, Y)
    uploads, balanced energy accounting, and structured two-local mixers (A/B/C) using only
    linear functions of the input features.

    Notes:
    - Works for any number of qubits (n_qubits > 1). Evaluation target: n_qubits = 10.
    - Input x is assumed to be a 1D array with values in [0, 1], typically length 80.
    - No measurements are performed here; this class only prepares the unitary U(x).

    Args:
        n_qubits (int): number of qubits
        reuploads (int, optional): replicate factor U per pass. Default is 2.
        lambda_decay (float, optional): geometric decay factor λ used in B/C mixers. Default 0.93.
        theta0 (float, optional): base angle θ0 for iSWAP-family B-mixer. Default π/9.
        gamma0 (float, optional): base half-budget γ0 for C-mixer. Default π/8.
        rho_split (float, optional): fraction ρ of C-mixer budget allocated to YY on odd layers. Default 0.6.
        tau_A0 (float, optional): base ZZ expander coefficient for A-mixer. Default 0.07.
        epsilon_r (float, optional): small linear dither ε for RX/RY scaling. Default 0.10.
        epsilon_z (float, optional): small linear dither ε for RZ scaling. Default 0.10.
        delta_idx (float, optional): tiny index-dependent phase offset magnitude δ_idx (radians). Default 0.0035.
        k_offsets (Optional[int], optional): number of distance classes k picked per layer for A/C. Default None → min(3, W//2).
    """

    # Fixed non-essential constants
    _PHI_MAX_XX: float = 0.6
    _PHI_MAX_YY: float = 0.6
    _PHI_MAX_ZZ: float = 0.6
    _TRANSFORMS_ORDER: Tuple[str, ...] = ("HAD", "DCT", "RDFT")
    _GOLDEN_ANGLE: float = (math.sqrt(5.0) - 1.0) * math.pi  # deterministic sign pattern

    def __init__(
        self,
        n_qubits: int,
        reuploads: int = 2,
        lambda_decay: float = 0.93,
        theta0: float = math.pi / 9.0,
        gamma0: float = math.pi / 8.0,
        rho_split: float = 0.6,
        tau_A0: float = 0.07,
        epsilon_r: float = 0.10,
        epsilon_z: float = 0.10,
        delta_idx: float = 0.0035,
        k_offsets: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.reuploads: int = max(1, int(reuploads))
        self.lambda_decay: float = float(lambda_decay)
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.rho_split: float = float(rho_split)
        self.tau_A0: float = float(tau_A0)
        self.epsilon_r: float = float(epsilon_r)
        self.epsilon_z: float = float(epsilon_z)
        self.delta_idx: float = float(delta_idx)
        self.k_offsets_default: Optional[int] = None if k_offsets is None else int(k_offsets)

        # dynamic caches (set on first call or when input size changes)
        self._F: Optional[int] = None  # feature length cache
        self._alpha_X: Optional[np.ndarray] = None
        self._beta_X: Optional[np.ndarray] = None
        self._alpha_Y: Optional[np.ndarray] = None
        self._beta_Y: Optional[np.ndarray] = None
        self._sZ: Optional[np.ndarray] = None  # ±1 signs per feature
        self._sR: Optional[np.ndarray] = None  # ±1 signs per feature
        self._phi_idx: Optional[np.ndarray] = None  # tiny offsets per feature

        # precomputed per-width (W = n_qubits) structures
        self._W: int = self.n_qubits
        self._had_available: bool = self._is_power_of_two(self._W)
        self._D_env_vec: np.ndarray = self._make_env(self._W)
        self._C_env: float = self._compute_C_env(self._D_env_vec)
        self._U_mats: Dict[str, np.ndarray] = self._build_U_mats(self._W, self._TRANSFORMS_ORDER)
        # wire packing map Γ_pack: identity here (deterministic); customize if desired
        self._wire_map: List[int] = list(range(self._W))

    # ============== core public ==============
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (F,), values in [0, 1].
        """
        # ensure caches for feature-dependent constants
        F: int = int(x.shape[0])
        self._ensure_feature_cache(F)

        W: int = self._W
        U: int = self.reuploads
        c_U: float = 1.0 / math.sqrt(float(U))

        # layers per pass: ensure near-exact U reuploads per feature
        blocks_per_cover: int = (F + W - 1) // W  # ceil(F/W)
        L_per_pass: int = U * blocks_per_cover

        # selection memory for quotas (per pass)
        prev_A_sets_X: List[List[int]] = []
        prev_A_sets_Y: List[List[int]] = []

        # two passes: P in {"X", "Y"}
        for pass_name in ("X", "Y"):
            for ell in range(L_per_pass):
                # indices for this slice (deterministic packing into W-sized blocks)
                block_idx = ell % blocks_per_cover
                start = (block_idx * W) % F
                f_idx = [(start + j) % F for j in range(W)]
                x_slice = x[f_idx]

                # prefilter selection and application: cycle through transform set
                tr_key = self._pick_transform_key(ell)
                U_mat = self._U_mats[tr_key]
                y = U_mat @ x_slice  # orthonormal transform
                # envelope: diagonal in basis channel space, then RMS normalizer C_env
                y = self._C_env * (self._D_env_vec * y)

                # upload on logical wires j -> physical wires via wire_map
                for j in range(W):
                    w = self._wire_map[j]
                    f = f_idx[j]
                    yj = float(y[j])

                    if pass_name == "X":
                        rz_angle = c_U * (self._beta_X[f] * (1.0 + self.epsilon_z * self._sZ[f]) * yj + self._phi_idx[f])
                        rx_angle = c_U * (self._alpha_X[f] * (1.0 + self.epsilon_r * self._sR[f]) * yj)
                        qml.RZ(phi=rz_angle, wires=w)
                        qml.RX(phi=rx_angle, wires=w)
                    else:  # "Y"
                        rz_angle = c_U * (self._beta_Y[f] * (1.0 + self.epsilon_z * self._sZ[f]) * yj + self._phi_idx[f])
                        ry_angle = c_U * (self._alpha_Y[f] * (1.0 + self.epsilon_r * self._sR[f]) * yj)
                        qml.RZ(phi=rz_angle, wires=w)
                        qml.RY(phi=ry_angle, wires=w)

                # mixers and expanders per block
                # H ∘ U_C ∘ H ∘ U_B ∘ H ∘ U_A, sandwiched by Γ_pack (identity here)
                # A-mixer (ZZ expander) with deterministic distance selection
                if pass_name == "X":
                    S_prev = prev_A_sets_X
                else:
                    S_prev = prev_A_sets_Y

                k_off = self._determine_k_offsets(W)
                A_set = self._select_offsets_greedy(W=W, k=k_off, ell=ell, prev_sets=S_prev)
                if pass_name == "X":
                    prev_A_sets_X.append(A_set)
                    if len(prev_A_sets_X) > 2:
                        prev_A_sets_X.pop(0)
                else:
                    prev_A_sets_Y.append(A_set)
                    if len(prev_A_sets_Y) > 2:
                        prev_A_sets_Y.pop(0)

                # Apply H
                self._apply_all_H(W)
                # U_A
                self._apply_A_mixer(W=W, offsets=A_set)
                # H
                self._apply_all_H(W)

                # U_B (iSWAP-family via XX + YY commuting pieces)
                k_ref = max(1, len(A_set))
                theta_ell = self.theta0 * (self.lambda_decay ** float(ell)) * math.sqrt(k_ref / max(1.0, float(W)))
                self._apply_B_mixer(W=W, theta=theta_ell, layer_index=ell)

                # H
                self._apply_all_H(W)

                # U_C (budgeted Ising expander with budget split)
                phi_budget = 2.0 * self.gamma0 * (self.lambda_decay ** float(ell)) * math.sqrt(k_ref / max(1.0, float(W)))
                self._apply_C_mixer(W=W, offsets=A_set, phi_budget=phi_budget, odd_layer=(ell % 2 == 1))

                # final H of the block
                self._apply_all_H(W)

    # ============== helpers (feature-dependent constants) ==============
    def _ensure_feature_cache(self, F: int) -> None:
        if self._F == F and self._alpha_X is not None:
            return
        self._F = F
        idx = np.arange(F, dtype=float)
        frac = lambda z: z - np.floor(z)
        # index-dependent base scales (incommensurate)
        self._alpha_X = (math.pi / 2.0) * (0.8 + 0.4 * frac(idx * math.sqrt(2.0)))
        self._beta_X = math.pi * (0.8 + 0.4 * frac(idx * math.sqrt(3.0)))
        self._alpha_Y = (math.pi / math.sqrt(2.0)) * (0.8 + 0.4 * frac(idx * math.sqrt(5.0)))
        self._beta_Y = (math.pi / math.sqrt(3.0)) * (0.8 + 0.4 * frac(idx * math.sqrt(7.0)))
        # deterministic sign tables (Legendre-like)
        sgn = np.sign(np.sin((idx + 1.0) * self._GOLDEN_ANGLE))
        sgn[sgn == 0.0] = 1.0
        self._sZ = sgn.astype(int)
        self._sR = np.sign(np.cos((idx + 0.5) * self._GOLDEN_ANGLE)).astype(int)
        self._sR[self._sR == 0] = 1
        # tiny injective offset
        self._phi_idx = self.delta_idx * self._sZ.astype(float)

    # ============== helpers (prefilter & envelopes) ==============
    @staticmethod
    def _is_power_of_two(n: int) -> bool:
        return n > 0 and ((n & (n - 1)) == 0)

    @staticmethod
    def _hadamard_matrix(n: int) -> np.ndarray:
        # Sylvester (only for power-of-two)
        H = np.array([[1.0]])
        size = 1
        while size < n:
            H = np.block([[H, H], [H, -H]])
            size *= 2
        return H[:n, :n] / math.sqrt(float(n))

    @staticmethod
    def _dct2_matrix(n: int) -> np.ndarray:
        M = np.zeros((n, n), dtype=float)
        factor = math.pi / float(n)
        for k in range(n):
            ck = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
            for j in range(n):
                M[k, j] = ck * math.cos(factor * (j + 0.5) * k)
        return M

    @staticmethod
    def _real_dft_tiling(n: int) -> np.ndarray:
        # Orthornormal real DFT tiling using cos/sin rows
        rows: List[np.ndarray] = []
        j = np.arange(n, dtype=float)
        # k=0 (DC)
        rows.append(np.ones(n, dtype=float) / math.sqrt(float(n)))
        kmax = n // 2
        for k in range(1, kmax + 1):
            ang = 2.0 * math.pi * k * j / float(n)
            if k < n / 2 or n % 2 == 1:
                rows.append(math.sqrt(2.0 / float(n)) * np.cos(ang))
                rows.append(math.sqrt(2.0 / float(n)) * np.sin(ang))
            else:  # Nyquist for even n (pure cosine)
                rows.append(np.cos(ang) / math.sqrt(float(n)))
        M = np.stack(rows, axis=0)
        return M[:n, :n]

    @staticmethod
    def _make_env(n: int, gamma_env: float = 0.15) -> np.ndarray:
        # Gaussian-shaped constants over basis channels (linear, fixed)
        k = np.arange(n, dtype=float)
        k0 = 0.5 * (n - 1)
        d = np.exp(-gamma_env * (k - k0) ** 2)
        return d.astype(float)

    @staticmethod
    def _compute_C_env(d_vec: np.ndarray) -> float:
        # C_env = 1 / sqrt( sum_k d_k^2 / W )
        W = float(d_vec.shape[0])
        return 1.0 / math.sqrt(float(np.sum(d_vec * d_vec) / W))

    def _build_U_mats(self, W: int, order: Tuple[str, ...]) -> Dict[str, np.ndarray]:
        mats: Dict[str, np.ndarray] = {}
        for key in order:
            if key == "HAD":
                if self._had_available:
                    mats[key] = self._hadamard_matrix(W)
                else:
                    # fallback to identity if Hadamard size not supported
                    mats[key] = np.eye(W, dtype=float)
            elif key == "DCT":
                mats[key] = self._dct2_matrix(W)
            elif key == "RDFT":
                mats[key] = self._real_dft_tiling(W)
            else:
                mats[key] = np.eye(W, dtype=float)
        return mats

    def _pick_transform_key(self, ell: int) -> str:
        return self._TRANSFORMS_ORDER[ell % len(self._TRANSFORMS_ORDER)]

    # ============== helpers (mixer builders) ==============
    def _apply_all_H(self, W: int) -> None:
        for j in range(W):
            qml.Hadamard(wires=self._wire_map[j])

    def _apply_A_mixer(self, W: int, offsets: List[int]) -> None:
        # A-mixer: small ZZ expanders with offset-dependent weights
        for s in offsets:
            w_s = 1.0 / (1.0 + float(s))
            tau = self.tau_A0 * w_s
            phi = 2.0 * tau
            phi = max(-self._PHI_MAX_ZZ, min(self._PHI_MAX_ZZ, phi))
            # apply across unique ring pairs
            for j in range(W):
                k = (j + s) % W
                if j < k:  # unique pair
                    qml.IsingZZ(phi=phi, wires=[self._wire_map[j], self._wire_map[k]])

    def _apply_B_mixer(self, W: int, theta: float, layer_index: int) -> None:
        # iSWAP-family via commuting XX and YY exponentials with angle theta
        # brickwork pattern
        pairs: List[Tuple[int, int]] = []
        if layer_index % 2 == 0:
            pairs = [(2 * t, (2 * t + 1) % W) for t in range(W // 2)]
        else:
            pairs = [((2 * t + 1) % W, (2 * t + 2) % W) for t in range(W // 2)]
            if W % 2 == 0:
                pairs[-1] = (W - 1, 0)
        theta = float(theta)
        # apply XX then YY for each pair
        for (j, k) in pairs:
            wj = self._wire_map[j]
            wk = self._wire_map[k]
            # XX via H rot
            qml.Hadamard(wires=wj)
            qml.Hadamard(wires=wk)
            qml.IsingZZ(phi=theta, wires=[wj, wk])
            qml.Hadamard(wires=wj)
            qml.Hadamard(wires=wk)
            # YY via Rx(±π/2) rot
            qml.RX(phi=math.pi / 2.0, wires=wj)
            qml.RX(phi=math.pi / 2.0, wires=wk)
            qml.IsingZZ(phi=theta, wires=[wj, wk])
            qml.RX(phi=-math.pi / 2.0, wires=wj)
            qml.RX(phi=-math.pi / 2.0, wires=wk)

    def _apply_C_mixer(self, W: int, offsets: List[int], phi_budget: float, odd_layer: bool) -> None:
        # Budget split between axes; even: ZZ only; odd: split ρ to YY, (1-ρ) to XX
        if not offsets:
            return
        weights = np.array([1.0 / (1.0 + float(s)) for s in offsets], dtype=float)
        weights = weights / float(np.sum(weights))
        if not odd_layer:
            # ZZ only
            for idx, s in enumerate(offsets):
                share = float(weights[idx])
                phi = min(self._PHI_MAX_ZZ, max(-self._PHI_MAX_ZZ, share * phi_budget))
                for j in range(W):
                    k = (j + s) % W
                    if j < k:
                        qml.IsingZZ(phi=phi, wires=[self._wire_map[j], self._wire_map[k]])
        else:
            # split between YY and XX
            phi_yy_tot = self.rho_split * phi_budget
            phi_xx_tot = (1.0 - self.rho_split) * phi_budget
            # S_YY: first ceil(ρ*k) offsets deterministically
            k = len(offsets)
            n_yy = int(math.ceil(self.rho_split * float(k)))
            S_YY = offsets[:n_yy]
            S_XX = offsets[n_yy:]
            # YY part
            for s in S_YY:
                share = float(weights[offsets.index(s)])
                phi = min(self._PHI_MAX_YY, max(-self._PHI_MAX_YY, share * phi_yy_tot))
                for j in range(W):
                    kq = (j + s) % W
                    if j < kq:
                        wj = self._wire_map[j]
                        wk = self._wire_map[kq]
                        qml.RX(phi=math.pi / 2.0, wires=wj)
                        qml.RX(phi=math.pi / 2.0, wires=wk)
                        qml.IsingZZ(phi=phi, wires=[wj, wk])
                        qml.RX(phi=-math.pi / 2.0, wires=wj)
                        qml.RX(phi=-math.pi / 2.0, wires=wk)
            # XX part
            for s in S_XX:
                share = float(weights[offsets.index(s)])
                phi = min(self._PHI_MAX_XX, max(-self._PHI_MAX_XX, share * phi_xx_tot))
                for j in range(W):
                    kq = (j + s) % W
                    if j < kq:
                        wj = self._wire_map[j]
                        wk = self._wire_map[kq]
                        qml.Hadamard(wires=wj)
                        qml.Hadamard(wires=wk)
                        qml.IsingZZ(phi=phi, wires=[wj, wk])
                        qml.Hadamard(wires=wj)
                        qml.Hadamard(wires=wk)

    # ============== helpers (offset selection) ==============
    def _determine_k_offsets(self, W: int) -> int:
        if self.k_offsets_default is not None:
            return max(1, min(W // 2, int(self.k_offsets_default)))
        return max(1, min(3, W // 2))

    @staticmethod
    def _circ_dist(a: int, b: int, W: int) -> int:
        d = abs(a - b)
        return min(d, W - d)

    def _candidate_offsets(self, W: int) -> List[int]:
        # small arithmetic Δ_set chosen deterministically, made coprime when possible
        base = [1, max(2, (W // 3) or 1), max(3, (W // 2) or 1)]
        deltas: List[int] = []
        for d in base:
            # adjust to be coprime with W when possible
            while math.gcd(d, W) != 1 and d < W:
                d += 1
            if d < W:
                deltas.append(d)
        # generate candidate set from residues; restrict to distance classes 1..floor(W/2)
        cand = set()
        for Δ in deltas:
            for m in range(1, W):
                c = (Δ * m) % W
                if c == 0:
                    continue
                dist = min(c, W - c)
                if 1 <= dist <= (W // 2):
                    cand.add(dist)
        L = sorted(cand)
        if not L:
            L = list(range(1, max(2, W // 2) + 1))
        return L

    def _select_offsets_greedy(self, W: int, k: int, ell: int, prev_sets: List[List[int]]) -> List[int]:
        candidates = self._candidate_offsets(W)
        # memory M: union of last R=2 sets
        M = set()
        for s in prev_sets[-2:]:
            M.update(s)
        # rotate candidate order deterministically by ell
        if candidates:
            rot = ell % len(candidates)
            candidates = candidates[rot:] + candidates[:rot]
        S: List[int] = []
        unmet = [d for d in range(1, (W // 2) + 1)]
        while len(S) < k and candidates:
            # filter out those in memory M if possible
            pool = [c for c in candidates if c not in M] or candidates
            best = None
            best_score = (-1, -1)
            for c in pool:
                # score: maximize minimal circular distance to S; tie-break: covers unmet quotas
                if not S:
                    score = W  # maximal if first pick
                else:
                    score = min(self._circ_dist(c, s, W) for s in S)
                coverage = 1 if c in unmet else 0
                score2 = (score, coverage)
                if score2 > best_score:
                    best_score = score2
                    best = c
            if best is None:
                break
            S.append(best)
            if best in unmet:
                unmet.remove(best)
            candidates.remove(best)
        return S
