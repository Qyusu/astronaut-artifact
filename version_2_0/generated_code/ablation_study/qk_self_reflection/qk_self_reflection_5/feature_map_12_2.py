import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple, Optional


class ABShift2ColorRMKDS995FeatureMap(BaseFeatureMap):
    """AB‑Shift‑2Color‑RMK‑DS99.5 feature map.

    Alternating mixed-echo ensemble-inspired map with two-color echo shells,
    stride-locked triads, RM/Kerdock-inspired masks, and calibration-guided
    angle schedules. Angles are linear functionals of the input; no trainable
    parameters. Device-agnostic and dynamic in n_qubits.

    Args:
        n_qubits (int): number of qubits.
        layers (int, optional): number of encoding layers. Defaults to 3.
        theta_cap (float, optional): global clamp for rotation angles. Defaults to 0.95*pi.
        s_d_family (Tuple[int, ...], optional): triad strides. Defaults to (1, 2, 4).
        mask_count (int, optional): number of ±1 masks in the bank. Defaults to 48.
        seed (int, optional): base seed for deterministic construction. Defaults to 2027.
        variant_index (int, optional): deterministic variant selector. Defaults to 0.
        fiducial_angle (float, optional): small fixed pre-rotation (RY) to deconcentrate sectors. Defaults to 0.11*pi.
        alpha (Optional[List[float]], optional): pre-upload strengths per layer. If None, a robust schedule is used.
        gamma_a (Optional[List[float]], optional): mid-A strengths per layer. If None, a robust schedule is used.
        gamma_b (Optional[List[float]], optional): mid-B strengths per layer. If None, a robust schedule is used.
        beta (Optional[List[float]], optional): post-upload strengths per layer. If None, a robust schedule is used.
    """

    # fixed design constants
    n_features: int = 80
    _hadamard_size: int = 128  # source for RM/K-like masks (>=80 and power of two)
    _clip_min: float = 0.0
    _clip_max: float = 1.0
    _sigma_est: float = float(np.sqrt(1.0 / 12.0))  # std estimate for normalized features

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        theta_cap: float = float(0.95 * np.pi),
        s_d_family: Tuple[int, ...] = (1, 2, 4),
        mask_count: int = 48,
        seed: int = 2027,
        variant_index: int = 0,
        fiducial_angle: float = float(0.11 * np.pi),
        alpha: Optional[List[float]] = None,
        gamma_a: Optional[List[float]] = None,
        gamma_b: Optional[List[float]] = None,
        beta: Optional[List[float]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.theta_cap: float = float(theta_cap)
        self.s_d_family: Tuple[int, ...] = tuple(s_d_family)
        self.mask_count: int = int(mask_count)
        self.seed: int = int(seed)
        self.variant_index: int = int(variant_index)
        self.fiducial_angle: float = float(fiducial_angle)

        # Stage strength schedules (chosen for robust spread on [0,1]-normalized inputs)
        if alpha is None:
            self.alpha: List[float] = [0.65 * np.pi, 0.58 * np.pi, 0.53 * np.pi][: self.layers]
        else:
            self.alpha = list(alpha)[: self.layers]
        if gamma_a is None:
            self.gamma_a: List[float] = [0.35 * np.pi, 0.34 * np.pi, 0.33 * np.pi][: self.layers]
        else:
            self.gamma_a = list(gamma_a)[: self.layers]
        if gamma_b is None:
            self.gamma_b: List[float] = [0.33 * np.pi, 0.32 * np.pi, 0.31 * np.pi][: self.layers]
        else:
            self.gamma_b = list(gamma_b)[: self.layers]
        if beta is None:
            self.beta: List[float] = [0.48 * np.pi, 0.44 * np.pi, 0.40 * np.pi][: self.layers]
        else:
            self.beta = list(beta)[: self.layers]

        # Build mask bank (Walsh-Hadamard-derived ±1, truncated to 80, greedy Hamming spacing)
        self.masks: List[np.ndarray] = self._build_mask_bank(
            n_features=self.n_features,
            hadamard_size=self._hadamard_size,
            num_masks=self.mask_count,
            seed=self.seed,
        )

        # Precompute per-(layer, wire) triad rows, masks, and axes
        self.rows_pre: Dict[Tuple[int, int], np.ndarray] = {}
        self.rows_A: Dict[Tuple[int, int], np.ndarray] = {}
        self.rows_B: Dict[Tuple[int, int], np.ndarray] = {}
        self.mask_idx_pre: Dict[Tuple[int, int], int] = {}
        self.mask_idx_A: Dict[Tuple[int, int], int] = {}
        self.mask_idx_B: Dict[Tuple[int, int], int] = {}
        self.axis_pre: Dict[Tuple[int, int], str] = {}
        self.axis_post: Dict[Tuple[int, int], str] = {}
        self.axis_midA: Dict[Tuple[int, int], str] = {}
        self.axis_midB: Dict[Tuple[int, int], str] = {}

        rng = np.random.default_rng(self.seed + 7919 * self.variant_index)
        a_feat, b_feat = 7, 13  # co-prime wrt 80 for ring-chord coverage
        base_offsets = rng.integers(low=0, high=self.n_features, size=self.layers)

        for l in range(self.layers):
            for w in range(self.n_qubits):
                # stride-locked triads for pre/A/B
                sd_pre = self.s_d_family[(w + l) % len(self.s_d_family)]
                sd_A = self.s_d_family[(w + l + 1) % len(self.s_d_family)]
                sd_B = self.s_d_family[(w + l + 2) % len(self.s_d_family)]

                # offsets in feature space (deterministic variant-dependent)
                o_pre = int((a_feat * (w + 1) + b_feat * (l + 1) + base_offsets[l]) % self.n_features)
                o_A = int((a_feat * (w + 3) + b_feat * (l + 2) + base_offsets[l]) % self.n_features)
                o_B = int((a_feat * (w + 5) + b_feat * (l + 4) + base_offsets[l]) % self.n_features)

                r_pre = self._triad_row(self.n_features, o_pre, sd_pre)
                r_A = self._triad_row(self.n_features, o_A, sd_A)
                r_B = self._triad_row(self.n_features, o_B, sd_B)

                # mask indices (variant-skewed modular arithmetic for spread)
                midx_pre = int((5 * l + 3 * w + 1 + 17 * self.variant_index) % len(self.masks))
                midx_A = int((7 * l + 2 * w + 2 + 19 * self.variant_index) % len(self.masks))
                midx_B = int((11 * l + w + 3 + 23 * self.variant_index) % len(self.masks))

                self.rows_pre[(l, w)] = r_pre
                self.rows_A[(l, w)] = r_A
                self.rows_B[(l, w)] = r_B
                self.mask_idx_pre[(l, w)] = midx_pre
                self.mask_idx_A[(l, w)] = midx_A
                self.mask_idx_B[(l, w)] = midx_B

                # Gray-pattern single-axis uploads, with deterministic permutations
                g = w ^ (w >> 1)
                ax_cycle = (g + 2 * l + self.variant_index) % 3
                pre_axis = "RX" if ax_cycle == 0 else ("RY" if ax_cycle == 1 else "RZ")
                post_axis = "RZ" if ax_cycle == 0 else ("RX" if ax_cycle == 1 else "RY")
                # mid axes placeholders; will be refined by AB alternation at runtime
                self.axis_pre[(l, w)] = pre_axis
                self.axis_post[(l, w)] = post_axis
                self.axis_midA[(l, w)] = "RZ"  # default for CZ-heavy A
                self.axis_midB[(l, w)] = "RY"  # default for CNOT-heavy B

        # layer-specific strides (co-prime with n_qubits for ring coverage)
        self.strides_A: List[int] = self._select_coprime_strides(self.n_qubits, self.layers, prefer_one=True)
        self.strides_B: List[int] = self._select_coprime_strides(self.n_qubits, self.layers, prefer_one=False)

    # -------------------------- builders --------------------------
    def _hadamard(self, n: int) -> np.ndarray:
        if n & (n - 1) != 0:
            raise ValueError("Hadamard size must be a power of 2")
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _build_mask_bank(
        self, n_features: int, hadamard_size: int, num_masks: int, seed: int
    ) -> List[np.ndarray]:
        H = self._hadamard(hadamard_size)
        candidates = [H[i, :n_features].astype(float) for i in range(1, hadamard_size)]
        sel: List[np.ndarray] = []
        sel_idx: List[int] = []
        rng = np.random.default_rng(seed)
        start = int(hadamard_size // 2 + 1)
        sel.append(candidates[start])
        sel_idx.append(start)
        while len(sel) < num_masks and len(sel) < len(candidates):
            best_j, best_score = None, -1.0
            for j, cand in enumerate(candidates):
                if j in sel_idx:
                    continue
                dmins = []
                for s in sel:
                    dot = float(np.sum(np.sign(cand) * np.sign(s)))
                    d = 0.5 * (n_features - dot)
                    dmins.append(d)
                sc = float(np.min(dmins))
                if sc > best_score:
                    best_score, best_j = sc, j
            if best_j is None:
                break
            sel.append(candidates[best_j])
            sel_idx.append(best_j)
        if len(sel) < num_masks:
            for j in range(len(candidates)):
                if len(sel) >= num_masks:
                    break
                if j in sel_idx:
                    continue
                sel.append(candidates[j])
                sel_idx.append(j)
        return [np.sign(v).astype(float) for v in sel[:num_masks]]

    def _triad_row(self, n_features: int, o: int, s: int) -> np.ndarray:
        vec = np.zeros(n_features, dtype=float)
        i0 = o % n_features
        i1 = (o + s) % n_features
        i2 = (o + 2 * s) % n_features
        vec[i0], vec[i1], vec[i2] = 1.0, -2.0, 1.0
        norm = float(np.linalg.norm(vec))
        return vec if norm == 0.0 else (vec / norm)

    def _select_coprime_strides(self, n_q: int, L: int, prefer_one: bool) -> List[int]:
        def gcd(a: int, b: int) -> int:
            while b:
                a, b = b, a % b
            return a
        strides: List[int] = []
        if prefer_one:
            if n_q > 1:
                strides.append(1)
            else:
                strides.append(0)
        s = 2
        while len(strides) < L:
            if s < n_q and gcd(s, n_q) == 1:
                strides.append(s)
            s += 1
            if s >= max(3, n_q):
                s = 3
        return strides[:L]

    # -------------------------- low-level gates --------------------------
    def _apply_axis_rot(self, axis: str, angle: float, wire: int) -> None:
        a = float(np.clip(angle, -self.theta_cap, self.theta_cap))
        if axis == "RX":
            qml.RX(phi=a, wires=wire)
        elif axis == "RY":
            qml.RY(phi=a, wires=wire)
        else:
            qml.RZ(phi=a, wires=wire)

    def _twirl(self, layer: int) -> None:
        for w in range(self.n_qubits):
            if ((layer + w) % 2) == 0:
                qml.Hadamard(wires=w)
            else:
                qml.adjoint(qml.S)(wires=w)
                qml.Hadamard(wires=w)

    def _color_pairs(self, stride: int, offset: int, color: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n < 2 or stride == 0:
            return []
        pairs: List[Tuple[int, int]] = []
        for i in range(n):
            a = (i + offset) % n
            b = (a + stride) % n
            if a == b:
                continue
            if (a % 2) == color:
                pairs.append((a, b))
        return pairs

    def _cz_color_echo(self, stride: int, layer: int) -> None:
        n = self.n_qubits
        if n < 2 or stride == 0:
            return
        offset = (layer * (stride + 1) + self.variant_index) % n
        for color in (0, 1):
            pairs = self._color_pairs(stride=stride, offset=offset, color=color)
            for (a, b) in pairs:
                qml.CZ(wires=[a, b])
            for (a, b) in pairs:
                qml.CZ(wires=[a, b])

    def _cnot_color_echo(self, stride: int, layer: int) -> None:
        n = self.n_qubits
        if n < 2 or stride == 0:
            return
        offset = (layer * (2 * stride + 1) + 3 * self.variant_index + 1) % n
        for color in (0, 1):
            pairs = self._color_pairs(stride=stride, offset=offset, color=color)
            for (ctrl, tgt) in pairs:
                qml.CNOT(wires=[ctrl, tgt])
            for (ctrl, tgt) in pairs:
                qml.CNOT(wires=[ctrl, tgt])

    # -------------------------- main feature map --------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        xv = np.asarray(x, dtype=float).reshape(-1)
        if xv.shape[0] != self.n_features:
            raise ValueError(f"Expected input of shape ({self.n_features},), got {xv.shape}")
        xw = np.clip(xv, a_min=self._clip_min, a_max=self._clip_max)

        # Fiducial tiny rotation to break large commuting sectors
        for w in range(self.n_qubits):
            qml.RY(phi=self.fiducial_angle, wires=w)

        for l in range(self.layers):
            # light Clifford twirl
            self._twirl(layer=l)

            # Pre-uploads
            for w in range(self.n_qubits):
                r = self.rows_pre[(l, w)]
                m = self.masks[self.mask_idx_pre[(l, w)]]
                ang = float(self.alpha[l] * np.dot(m * r, xw) / self._sigma_est)
                self._apply_axis_rot(self.axis_pre[(l, w)], ang, w)

            # AB alternation: even layers A=CZ, B=CNOT; odd layers A=CNOT, B=CZ
            if (l % 2) == 0:
                # A block (CZ + two-color echo) with mid-A RZ
                self._cz_color_echo(stride=self.strides_A[l], layer=l)
                for w in range(self.n_qubits):
                    rA = self.rows_A[(l, w)]
                    mA = self.masks[self.mask_idx_A[(l, w)]]
                    angA = float(self.gamma_a[l] * np.dot(mA * rA, xw) / self._sigma_est)
                    self._apply_axis_rot("RZ", angA, w)
                self._cz_color_echo(stride=self.strides_A[l], layer=l)

                # B block (CNOT + two-color echo) with mid-B RY
                self._cnot_color_echo(stride=self.strides_B[l], layer=l)
                for w in range(self.n_qubits):
                    rB = self.rows_B[(l, w)]
                    mB = self.masks[self.mask_idx_B[(l, w)]]
                    angB = float(self.gamma_b[l] * np.dot(mB * rB, xw) / self._sigma_est)
                    self._apply_axis_rot("RY", angB, w)
                self._cnot_color_echo(stride=self.strides_B[l], layer=l)
            else:
                # A block (CNOT + two-color echo) with mid-A RY
                self._cnot_color_echo(stride=self.strides_A[l], layer=l)
                for w in range(self.n_qubits):
                    rA = self.rows_A[(l, w)]
                    mA = self.masks[self.mask_idx_A[(l, w)]]
                    angA = float(self.gamma_a[l] * np.dot(mA * rA, xw) / self._sigma_est)
                    self._apply_axis_rot("RY", angA, w)
                self._cnot_color_echo(stride=self.strides_A[l], layer=l)

                # B block (CZ + two-color echo) with mid-B RZ
                self._cz_color_echo(stride=self.strides_B[l], layer=l)
                for w in range(self.n_qubits):
                    rB = self.rows_B[(l, w)]
                    mB = self.masks[self.mask_idx_B[(l, w)]]
                    angB = float(self.gamma_b[l] * np.dot(mB * rB, xw) / self._sigma_est)
                    self._apply_axis_rot("RZ", angB, w)
                self._cz_color_echo(stride=self.strides_B[l], layer=l)

            # Post-uploads
            for w in range(self.n_qubits):
                rP = self.rows_pre[(l, w)]
                mP = self.masks[self.mask_idx_pre[(l, w)]]
                angP = float(self.beta[l] * np.dot(mP * rP, xw) / self._sigma_est)
                self._apply_axis_rot(self.axis_post[(l, w)], angP, w)

        # No measurements here; state preparation only.
