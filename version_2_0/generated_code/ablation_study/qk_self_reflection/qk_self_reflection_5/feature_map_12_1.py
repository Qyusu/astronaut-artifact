import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple, Optional


class RMKStrideLockedMixEchoFeatureMap(BaseFeatureMap):
    """RMK‑DS99.5‑StrideLocked‑MixEcho feature map.

    Device-agnostic, stride-locked mixed CZ/CNOT echo shells with RM/Kerdock-inspired
    mask bank and linear uploads. Designed to be independent of the number of qubits
    and to operate dynamically for any ``n_qubits``.

    Notes:
    - Encodes 80 PCA features (inputs must be of shape (80,)).
    - No trainable parameters; angles are strictly linear in the input.
    - Provides default, dataset-agnostic constants chosen for robust accuracy on 10 qubits.

    Args:
        n_qubits (int): Number of qubits.
        layers (int, optional): Number of encoding layers (depth). Defaults to 3.
        theta_cap (float, optional): Global angle cap per rotation. Defaults to 0.95 * pi.
        s_d_family (Tuple[int, ...], optional): Finite-difference triad strides for data rows. Defaults to (1, 2, 4).
        mask_count (int, optional): Number of sign-flip masks from RM/Kerdock-inspired bank. Defaults to 32.
        seed (int, optional): Seed for deterministic mask/row assignment. Defaults to 1337.
        alpha (Optional[List[float]], optional): Pre-upload strength per layer. If None, set to a decreasing schedule.
        gamma_a (Optional[List[float]], optional): Mid-echo A strength per layer. If None, set to a schedule.
        gamma_b (Optional[List[float]], optional): Mid-echo B strength per layer. If None, set to a schedule.
        beta (Optional[List[float]], optional): Post-upload strength per layer. If None, set to a decreasing schedule.
    """

    # fixed design constants
    n_features: int = 80  # PCA-compressed input dimension
    _hadamard_size: int = 128  # size of Walsh-Hadamard code source (>= 80)
    _clip_min: float = 0.0
    _clip_max: float = 1.0

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        theta_cap: float = float(0.95 * np.pi),
        s_d_family: Tuple[int, ...] = (1, 2, 4),
        mask_count: int = 32,
        seed: int = 1337,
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

        # stage strengths (fixed schedules chosen for robust performance on normalized [0,1] data)
        if alpha is None:
            # Pre-upload strengths per layer (decreasing)
            self.alpha: List[float] = [0.70 * np.pi, 0.62 * np.pi, 0.56 * np.pi][: self.layers]
        else:
            self.alpha = list(alpha)[: self.layers]
        if gamma_a is None:
            self.gamma_a: List[float] = [0.36 * np.pi, 0.34 * np.pi, 0.32 * np.pi][: self.layers]
        else:
            self.gamma_a = list(gamma_a)[: self.layers]
        if gamma_b is None:
            self.gamma_b: List[float] = [0.36 * np.pi, 0.34 * np.pi, 0.32 * np.pi][: self.layers]
        else:
            self.gamma_b = list(gamma_b)[: self.layers]
        if beta is None:
            # Post-upload strengths per layer (decreasing)
            self.beta: List[float] = [0.52 * np.pi, 0.46 * np.pi, 0.42 * np.pi][: self.layers]
        else:
            self.beta = list(beta)[: self.layers]

        # Precompute mask bank (RM/Kerdock-inspired via Walsh-Hadamard rows, truncated to 80)
        self.masks: List[np.ndarray] = self._build_mask_bank(
            n_features=self.n_features,
            hadamard_size=self._hadamard_size,
            num_masks=self.mask_count,
            seed=self.seed,
        )

        # Precompute per-(layer, wire) upload rows and assignments
        self.rows_pre: Dict[Tuple[int, int], np.ndarray] = {}
        self.rows_A: Dict[Tuple[int, int], np.ndarray] = {}
        self.rows_B: Dict[Tuple[int, int], np.ndarray] = {}
        self.mask_idx_pre: Dict[Tuple[int, int], int] = {}
        self.mask_idx_A: Dict[Tuple[int, int], int] = {}
        self.mask_idx_B: Dict[Tuple[int, int], int] = {}
        self.axis_pre: Dict[Tuple[int, int], str] = {}
        self.axis_post: Dict[Tuple[int, int], str] = {}
        self.axis_midB: Dict[Tuple[int, int], str] = {}
        self.support_map: Dict[str, Dict] = {}

        rng = np.random.default_rng(self.seed)

        # Data row generation parameters (ring-chord mapping in feature index space)
        a_feat, b_feat = 7, 13  # co-prime to 80 for good coverage
        base_offsets = rng.integers(low=0, high=self.n_features, size=self.layers)

        for l in range(self.layers):
            for w in range(self.n_qubits):
                # choose triad strides for pre/A/B (stride-locked but offset differently)
                sd_pre = self.s_d_family[(w + l) % len(self.s_d_family)]
                sd_A = self.s_d_family[(w + l + 1) % len(self.s_d_family)]
                sd_B = self.s_d_family[(w + l + 2) % len(self.s_d_family)]

                # feature-space starting offsets (ring-chord mapping)
                o_pre = int((a_feat * w + b_feat * l + base_offsets[l]) % self.n_features)
                o_A = int((a_feat * (w + 3) + b_feat * (l + 1) + base_offsets[l]) % self.n_features)
                o_B = int((a_feat * (w + 5) + b_feat * (l + 2) + base_offsets[l]) % self.n_features)

                # build finite-difference triad rows (mean-centered, L2-normalized)
                r_pre = self._triad_row(self.n_features, o_pre, sd_pre)
                r_A = self._triad_row(self.n_features, o_A, sd_A)
                r_B = self._triad_row(self.n_features, o_B, sd_B)

                # assign masks deterministically but well-spread
                midx_pre = int((3 * l + 5 * w + 1) % len(self.masks))
                midx_A = int((7 * l + 3 * w + 2) % len(self.masks))
                midx_B = int((11 * l + 2 * w + 3) % len(self.masks))

                self.rows_pre[(l, w)] = r_pre
                self.rows_A[(l, w)] = r_A
                self.rows_B[(l, w)] = r_B
                self.mask_idx_pre[(l, w)] = midx_pre
                self.mask_idx_A[(l, w)] = midx_A
                self.mask_idx_B[(l, w)] = midx_B

                # Gray single-axis upload selection
                g = w ^ (w >> 1)  # Gray code of wire index
                # choose axis based on (gray bit + layer) % 3 cycling
                axis_cycle = (g + l) % 3
                pre_axis = "RX" if axis_cycle == 0 else ("RY" if axis_cycle == 1 else "RZ")
                post_axis = "RZ" if axis_cycle == 0 else ("RX" if axis_cycle == 1 else "RY")
                midB_axis = "RY" if (axis_cycle ^ 1) == 0 else ("RZ" if (axis_cycle ^ 1) == 1 else "RX")

                self.axis_pre[(l, w)] = pre_axis
                self.axis_post[(l, w)] = post_axis
                self.axis_midB[(l, w)] = midB_axis

                # causal support bookkeeping (for interpretability; not used in circuit directly)
                self.support_map[f"L{l}_W{w}"] = {
                    "rows": {
                        "pre": {"offset": o_pre, "stride": sd_pre},
                        "cenA": {"offset": o_A, "stride": sd_A},
                        "cenB": {"offset": o_B, "stride": sd_B},
                    }
                }

        # entangler strides per layer (device-agnostic, pick co-prime strides)
        self.ent_strides_A: List[int] = self._select_coprime_strides(self.n_qubits, self.layers, primary=True)
        self.ent_strides_B: List[int] = self._select_coprime_strides(self.n_qubits, self.layers, primary=False)

    # -------------------------- helper builders --------------------------
    def _hadamard(self, n: int) -> np.ndarray:
        """Generate a Sylvester-type Walsh-Hadamard matrix of size n (n must be power of 2)."""
        if n & (n - 1) != 0:
            raise ValueError("Hadamard size must be a power of 2")
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _build_mask_bank(
        self, n_features: int, hadamard_size: int, num_masks: int, seed: int
    ) -> List[np.ndarray]:
        """Construct a bank of ±1 masks from Walsh-Hadamard rows, truncated to n_features.
        Greedy subsampling maximizes pairwise Hamming distance.
        """
        H = self._hadamard(hadamard_size)
        # exclude DC row (all +1); use every other high-frequency row deterministically
        candidates = []
        for idx in range(1, hadamard_size):
            row = H[idx, :n_features].astype(float)
            # convert {+1,-1} as-is
            candidates.append(row)
        # greedy selection maximizing min Hamming distance
        sel: List[np.ndarray] = []
        sel_idx: List[int] = []
        rng = np.random.default_rng(seed)
        # start from a mid-frequency row
        start = hadamard_size // 2 + 1
        sel.append(candidates[start])
        sel_idx.append(start)
        while len(sel) < num_masks and len(sel) < len(candidates):
            best_j, best_score = None, -1
            for j, cand in enumerate(candidates):
                if j in sel_idx:
                    continue
                # Hamming distance for ±1 vectors equivalent to 0.5*(n - dot_sign)
                dmins = []
                for s in sel:
                    dot = np.sum(np.sign(cand) * np.sign(s))
                    d = 0.5 * (n_features - dot)
                    dmins.append(d)
                score = np.min(dmins)
                if score > best_score:
                    best_score = score
                    best_j = j
            if best_j is None:
                break
            sel.append(candidates[best_j])
            sel_idx.append(best_j)
        # ensure num_masks length
        if len(sel) < num_masks:
            for j in range(len(candidates)):
                if len(sel) >= num_masks:
                    break
                if j in sel_idx:
                    continue
                sel.append(candidates[j])
                sel_idx.append(j)
        # convert to list of ±1 masks
        masks = [np.sign(v).astype(float) for v in sel[:num_masks]]
        return masks

    def _triad_row(self, n_features: int, o: int, s: int) -> np.ndarray:
        """Finite-difference triad: positions {o, o+s, o+2s} with coefficients [1, -2, 1].
        Mean-centered (already zero-sum) and L2-normalized.
        """
        vec = np.zeros(n_features, dtype=float)
        i0 = o % n_features
        i1 = (o + s) % n_features
        i2 = (o + 2 * s) % n_features
        # coefficients
        c0, c1, c2 = 1.0, -2.0, 1.0
        vec[i0] = c0
        vec[i1] = c1
        vec[i2] = c2
        # zero mean by construction, normalize
        norm = np.linalg.norm(vec)
        if norm == 0.0:
            return vec
        return vec / norm

    def _select_coprime_strides(self, n_q: int, L: int, primary: bool) -> List[int]:
        """Select L strides co-prime to n_q (device-agnostic), with 1 included for primary.
        This ensures well-spread ring interactions.
        """
        def gcd(a: int, b: int) -> int:
            while b:
                a, b = b, a % b
            return a

        strides = []
        # always include stride 1 for CZ (primary)
        if primary:
            strides.append(1 if n_q > 1 else 0)
        s = 2
        while len(strides) < L:
            if s < n_q and gcd(s, n_q) == 1:
                strides.append(s)
            s += 1
            if s >= max(2, n_q):
                # wrap around if too few co-prime strides; fall back to odd strides
                s = 3
        return strides[:L]

    # -------------------------- gate helpers --------------------------
    def _apply_axis_rot(self, axis: str, angle: float, wire: int) -> None:
        a = float(np.clip(angle, -self.theta_cap, self.theta_cap))
        if axis == "RX":
            qml.RX(phi=a, wires=wire)
        elif axis == "RY":
            qml.RY(phi=a, wires=wire)
        else:
            qml.RZ(phi=a, wires=wire)

    def _twirl_layer(self, layer: int) -> None:
        # Small Clifford twirl per wire: alternate H and S^† H by parity
        for w in range(self.n_qubits):
            if ((layer + w) % 2) == 0:
                qml.Hadamard(wires=w)
            else:
                qml.adjoint(qml.S)(wires=w)
                qml.Hadamard(wires=w)

    def _cz_echo_shell(self, stride: int, layer: int) -> None:
        if self.n_qubits < 2 or stride == 0:
            return
        n = self.n_qubits
        offset = (layer * 3) % n
        for k in range(n):
            q0 = (k + offset) % n
            q1 = (q0 + stride) % n
            q2 = (q1 + stride) % n
            if q0 != q1:
                qml.CZ(wires=[q0, q1])
            if q1 != q2:
                qml.CZ(wires=[q1, q2])

    def _cnot_echo_shell(self, stride: int, layer: int) -> None:
        if self.n_qubits < 2 or stride == 0:
            return
        n = self.n_qubits
        offset = (layer * 5 + 1) % n
        for k in range(n):
            q0 = (k + 1 + offset) % n
            q1 = (q0 + stride) % n
            q2 = (q1 + stride) % n
            if q0 != q1:
                qml.CNOT(wires=[q0, q1])
            if q1 != q2:
                qml.CNOT(wires=[q1, q2])

    # -------------------------- main feature map --------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # safety: ensure expected shape, clip to normalization range
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input of shape ({self.n_features},), got {x.shape}")
        xw = np.clip(x, a_min=self._clip_min, a_max=self._clip_max)

        # layer loop
        for l in range(self.layers):
            # Clifford twirl preamble
            self._twirl_layer(layer=l)

            # Pre-uploads (single-axis rotations)
            for w in range(self.n_qubits):
                r = self.rows_pre[(l, w)]
                m = self.masks[self.mask_idx_pre[(l, w)]]
                angle = float(self.alpha[l] * np.dot(m * r, xw))
                self._apply_axis_rot(self.axis_pre[(l, w)], angle, w)

            # Echo shell A: CZ with stride
            self._cz_echo_shell(stride=self.ent_strides_A[l], layer=l)

            # Mid rotations A (phase-like; use RZ)
            for w in range(self.n_qubits):
                rA = self.rows_A[(l, w)]
                mA = self.masks[self.mask_idx_A[(l, w)]]
                angleA = float(self.gamma_a[l] * np.dot(mA * rA, xw))
                qml.RZ(phi=float(np.clip(angleA, -self.theta_cap, self.theta_cap)), wires=w)

            # Echo shell B: directed CNOT with stride
            self._cnot_echo_shell(stride=self.ent_strides_B[l], layer=l)

            # Mid rotations B (axis chosen to break commuting sectors)
            for w in range(self.n_qubits):
                rB = self.rows_B[(l, w)]
                mB = self.masks[self.mask_idx_B[(l, w)]]
                angleB = float(self.gamma_b[l] * np.dot(mB * rB, xw))
                self._apply_axis_rot(self.axis_midB[(l, w)], angleB, w)

            # Post-uploads
            for w in range(self.n_qubits):
                # reuse r_pre mapping for post to keep support small/local
                rP = self.rows_pre[(l, w)]
                mP = self.masks[self.mask_idx_pre[(l, w)]]
                angleP = float(self.beta[l] * np.dot(mP * rP, xw))
                self._apply_axis_rot(self.axis_post[(l, w)], angleP, w)

        # No measurements here; feature map prepares a state only.
